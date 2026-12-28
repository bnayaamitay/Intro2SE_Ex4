"""
From the lane estimate to a driving command (wheel + speed).

Steering: "pure pursuit" — pick a point on the lane center a little ahead and
turn the wheels so the car's path goes through it.

Speed: fast on straights, slow in sharp turns, slower when we are less sure of
the lane. Speed goes up a little each frame but drops at once.

Lost the lane: a short ladder, each step tried only if the one before did not find
the road again (a few good frames in a row: one stop, then normal driving):
- memory: keep the last wheel and drive slowly;
- rewind: replay the last commands (rewind_s seconds of them, for at most rewind_max_s;
  none after a push) in reverse order, with
  the same wheel and the speed reversed. Reversing at the same wheel angle goes back
  along the same arc, to where the lane was still seen;
- back: reverse with the wheel at full lock away from the road's side (the nose
  swings toward it);
- search: drive slowly forward with the wheel at full lock toward the road's side;
- wait: stop until any lane is seen again.
The road's side is decided once, when the ladder starts. The ladder runs once per loss.
This uses only the camera and our own commands.

Steady dashes (a switch): while only the dashed center line is seen, the speed cap is low.
When the dashed line stays steady (the steering point does not jump sideways and the lane's
heading does not swing) for a few frames, the cap rises step by step; any other frame
drops it back at once.

The far point (a switch, #50): the lane finder marks a point far_point_cm along the center line
(the blue dot). When it lies well to one side, or a corner's line across is within that reach,
a turn is ahead: the steering point moves toward the turn's outer side, as far as the road has
room for the car, so the car reaches the turn on the outside and its full lock has room. The shift
grows and shrinks a little each frame, so the steering point never jumps, and it may not pull the
wheel more than far_out_wheel outward (the road's own steering is never limited).

Turn memory: in a hairpin the road after the turn is out of the camera's view,
so the lane estimate suddenly jumps toward "straight" (or is lost). If that
happens while we are already in a tight turn, keep turning the same way, a
little harder each frame and slowly, until the lane agrees again, both edges
are seen, or a short time passes.

A push: if the lane turns more within a short window than the car's own commands
explain (someone turned the car), the controller stops trusting a single edge line
(it may be the road seen from outside) until the dashed center line or both edges
are back for a few frames.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import replace
from typing import Deque, Dict, Optional, Tuple

import numpy as np

from core import car_specs
from core.controls import WHEEL_CENTER, WHEEL_MAX, Command
from driver.lane import Confidence, LaneEstimate
from driver.params import Params
from driver.recovery import RecoveryLadder
from driver.turn_plan import (AGAIN_S, AT_ONCE_CM, OPEN_ANSWER_DEG, OPEN_DEG, OPEN_LEAST_CM, OPEN_MAX_CM, OPEN_READINGS, STEER_LAG_S,
                              SWING_S, TIP_SEEN_CM, LapMemory, LockEnds, LockPlan, UturnApproach, lock_radius_cm, tip_lock_end)

# turn_by_angle: a corner turn's own rate from the camera counts after this many seconds of its
# frames, and the share of frames the commands' yaw filled after this many frames
RATE_MIN_S = 0.5
MISSING_MIN_FRAMES = 10
TURN_RATE_S = 0.3       # ...and how fast it turns now, over the frames of this long (one frame's yaw is +-10 deg/s off)
# ...and a frame counts at most this long of a video gap: the car session stops the car once its
# newest frame is memory_timeout_s (0.5 s) old (sim/car_session.py), plus about 0.1 s of camera delay
GAP_TURN_MAX_S = 0.6
# corner_side_votes: the far point's side is voted over this many seconds only, not corner_side_keep_s. Right
# after a turn the older frames still see its own side: over 22 recordings, in the 215 frames with a line across
# within 2 s after a turn, the vote was wrong in 34 over 2 s and in 17 over 0.5 s
FAR_VOTE_S = 0.5
# On the way from a line across to the lock (uturn_turn_cm, path_wait), a reading this near the distance the
# car's motion gives corrects it; one farther off is another line (cm)
WAIT_MATCH_CM = 3.0
# The road's width while the lane has not measured it (the four boards: 9-14.5 cm)
ROAD_CM = 12.0
# The path's right bend is the near line's corner when a lock begun now ends at most so far before it (cm; a line at
# 17 cm: about 3). In run 20261224_180318 the path bent to the right 30 cm beyond a left corner, and the car locked right
RIGHT_NEAR_CM = 12.0
# ...and only when fewer frames than this read the line as a left one (in the last corner_side_keep_s)
SIDE_SURE = 3
# A turning car is stuck when so many degrees take it longer than at corner_stuck_deg_s (3 s at 5 deg/s)
STUCK_DEG = 15.0
# A lock begun by the path (path_lock) begins before the line across is near, the old road still straight
# ahead: the lane's view may end it only once it has turned this much (deg; the corners it is for: 75 and more)
PATH_TURN_MIN_DEG = 45.0
# corner_done_first_sure: a road seen well at most so many degrees of turning ago is the one that a single edge shows
# now, when it lies as the car's turn since then says, give or take so much (deg)
SURE_DEG, SURE_OFF_DEG = 15.0, 8.0
STRAIGHT_FRAMES, STRAIGHT_OF = 4, 6    # straight_speed: this frame and so many of the last ones show the long straight; on it single frames
                        # did not (runs 20261227_122811, _123336)...
STRAIGHT_REST_S = 0.3   # ...and not so soon after a turn: the car still comes back to the road's middle...
STRAIGHT_UTURN_CM = 20.0    # ...nor on the first so many cm after a U-turn. The 22-35 cm between the pink mat's second U-turn and its last
                        # corner show the road straight on until 5-18 cm behind the U-turn, whose way out has the least room
# corner_other_way_deg: ...from this much turning on, with the steering point so far (cm) on the other side. In an S-bend it
# lies 2.4-5.6 cm there; where a single edge was misread in a turn that had to go on, 0.2-2.1 cm (runs
# 20261222_204554 and 20261223_001936)
OTHER_WAY_MIN_DEG, OTHER_WAY_CM = 40.0, 2.0
# corner_on_to_uturn: a turn with a U-turn the other way ahead goes on until the road is this near to straight
# ahead (deg), as long as the island's place is not known well enough to say more (turn_plan.UturnApproach)
ON_TO_UTURN_DEG = 3.0
NOSE_MAX_DEG = 25.0         # a nose farther than this past the road before a U-turn (uturn_turn_by_nose) is misread


def steer_to_wheel(target_cm: Tuple[float, float], params: Params) -> float:
    """Wheel (50 = straight, higher = right) that steers toward target_cm.

    target_cm is (lateral cm, + right; forward cm from the camera). Not clamped
    here: Command clamps it to 0..100.
    The circle on which the rear axle reaches a point x to the side has the curvature
    2 x / distance^2; the wheel is the steering angle for it, as a share of the full lock.
    """
    x, forward = target_cm
    y = forward + params.camera_to_rear_axle_cm
    dist2 = x * x + y * y
    if dist2 <= 0:
        return float(WHEEL_CENTER)
    delta = math.degrees(math.atan(2 * params.wheelbase_cm * x / dist2))
    half = WHEEL_MAX - WHEEL_CENTER
    lock = params.max_steer_deg if delta > 0 else params.max_steer_left_deg   # the left lock is smaller
    return WHEEL_CENTER + params.steer_gain * (delta / lock) * half


def seen_after(target_cm: Tuple[float, float], move: Tuple[float, float, float], params: Params) -> Tuple[float, float]:
    """Where target_cm (as in steer_to_wheel) lies for the camera once the car's rear axle has moved by
    (cm to the right, cm forward, rad turned to the right)."""
    right, forward, turn = move
    axle = params.camera_to_rear_axle_cm
    x, y = target_cm[0] - right, target_cm[1] + axle - forward
    c, s = math.cos(turn), math.sin(turn)
    return x * c - y * s, x * s + y * c - axle


def travel_cm_s(cmd: Command, params: Params) -> float:
    """How fast (cm/s) the car drives under cmd: the measured speed, slower in a turn
    (car_specs.turn_speed_cm_s) unless params.turn_slowdown is off."""
    surface = "mat" if params.on_mat else "tiles"
    if not params.turn_slowdown:
        return car_specs.speed_cm_s(cmd.speed, surface)
    steer = car_specs.steer_deg(cmd.wheel, params.max_steer_deg, params.max_steer_left_deg)
    return car_specs.turn_speed_cm_s(cmd.speed, steer, params.max_steer_deg, params.max_steer_left_deg, surface)


def speed_for_curvature(kappa: float, params: Params) -> float:
    """Speed % for a curvature (1/cm), from the speed table (linear, clamped at the ends)."""
    ks = [k for k, _ in params.speed_table]
    ss = [s for _, s in params.speed_table]
    return float(np.interp(abs(kappa), ks, ss))


class Controller:
    """The driver's decisions, from one lane estimate after the other to the commands: follow the road, turn a sharp
    corner or a U-turn at full lock, go on with a turn whose road left the view, or find a lost road again. What was
    measured since the last frame comes in first (take_yaw, take_speed), then step gives the command."""

    def __init__(self, params: Params):
        """All that is remembered from frame to frame. forget_motion drops what is wrong after someone else drove."""
        self.p = params
        self.last = Command.stop()
        # a lost lane and the frames since it is back, and the turn memory: its wheel now, and at its start
        self.lost_since: Optional[float] = None   # time the lane was lost, None = not lost
        self.good_frames = 0
        self.turn_since: Optional[float] = None   # time the turn memory started, None = off
        self.turn_wheel = float(WHEEL_CENTER)
        self.turn_start_wheel = float(WHEEL_CENTER)
        # the corner turn in progress, and what the last one left behind
        self.corner_since: Optional[float] = None   # time the corner turn started, None = off
        self.corner_side = 0        # -1 left, +1 right: the side of the corner turn
        self._corner_done = 0       # frames in a row with the road straight ahead during a corner turn
        self._other_way = 0         # ...and with the road ahead going to the other side (corner_other_way_deg)
        self._corner_end_t: Optional[float] = None   # when the last corner turn ended
        self._corner_end_side = 0   # and to which side it went
        self._since_turn_cm = math.inf      # ...and how far the car has driven since
        self._all_deg = 0.0                 # all that the car has turned so far (+ = right)
        self._road_cm: Optional[float] = None       # the road from the last turn's end to the next one, in the last lap (lap_road)...
        self._was_fast = False              # ...and whether the car was faster on it than elsewhere (straight_speed)
        self._exit_shift = 0.0      # the shift that keeps the car where it came out of that turn
        self._next_side, self._next_side_t = 0, 0.0   # a turn the other way seen during the corner turn
        # the corner ahead: its side, by the far point and by the line across
        self._far_side, self._far_side_t = 0, 0.0     # the side the far point lay on lately, and when
        self._corner_near_t: Optional[float] = None   # when a line across was last seen within corner_slow_cm
        self._seen_side = 0         # the side of the last corner seen with one, and when
        self._seen_side_t = 0.0
        self._side_votes: Deque[Tuple[float, int]] = deque()   # (t, side) of the corners seen lately
        self._far_votes: Deque[Tuple[float, int]] = deque()    # ...and of the far point
        # how this corner turn began, and the U-turn that follows it
        self._uturn_turn = False    # this corner turn began with an island's tip of its side ahead
        self._path_turn = False     # ...on the path's word alone, before the line across was near (path_lock)
        self._across_t = -math.inf  # when this corner turn last saw a line across, or nothing at all (or it began)
        self._approach: Optional[UturnApproach] = None   # ...with a U-turn the other way ahead: where its circle would lie
        self._tip_side, self._tip_t = 0, -math.inf   # the side of the last tip ahead, and when it was seen
        self._ahead_side, self._ahead_cm = 0, 0.0    # the U-turn the last turn came out before (UturnApproach), and
                                    # how far its tip still is by the car's motion
        self._ahead_past = 0.0      # ...and how far (deg) the nose points past the road before it, away from its island
        self._ahead_moved = False   # the car backed up since: neither is known any more
        # a lock that waits, and where a lock begun now would end
        self._wait_cm: Optional[float] = None   # how far to drive on before a lock (_must_wait), None = no wait
        self._wait_side = 0         # ...the lock's side
        self._wait_uturn = False    # ...it will be a U-turn's
        self._wait_line = False     # ...and the wait is to the U-turn's own distance from the line (uturn_turn_cm)
        self._wait_line_cm = 0.0    # the line across that began the wait: how far ahead it is by now
        self._ends = {side: LockEnds() for side in (-1, 1)}     # where a lock to each side would end (path_wait)
        self._line_seen: Deque[bool] = deque(maxlen=4)          # the last frames: a line across in view?
        self._plan = LockPlan()     # where a left full lock begun now would end, by the path (path_lock)
        self._left_tip_cm: Optional[float] = None   # how far ahead a left U-turn's tip is by now (None: none seen)
        # this corner turn's angle, and what its end goes by (_start_angle)
        self._turned = 0.0          # degrees this corner turn has turned toward its side (turn_by_angle)
        self._laps = LapMemory()    # the turns so far, to know what follows this one (lap_memory)...
        self._then_uturn = 0        # ...the side of the U-turn that followed the last turn at once one lap ago, 0 = none
        self._then_deg: Optional[float] = None      # ...and how far that turn turned then (LapMemory.last_time)
        self._own_speed = 0.0       # this turn's own speed %, 0 = none: it followed another turn at once (turn_again_speed)
        self._straight: Deque[bool] = deque(maxlen=STRAIGHT_OF)     # the last frames showed a long straight ahead (_on_long_straight)
        self._end_waits = False     # the lane allowed this corner turn to end, but it waits (uturn_wait_deg)
        self._turn_ends = LockEnds()                 # where this left lock ends if it goes on (path_open_cm)...
        self._open_cm: Optional[float] = None        # ...and how far its wheels still stay straight, None = not opened
        self._sure: Optional[Tuple[float, float]] = None    # where this corner turn last saw the road well: _turned, and
                                    # how far (deg) the road still turned to the turn's side
        self._moved_deg = self._moved_s = 0.0        # _turned when it last grew by STUCK_DEG, and when that was (s)
        self._turn_frames = self._turn_missing = 0   # its frames since the start, and those the commands filled
        self._turn_by_time = False                   # this turn fell back to the seconds rule (for good)
        self._cam_deg = self._cam_s = 0.0            # the camera's degrees toward its side, over these seconds
        self._side_rate: Dict[int, float] = {}       # deg/s of the last turn to each side, by the camera
        self._turn_steps: Deque[Tuple[float, float]] = deque()      # (s, deg) of this turn's last frames (_still_deg)
        # what was measured since the last step
        self._seen_cm_s: Optional[float] = None     # the car's measured speed, and how far it drove since the last
        self._seen_cm = 0.0                         # frame (take_speed); None: not measured, by the command
        self._soon_cm_s: Optional[float] = None     # ...and the speed it will have until it answers a command
        self._yaw_in: Optional[float] = None   # the camera's yaw handed in for the next step (take_yaw)
        self._yaw: Optional[float] = None      # ...and this step's
        self._step_dt = 0.0         # seconds since the last step
        self._line_side_t = -math.inf   # when a line across last showed its own side
        # when the turn memory may begin or end, and where a lost road was
        self.agree_frames = 0
        self.turn_blocked = False   # after a turn memory, no new one before a normal command
        self.tight_frames = 0       # commands in a row turning tightly the same way
        self.ladder = RecoveryLadder(params)   # rewind, back, search, wait (driver/recovery.py)
        self._last_heading: Optional[float] = None   # of the last lane seen (even a doubted one)
        self._last_forward_wheel = float(WHEEL_CENTER)
        # the last frames' times, and the commands that the car has not answered yet
        self._last_t: Optional[float] = None
        self._given: Deque[Tuple[float, float, float]] = deque()    # (from, until, wheel): the commands of the last
                                    # steer_ahead_s, which the pictures do not show yet
        self._move = (0.0, 0.0, 0.0)    # how the car will still move by them (seen_after)
        self._dts: Deque[float] = deque(maxlen=9)
        # a push and the doubt after it, steady dashes, and the shift to the outside
        self._doubting = False      # after a push: one edge line counts as lost
        self._trusted = 0           # frames in a row at DASHES or better
        self._jolt: Deque[Tuple[float, Optional[float], float]] = deque()   # (t, heading, own yaw deg)
        self.steady_frames = 0      # steady frames in a row (DASHES or better, see _steady)
        self.wide_offset_cm = 0.0   # the steering point's shift toward a turn's outer side (cm, + = right)
        self._steady_prev: Optional[Tuple[float, float]] = None   # (lateral cm, heading) of the last accepted frame

    @property
    def in_corner(self) -> bool:
        """A corner turn at full lock is in progress."""
        return self.corner_since is not None

    @property
    def in_uturn(self) -> bool:
        """The corner turn in progress is a U-turn: it began with an island's tip of its side ahead."""
        return self.corner_since is not None and self._uturn_turn

    @property
    def turned_deg(self) -> Optional[float]:
        """With turn_by_angle, the degrees the corner turn in progress has turned so far; else None."""
        return self._turned if self.p.turn_by_angle and self.corner_since is not None else None

    def take_yaw(self, yaw_deg: Optional[float]) -> None:
        """The camera's yaw (degrees, + right) between the last frame and the next one, for the next
        step (driver/yaw.py); None: no yaw measured, the commands' yaw stands in."""
        self._yaw_in = yaw_deg

    def take_speed(self, cm_s: float, driven_cm: float, soon_cm_s: Optional[float] = None) -> None:
        """The car's measured speed, how far it drove since the last frame, and the speed it will have until it
        answers (speed_hold, driver/speed.py)."""
        self._seen_cm_s, self._seen_cm, self._soon_cm_s = cm_s, driven_cm, soon_cm_s

    def speed_cm_s(self) -> float:
        """How fast the car drives: as measured, else by the command in force."""
        return self._seen_cm_s if self._seen_cm_s is not None else travel_cm_s(self.last, self.p)

    def soon_cm_s(self) -> float:
        """How fast the car will drive until it answers this frame's command (STEER_LAG_S)."""
        return self._soon_cm_s if self._soon_cm_s is not None else self.speed_cm_s()

    @property
    def in_turn_memory(self) -> bool:
        """A tight turn goes on although its road has left the view."""
        return self.turn_since is not None

    @property
    def rewinding(self) -> bool:
        """Backing up: along the way we came, then turned away from the road."""
        return self.ladder.rewinding

    @property
    def searching(self) -> bool:
        """Driving slowly forward, turned toward the road."""
        return self.ladder.searching

    @property
    def road_side(self) -> int:
        """+1 the road is to the right, -1 to the left (set when the ladder starts)."""
        return self.ladder.road_side

    @property
    def doubting(self) -> bool:
        """A push was noticed: a single edge line is not trusted until the road is clearly back."""
        return self._doubting

    def forget_motion(self, running: Command) -> None:
        """Someone else drove the car (manual, a pause, a put-back): the history is not
        its path any more. Drop it, end a rewind, a memory mode or a corner turn, and go on from the
        command the car was running (never from a reverse)."""
        self.ladder.clear_history()
        self.ladder.end()
        self._last_heading, self._last_forward_wheel = None, float(WHEEL_CENTER)
        self.lost_since, self.good_frames = None, 0
        self.turn_since, self.tight_frames, self.turn_blocked = None, 0, False
        self.corner_since, self.corner_side, self._corner_done, self._other_way = None, 0, 0, 0
        self._start_angle()
        self._yaw_in = None
        self._laps.clear()
        self._then_uturn, self._since_turn_cm, self._road_cm = 0, math.inf, None
        self._seen_side, self._seen_side_t, self._corner_near_t = 0, 0.0, None
        self._side_votes.clear()
        self._far_votes.clear()
        self._line_side_t = -math.inf
        self._exit_shift, self._next_side, self._far_side, self._tip_side = 0.0, 0, 0, 0
        self._ahead_side = 0
        self._wait_cm = None
        self._forget_plans()
        self._doubting, self._trusted = False, 0
        self._jolt.clear()
        self._given.clear()
        self._interrupted()
        self.last = Command(wheel=running.wheel, speed=max(0.0, running.speed))

    # --- the car's answer comes late (steer_ahead_s) -----------------------------------

    def _still_to_move(self, t: float) -> Tuple[float, float, float]:
        """How the car will move until it answers this frame's command, by the commands it already has: (cm to
        the right, cm forward, rad turned to the right) of its rear axle. A command shows in the pictures
        steer_ahead_s after it was given, so what they do not show yet are the commands of that long."""
        since = t - self.p.steer_ahead_s
        while self._given and self._given[0][1] <= since:
            self._given.popleft()
        v = max(0.0, self.soon_cm_s())
        right = forward = turn = 0.0
        for start, end, wheel in self._given:
            way = v * (end - max(start, since))
            steer = math.radians(car_specs.steer_deg(wheel, self.p.max_steer_deg, self.p.max_steer_left_deg))
            bend = way / self.p.wheelbase_cm * math.tan(steer)
            right += way * math.sin(turn + bend / 2)
            forward += way * math.cos(turn + bend / 2)
            turn += bend
        return right, forward, turn

    def _steer(self, target_cm: Tuple[float, float]) -> float:
        """The wheel toward target_cm, from where the car will be when it answers."""
        if self.p.steer_ahead_s > 0:
            target_cm = seen_after(target_cm, self._move, self.p)
        return steer_to_wheel(target_cm, self.p)

    # --- a push ----------------------------------------------------------------------

    def _own_yaw(self, dt: float) -> float:
        """Degrees the car turned (+ right) over dt under the command in force (self.last)."""
        p = self.p
        v = self.speed_cm_s()
        steer = math.radians(car_specs.steer_deg(self.last.wheel, p.max_steer_deg, p.max_steer_left_deg))
        return math.degrees(v / p.wheelbase_cm * math.tan(steer) * dt)

    def _jolt_check(self, lane: LaneEstimate, t: float) -> bool:
        """True (and doubting from now on) if the lane's heading changed, within
        jolt_window_s, by more than jolt_deg beyond what our own commands could explain.
        When the car turns right by a, the lane's heading drops by a. The car may turn
        less than its commands say (a corner the lane follows, slipping wheels), so any
        change between 0 and -a is explained; only the part outside counts.
        Off in turn memory (the road after a hairpin comes in at a new angle), during the
        ladder and a corner turn, and for jolt_after_corner_s after one, for the same reason:
        run 202324, 1.8 s after the right U-turn, one edge's heading went 56 -> -21 deg, and
        the ladder this started backed the car off the mat.

            the check is off now: forget the headings, no push
            keep the headings of the last jolt_window_s, each with the turn that the car's command gave before it
            no lane in this frame, or fewer than three headings: no push
            compare each of the two newest with each of the (up to) two oldest: how much of the change between them
                do the car's own turns not explain
            all of these are more than jolt_deg: a push, and the doubt begins
        """
        after_corner = (self.p.jolt_after_corner_s > 0 and self._corner_end_t is not None
                        and t - self._corner_end_t <= self.p.jolt_after_corner_s)
        if self.turn_since is not None or self.ladder.active or self.corner_since is not None or after_corner:
            self._jolt.clear()
            return False
        dt = t - self._last_t if self._last_t is not None and t > self._last_t else 0.0
        heading = lane.heading_deg if lane.confidence != Confidence.LOST else None
        self._jolt.append((t, heading, self._own_yaw(dt)))
        while self._jolt[0][0] < t - self.p.jolt_window_s - 1e-6:
            self._jolt.popleft()
        if heading is None:
            return False
        entries = list(self._jolt)
        seen = [i for i, e in enumerate(entries) if e[1] is not None]
        if len(seen) < 3:
            return False
        # one odd frame is a misreading: the two newest readings must both be unexplained,
        # against each of the (up to) two oldest ones before them
        olds, news = seen[:min(2, len(seen) - 2)], seen[-2:]
        if min(self._unexplained(entries, a, b) for a in olds for b in news) <= self.p.jolt_deg:
            return False
        self._doubting, self._trusted = True, 0
        self._jolt.clear()
        return True

    @staticmethod
    def _unexplained(entries, a: int, b: int) -> float:
        """Degrees of the heading change from entry a to entry b that the commands in
        between cannot explain (anything between none and all of their turn is explained)."""
        turned = sum(e[2] for e in entries[a + 1:b + 1])
        change = entries[b][1] - entries[a][1]
        lo, hi = sorted((0.0, -turned))
        return max(lo - change, change - hi, 0.0)

    def _doubt(self, lane: LaneEstimate) -> LaneEstimate:
        """Count trusted frames (ending the doubt after recover_frames), and while
        doubting return a single edge line as a lost lane."""
        self._trusted = self._trusted + 1 if lane.confidence >= Confidence.DASHES else 0
        if self._doubting and self._trusted >= self.p.recover_frames:
            self._doubting = False
        if self._doubting and lane.confidence == Confidence.ONE_EDGE:
            return replace(lane, confidence=Confidence.LOST)
        return lane

    # --- backing up -------------------------------------------------------------------

    def _frame_dt(self) -> float:
        """The usual time between two frames (s): the median of the last ones, so that one gap in the video does not
        change it."""
        return float(np.median(self._dts)) if self._dts else 1.0 / 25

    def _decide_road_side(self) -> int:
        """On which side of the car the lost road is (+1 right, -1 left): where the last lane seen was heading; when it
        went nearly straight ahead, or there was none, where the last forward command turned; else to the right."""
        h = self._last_heading
        if h is not None and abs(h) >= 5.0:
            return 1 if h > 0 else -1
        if abs(self._last_forward_wheel - WHEEL_CENTER) >= 0.5:
            return 1 if self._last_forward_wheel > WHEEL_CENTER else -1
        return 1

    def _start_ladder(self, t: float) -> Command:
        """The road was lost for too long: begin to back up (driver/recovery.py). What was planned for the corner ahead
        holds no more, because the car goes back."""
        self._wait_cm = None
        self._ahead_moved = True
        self._laps.clear()
        self._then_uturn, self._since_turn_cm, self._road_cm = 0, math.inf, None
        self._forget_plans()
        # after a push the history was driven before the car was turned: replaying it does
        # not lead back to the road, so back up turned at once
        return self.ladder.start(t, self._decide_road_side(), back_first=self._doubting)

    def _ladder_frame(self, lane: LaneEstimate, t: float) -> Command:
        """The ladder's command for this frame. When it has found the road, driving begins as if none was lost, and
        with no turn memory from before."""
        cmd = self.ladder.frame(lane.confidence != Confidence.LOST, t)
        if not self.ladder.active:                               # the road is back: stop, then drive
            self.lost_since, self.good_frames = None, 0
            self.turn_since, self.tight_frames, self.turn_blocked = None, 0, False
        return cmd

    # --- steady dashes ----------------------------------------------------------------

    def _unsteady(self) -> None:
        """The count of steady frames starts over."""
        self.steady_frames, self._steady_prev = 0, None

    def _interrupted(self) -> None:
        """Not normal driving this frame (lost, the turn memory, the ladder, someone else
        drove): the steady count and the shift to the outside start over."""
        self._unsteady()
        self.wide_offset_cm = 0.0

    def _steady(self, lane: LaneEstimate) -> None:
        """Count steady frames: DASHES or better, a known width, and since the previous
        accepted frame the steering point moved sideways and the heading turned only a little."""
        p = self.p
        if (lane.confidence < Confidence.DASHES or lane.road_width_cm is None
                or lane.heading_deg is None or lane.target_cm is None):
            self._unsteady()
            return
        now = (lane.target_cm[0], lane.heading_deg)
        prev, self._steady_prev = self._steady_prev, now
        if prev is None:
            self.steady_frames = 0
        elif (abs(now[0] - prev[0]) <= p.steady_shift_frac * lane.road_width_cm
              and abs(now[1] - prev[1]) <= p.steady_heading_deg):
            self.steady_frames += 1
        else:
            self.steady_frames = 0

    # --- the shift toward a turn's outer side ----------------------------------------------

    def _wide_room(self, lane: LaneEstimate, uturn: bool = False) -> float:
        """How far (cm) the car's center may move from the road's center and keep the margin (before a U-turn
        its own, uturn_margin_cm)."""
        if lane.road_width_cm is None:
            return 0.0
        margin = (uturn and self.p.uturn_margin_cm) or self.p.wide_margin_cm
        return max(0.0, (lane.road_width_cm - car_specs.CAR_WIDTH_CM) / 2 - margin)

    def _wide_update(self, wanted: float) -> None:
        """Move the shift toward `wanted`: out by at most wide_step_cm per frame, back by at
        most wide_return_cm."""
        cur = self.wide_offset_cm
        growing = abs(wanted) > abs(cur) and wanted * cur >= 0
        limit = self.p.wide_step_cm if growing else self.p.wide_return_cm
        self.wide_offset_cm = cur + max(-limit, min(limit, wanted - cur))

    def _wide_target(self, lane: LaneEstimate) -> Tuple[float, float]:
        """The steering point moved sideways by the shift, across the road's direction."""
        x, f = lane.target_cm
        h = math.radians(lane.heading_deg or 0.0)
        off = self.wide_offset_cm
        return x + off * math.cos(h), f - off * math.sin(h)

    # --- the far point: the outside line, early ----------------------------------------

    def _turn_ahead(self, lane: LaneEstimate, t: float) -> Tuple[int, float]:
        """(side, strength 0..1) of a turn ahead: a corner's line across within far_point_cm
        whose side was seen lately, else with uturn_cue an island's tip (both at full strength),
        else the far point far_bend_min_cm or more to a side (a ramp up to far_bend_full_cm).
        (0, 0) when none."""
        p = self.p
        if (p.corner and lane.corner_cm is not None and lane.corner_cm <= p.far_point_cm
                and self._seen_side != 0 and t - self._seen_side_t <= p.corner_side_keep_s):
            return self._seen_side, 1.0
        if p.uturn_cue and lane.uturn_side != 0:
            # an island's tip ahead: a U-turn to its side, held until the turn (#50: before the
            # real mat's second right U-turn the far point lay to the left in 47% of the frames)
            return lane.uturn_side, 1.0
        d = lane.far_side_cm
        if lane.far_point_cm is None or abs(d) < p.far_bend_min_cm:
            return 0, 0.0
        ramp = (abs(d) - p.far_bend_min_cm) / (p.far_bend_full_cm - p.far_bend_min_cm)
        return (1 if d > 0 else -1), min(1.0, ramp)

    def _far_wanted(self, lane: LaneEstimate, t: float) -> float:
        """The shift (cm, + = right) a turn ahead asks for: toward its outer side, up to the room."""
        side, strength = self._turn_ahead(lane, t)
        return -side * strength * self._wide_room(lane, self.p.uturn_cue and lane.uturn_side == side)

    def _exit_keep(self, lane: LaneEstimate, t: float) -> float:
        """At the end of a corner turn: the shift that keeps the car where it is, when that is
        to the turn's outer side (up to the room); else 0. With a turn the other way seen ahead:
        all the room there is, to that turn's outer side.
        The car comes out of a corner turn on its outer side. On this mat the right U-turn
        comes 30 cm after a right corner: steering back to the middle first, the car started
        the U-turn from the middle (run 161323, 13.4 s and 86.2 s; it had come out 2.2 cm to
        the outer side, just where the U-turn wants it)."""
        if self.p.corner_exit_hold_s <= 0 or not self.p.far_point or lane.target_cm is None:
            return 0.0
        room = self._wide_room(lane)
        if self._uturn_turn and not self.p.uturn_exit_hold:
            return 0.0
        if (self._next_side == -self.corner_side
                and t - self._next_side_t <= self.p.corner_side_keep_s):
            # a turn the other way seen during this one: across to its outer side at once (run
            # 165146, 36.3 s: out of the second left on the right, kept there, the right U-turn
            # just after it began from its inner side)
            return -self._next_side * room
        if self.p.uturn_cue and lane.uturn_side == -self.corner_side:
            return -lane.uturn_side * room              # a U-turn the other way ahead: the same
        keep = -lane.target_cm[0]
        if keep * self.corner_side >= 0:
            return 0.0                                  # came out on the inner side
        return max(-room, min(room, keep))

    def _exit_held(self, t: float) -> bool:
        """The shift that the last corner turn ended with (_exit_keep) still holds, for corner_exit_hold_s."""
        return (self._exit_shift != 0.0 and self._corner_end_t is not None
                and t - self._corner_end_t <= self.p.corner_exit_hold_s)

    def _uturn_out(self, lane: LaneEstimate) -> bool:
        """Moving out toward a U-turn's outer side (a tip held, the shift on that side), with
        uturn_out_wheel set: little time to get there, so the wheel may pull harder."""
        return (self.p.uturn_cue and self.p.uturn_out_wheel > 0 and lane.uturn_side != 0
                and self.wide_offset_cm * lane.uturn_side < 0)

    def _gentle_out(self, wheel: float, plain: float, out_wheel: float) -> float:
        """While the shift pulls the wheel outward, it goes at most out_wheel (far_out_wheel, or
        uturn_out_wheel toward a U-turn's outer side) from straight,
        unless the road alone asks for more (an S-bend before the turn).
        It also goes at most that far off the road's own wheel: when the road itself still
        turns toward the coming corner (the car is wide, or angled out of the last corner), the
        shift must not cancel that. Run 153217, 44 s, between two left corners: the road asked
        for 14, the shift made it 44, and the car came into the next corner 4 cm wide."""
        if self.wide_offset_cm == 0.0:
            return wheel
        out = 1.0 if self.wide_offset_cm > 0 else -1.0
        road = out * (plain - WHEEL_CENTER)
        limit = min(max(out_wheel, road), road + out_wheel)
        return WHEEL_CENTER + out * min(out * (wheel - WHEEL_CENTER), limit)

    # --- the steering point's distance ---------------------------------------------------

    def pursuit_cm(self) -> float:
        """How far ahead to put the steering point: farther the faster we go (the speed in
        force, forward only), so that the steering does not over-correct at speed. With
        steer_ahead_s also by the way that the car drives until it answers."""
        p = self.p
        v = car_specs.speed_cm_s(max(0.0, self.last.speed))
        farther = p.steer_lookahead_per_speed_s * v + p.steer_ahead_s * max(0.0, self.speed_cm_s())
        return max(p.steer_lookahead_cm, min(p.steer_lookahead_max_cm, p.steer_lookahead_cm + farther))

    def _on_long_straight(self, lane: LaneEstimate, t: float) -> bool:
        """With straight_speed: this frame and STRAIGHT_FRAMES of the last STRAIGHT_OF show the road going straight on far
        enough, and nothing else ahead (a line across, an island); the last turn ended STRAIGHT_REST_S ago, and a U-turn
        STRAIGHT_UTURN_CM ago."""
        straight = (self.p.straight_speed > 0 and lane.straight_ahead and lane.confidence >= Confidence.DASHES
                    and lane.corner_cm is None and lane.uturn_side == 0
                    and (self._corner_end_t is None or t - self._corner_end_t >= STRAIGHT_REST_S)
                    and (self._since_turn_cm >= STRAIGHT_UTURN_CM or not self._laps.after_uturn()))
        self._straight.append(straight)
        return straight and sum(self._straight) >= STRAIGHT_FRAMES

    def _cap(self, confidence: Confidence) -> float:
        """The top speed (%) for what is seen of the road: no cap with both edges, cap_dashes with the dashes (rising
        step by step up to cap_dashes_top while they stay steady), cap_one_edge with one edge."""
        if confidence == Confidence.DASHES:
            p = self.p
            if p.steady_dashes and self.steady_frames >= p.steady_min_frames:
                rise = p.cap_dashes_rise * (self.steady_frames - p.steady_min_frames + 1)
                return max(p.cap_dashes, min(p.cap_dashes_top, p.cap_dashes + rise))
            return p.cap_dashes
        if confidence == Confidence.ONE_EDGE:
            return self.p.cap_one_edge
        return 100.0

    def _memory(self, t: float) -> Command:
        """Lane lost (or not back yet): keep the wheel, drive slowly, then stop. After memory_timeout_s
        the ladder begins, or the car stands when it has no way to go back along."""
        if self.lost_since is None:
            self.lost_since = t
        if t - self.lost_since > self.p.memory_timeout_s:
            if self.ladder.has_history:          # we drove here: find the road again
                return self._start_ladder(t)
            return Command.stop()
        if self.last == Command.stop():
            return Command.stop()
        return Command(wheel=self.last.wheel, speed=min(self.last.speed, self.p.lost_speed))

    def _wanted_wheel(self, lane: LaneEstimate) -> Optional[float]:
        """The wheel that the lane alone asks for, None when it is lost."""
        if lane.confidence == Confidence.LOST or lane.target_cm is None:
            return None
        return self._steer(lane.target_cm)

    def _starts_turn_memory(self, lane: LaneEstimate) -> bool:
        """In a tight turn (a few commands in a row), the lane suddenly says "less
        turning" (or is lost).
        A clear turn the other way is believed (an S-bend), and so are both edges or
        the dashed center line in view."""
        last = self.last.wheel - WHEEL_CENTER
        if (self.turn_blocked or self.tight_frames < self.p.recover_frames
                or lane.confidence >= Confidence.DASHES):
            return False                                    # not (yet) in a tight turn
        wanted = self._wanted_wheel(lane)
        if wanted is None:
            return True
        side = math.copysign(1.0, last)
        if side * (wanted - WHEEL_CENTER) <= -self.p.turn_commit_wheel:
            return False                                    # clearly the other way
        return side * (wanted - self.last.wheel) < -self.p.turn_commit_drop

    def _turn_memory(self, lane: LaneEstimate, t: float) -> Optional[Command]:
        """The command while the turn memory is on, or None when it just ended.

            the lane agrees: it asks for a turn to the same side, at least about as tight as when the memory began
            over: the dashes or both edges are in view, turn_commit_s is gone, or the lane agreed in recover_frames
                frames in a row
            else go on: the wheel turn_commit_ramp nearer to full lock in every frame, at turn_commit_speed at most
        """
        p = self.p
        side = math.copysign(1.0, self.turn_start_wheel - WHEEL_CENTER)
        wanted = self._wanted_wheel(lane)
        if lane.confidence == Confidence.LOST:
            self.good_frames = 0
        # the lane "agrees" when it turns the same way at least about as much as when we started
        start = side * (self.turn_start_wheel - WHEEL_CENTER)
        if wanted is not None and side * (wanted - WHEEL_CENTER) >= start - p.turn_commit_drop:
            self.agree_frames += 1
        else:
            self.agree_frames = 0
        over = t - self.turn_since > p.turn_commit_s
        if lane.confidence >= Confidence.DASHES or over or self.agree_frames >= p.recover_frames:
            self.turn_since = None
            self.turn_blocked = True
            return None
        self.turn_wheel = min(WHEEL_MAX, max(0.0, self.turn_wheel + side * p.turn_commit_ramp))
        return Command(wheel=self.turn_wheel, speed=min(self.last.speed, p.turn_commit_speed))

    def step(self, lane: LaneEstimate, t: float) -> Command:
        """The command for this frame (t = time in seconds).

            the lane turned more than the car's own commands explain: a push, the doubt begins (_jolt_check)
            the ladder is at its last step, waiting, and a lane is seen: the ladder and the doubt are over
            in doubt, a lane with one edge counts as lost (_doubt)
            note the time since the last step, and how the car still moves by the commands it has not answered yet
            the ladder runs: its command
            else drive: the command that the road asks for, or the ladder's first one (_drive)
            a command of the driving is kept: a rewind replays the last ones backward
        """
        self._jolt_check(lane, t)
        if lane.confidence != Confidence.LOST and lane.heading_deg is not None:
            self._last_heading = lane.heading_deg
        if self.ladder.step == "wait" and lane.confidence != Confidence.LOST:
            # the ladder is over: any lane ends the wait and the doubt, then the usual gate
            self.ladder.end()
            self._doubting = False
            self.lost_since, self.good_frames = t, 0
        lane = self._doubt(lane)
        self._step_dt = t - self._last_t if self._last_t is not None and t > self._last_t else 0.0
        if self._step_dt > 0:
            self._dts.append(self._step_dt)
            self._given.append((self._last_t, t, self.last.wheel))
        self._last_t = t
        self._move = self._still_to_move(t)
        self._yaw, self._yaw_in = self._yaw_in, None
        self._all_deg += self._yaw or 0.0
        if self.ladder.active:
            self._interrupted()
            self.last = self._ladder_frame(lane, t)
            return self.last
        cmd = self._drive(lane, t)
        if not self.ladder.active:               # only driving goes into the history, never the ladder
            self.ladder.remember(cmd, self._frame_dt())
            if cmd.speed > 0:
                self._last_forward_wheel = cmd.wheel
        return cmd

    def _corner(self, lane: LaneEstimate, t: float) -> Optional[Command]:
        """A sharp corner: at corner_turn_cm (a left one at corner_turn_left_cm, when set; not
        within corner_rest_s of the last turn, or of the last turn to the same side with
        corner_rest_same_side), full lock to its side (the side seen last, up to
        corner_side_keep_s ago) until, for corner_done_frames in a row, a lane at least
        corner_done_confidence sure is seen near and straight ahead with no line across it
        nearer than corner_done_line_cm (any, when 0) (between corner_min_s and corner_max_s);
        "near" is at most corner_done_cm into the turn and corner_done_out_cm to its outer side
        (the car ended on the inner side; only after corner_done_out_s).
        The command while turning, or None (no corner turn now).

            no turn under way:
                move what is known of the corner ahead by the way driven, and add what this frame shows of it
                its side: as the line across names it; when no line did lately, as an island's tip or the far point
                    does. The path may make a left one a right one (_only_right_ahead)
                a U-turn? an island's tip on that side is ahead, or was passed just now, or one followed the last turn at once
                    one lap ago (lap_memory)
                by_line: the line across is near enough for a lock to that side, and enough of the last frames saw it
                by_path: a lock to the left that begins now ends where it should (_left_by_path)
                a lock waits already: drive on until the wait is over (_waited), or the lane is lost for too long
                by_path, and the line is not that near yet, or does not count yet (_resting): lock to the left
                not by_line, or too soon after the last turn (_resting): no turn
                by_line, but this lock has to wait (_must_wait): drive on
                else lock: the turn's angle, its votes and the plans start anew
            in the turn:
                add this frame's degrees, and note a tip or a bend to the other side: it is the next turn's
                straight ahead? with a U-turn the other way ahead, its place known: its circle fits (_approach_fits)
                    else: the lane is sure enough (_done_confidence), goes nearly straight ahead, no near line across
                done: straight ahead for corner_done_frames in a row, and turned long enough (_long_enough)
                    an island was seen, but not where it is, or a U-turn followed this turn one lap ago (lap_memory):
                        that end waits until uturn_wait_deg (uturn_wait_then_deg; or as far as this turn went one lap ago)
                    or the road goes to the other side for as many frames (_goes_other_way)
                done, or too long, or too far: keep what the next turn needs, and where the car came out; no turn
            the command: full lock to the turn's side (_opened: straight on for a moment) at _turn_speed
        """
        p = self.p
        if self.corner_since is None:
            # what is known of the corner ahead: moved by the way driven, and what this frame shows of it
            self._ahead_cm -= self._driven_cm()
            self._since_turn_cm += self._driven_cm()
            self._ahead_past -= self._ahead_side * (self._yaw if self._yaw is not None else self._own_yaw(self._step_dt))
            self._ends[-1].update(lane.left_lock_end_cm, self._driven_cm())
            self._ends[1].update(lane.right_lock_end_cm, self._driven_cm())
            self._line_seen.append(lane.corner_cm is not None)
            if lane.far_point_cm is not None and abs(lane.far_side_cm) >= p.far_bend_full_cm:
                self._far_side = self._vote_side(self._far_votes, 1 if lane.far_side_cm > 0 else -1, t, FAR_VOTE_S)
                self._far_side_t = t
            if lane.uturn_side != 0 and lane.uturn_seen_cm >= TIP_SEEN_CM:
                self._tip_side, self._tip_t = lane.uturn_side, t
            if self._left_tip_cm is not None:
                self._left_tip_cm -= self._driven_cm()
            if lane.uturn_side < 0 and lane.uturn_seen_cm >= TIP_SEEN_CM:
                self._left_tip_cm = lane.uturn_cm
            # its side: the line's own word, else the tip's, else the far point's
            if (lane.corner_cm is not None and lane.corner_side != 0
                    and not 0 < p.corner_side_max_cm < lane.corner_cm):
                self._seen_side = self._vote_side(self._side_votes, lane.corner_side, t, p.corner_side_keep_s)
                self._seen_side_t = t
                self._line_side_t = t
            elif (lane.corner_cm is not None and p.uturn_cue and lane.uturn_side != 0
                  and t - self._line_side_t > p.corner_side_keep_s):
                self._seen_side, self._seen_side_t = lane.uturn_side, t   # no side from the line: the tip's
            elif (lane.corner_cm is not None and p.corner_side_from_far and self._far_side != 0
                  and t - self._far_side_t <= p.corner_side_keep_s
                  and t - self._line_side_t > p.corner_side_keep_s):
                # no side from the line itself: where the road went, by the far point. Run
                # 190012, 22.4 s: the right U-turn's line at 13-14 cm with no side, no turn, the
                # car drifted; half a second before, the far point lay 7-12 cm to the right.
                # Only then, and it does not vote: run 204440, 46.8 s, at the second right
                # U-turn the far point was confused (left), its votes outweighed the line's
                # own side (right), and the car turned left at full lock
                self._seen_side, self._seen_side_t = self._far_side, t
            side = self._seen_side if t - self._seen_side_t <= p.corner_side_keep_s else 0
            if side < 0 and lane.corner_cm is not None and self._only_right_ahead():
                side = self._seen_side = 1
            # a U-turn: its tip is in view, or went out of view just now, or the last turn came out before it, or it was
            # one at this place one lap ago
            passed = ((self._tip_side == side and t - self._tip_t <= p.uturn_keep_s)
                      or (self._ahead_side == side and self._ahead_cm > 0)
                      or (self._then_uturn == side and self._since_turn_cm <= AT_ONCE_CM))
            left_tip = lane.uturn_side < 0 and lane.uturn_seen_cm >= TIP_SEEN_CM
            right_tip = lane.uturn_side > 0 and lane.uturn_seen_cm >= p.uturn_tip_seen_cm
            uturn = p.uturn_cue and side != 0 and (passed or (left_tip if side < 0 else right_tip))
            # near enough for the lock: by the line across, or by the path
            turn_cm = p.corner_turn_left_cm if side < 0 and p.corner_turn_left_cm > 0 else p.corner_turn_cm
            turn_cm += self._sooner_cm(p.corner_turn_at_cm_s)
            if uturn and p.uturn_turn_by_nose:
                turn_cm = max(turn_cm, self._uturn_turn_cm(side))
            known = uturn and self._came_out_before(side)
            by_line = (lane.corner_cm is not None and side != 0 and lane.corner_cm <= turn_cm
                       and sum(self._line_seen) >= (1 if known else p.corner_line_frames))
            by_path = p.path_lock and self._left_by_path(lane, t)
            # lock now, or drive on (None)
            if self._wait_cm is not None:
                away = lane.confidence == Confidence.LOST or (      # a glimpse of the lane is not the lane back
                    self.good_frames + 1 < p.recover_frames and self.ladder.has_history)
                lost = away and self.lost_since is not None and t - self.lost_since > p.memory_timeout_s
                if not self._waited(lane) and not lost:      # lost this near: lock, before the car backs up
                    return None
                side, uturn = self._wait_side, self._wait_uturn or (uturn and side == self._wait_side)
            elif by_path and (not by_line or (p.path_lock_again and self._resting(side, t))):
                side, uturn = -1, p.uturn_cue and left_tip     # (the line's own word counts only after corner_rest_s)
            elif not by_line or self._resting(side, t):
                return None
            elif self._must_wait(lane, side, uturn):
                return None
            # the lock begins: what belongs to one turn starts anew
            self._wait_cm = None
            self._forget_plans()
            self.corner_since, self.corner_side, self._seen_side, self._corner_done, self._other_way = t, side, 0, 0, 0
            self._start_angle()                        # from the next frame: this one's yaw came before
            self._next_side = 0
            self._uturn_turn = uturn
            self._laps.begins(side, self._since_turn_cm, self._all_deg)
            self._road_cm = None
            at_once = self._since_turn_cm <= AT_ONCE_CM
            self._own_speed = (0.0 if not at_once else p.uturn_after_turn_speed if uturn and self._corner_end_side == -side
                               else p.turn_again_speed if not uturn and self._corner_end_side == side else 0.0)
            self._path_turn = by_path and not by_line
            self._across_t = t
            self._approach, self._ahead_side = None, 0
            self._side_votes.clear()
            self._far_votes.clear()
            self._line_side_t = -math.inf
            self._doubting, self._trusted = False, 0   # our own turn: no push check, so no doubt either
        else:
            # in the turn: how far it has come, and what already shows of the next one
            held = t - self.corner_since
            if lane.uturn_side == -self.corner_side and lane.uturn_seen_cm >= TIP_SEEN_CM:
                self._tip_side, self._tip_t = lane.uturn_side, t    # the next lock's, when it comes at once
            if p.turn_by_angle:
                step = self._turn_step()
                self._turned += step
                self._all_deg += self.corner_side * step if self._yaw is None else 0.0
                self._turn_steps.append((min(self._step_dt, GAP_TURN_MAX_S), step))
                while sum(s for s, _ in self._turn_steps) - self._turn_steps[0][0] >= TURN_RATE_S:
                    self._turn_steps.popleft()
            if self.p.corner_exit_hold_s > 0 and lane.far_point_cm is not None:
                d = lane.far_side_cm
                if abs(d) >= p.far_bend_full_cm and (1 if d > 0 else -1) == -self.corner_side:
                    self._next_side, self._next_side_t = -self.corner_side, t
            # (a line ahead this early in the turn is the corner's own, however far: the old road still lies straight
            # ahead. Run 20261224_182022: a left lock begun 18 cm before its line was dropped after 14 deg, four times)
            early = self._by_angle() and self._turned < PATH_TURN_MIN_DEG
            line_far = lane.corner_cm is None or (0 < p.corner_done_line_cm < lane.corner_cm and not early)
            across = lane.corner_cm is not None and not 0 < p.corner_done_clear_cm < lane.corner_cm
            if across or lane.confidence == Confidence.LOST:
                self._across_t = t                     # (a view that shows nothing does not say that nothing is there)
            # does this frame allow the end? (out: how far to the turn's outer side the steering point may lie, below 0)
            out = -self._done_out(held, lane.confidence)
            if p.uturn_done_inner and self._uturn_turn and lane.confidence < p.corner_done_confidence:
                out = 0.0                              # a U-turn's one-edge end: the road on its inner side
            fits = self._approach_fits(lane)
            sure = self._done_confidence(held, t)
            if lane.heading_deg is not None:
                if lane.confidence >= p.corner_done_confidence:
                    self._sure = self._turned, self.corner_side * lane.heading_deg
                elif p.corner_done_first_sure and self._still_that_road(lane.heading_deg):
                    sure = min(sure, int(Confidence.ONE_EDGE))
            straight = fits if fits is not None else (
                        lane.confidence != Confidence.LOST and lane.confidence >= sure and line_far
                        and lane.heading_deg is not None
                        and -self._done_past(held, lane.confidence) <= self.corner_side * lane.heading_deg <= self._done_deg(lane)
                        and not (self._path_turn and self._by_angle() and self._turned < PATH_TURN_MIN_DEG)
                        and lane.target_cm is not None
                        and out <= self.corner_side * lane.target_cm[0]
                        and self.corner_side * self._target_then_cm(lane.target_cm) <= p.corner_done_cm)
            # ...and have enough frames allowed it?
            self._corner_done = self._corner_done + 1 if straight else 0
            done = self._long_enough(held) and (self._corner_done >= p.corner_done_frames
                                                or bool(fits) and p.uturn_fits_at_once
                                                and self._approach.known_frames >= p.corner_done_frames)
            self._then_uturn, self._then_deg = self._laps.last_time() if p.lap_memory and not self._uturn_turn else (0, None)
            on_to_uturn = self._approach is not None or self._then_uturn == -self.corner_side
            if fits is None and on_to_uturn and p.uturn_wait_deg > 0:
                # an island was seen in this turn (it may only flicker), but not where it is, or a U-turn followed it one
                # lap ago: the end that the lane allows waits for that
                self._end_waits = self._end_waits or done
                done = self._end_waits and (
                    self._turned + self._still_deg(0.5) >= (self._then_deg or p.uturn_wait_then_deg)
                    if p.uturn_wait_then_deg > 0 else self._turned >= p.uturn_wait_deg)
            self._other_way = self._other_way + 1 if fits is None and self._goes_other_way(lane) else 0
            done = done or self._other_way >= p.corner_done_frames
            if self._too_long(held) or self._past_max_angle() or done:
                # the turn is over: keep what the next one needs, and hold the car on the side where it came out
                self._corner_end_side = self.corner_side
                self._laps.ends(self._turned + self._still_deg(0.5), by_place=bool(fits))
                if self._approach is not None and self._approach.ready:
                    self._ahead_side, self._ahead_cm = self._approach.side, self._approach.tip_cm
                    self._ahead_past, self._ahead_moved = self._approach.past_deg, False
                if self._cam_s >= RATE_MIN_S and not self._too_long(held):   # not a stuck lock's ~0 deg/s
                    self._side_rate[self.corner_side] = self._cam_deg / self._cam_s
                self._exit_shift = self._exit_keep(lane, t)
                self.wide_offset_cm = self._exit_shift
                self.corner_since, self.corner_side, self._corner_end_t = None, 0, t
                self._since_turn_cm = 0.0
                self._road_cm, self._was_fast = self._laps.road_cm() if p.lap_road else None, False
                if p.corner_slow_ends:
                    self._corner_near_t = None
                self.lost_since, self.tight_frames, self.turn_blocked = None, 0, True
                if (fits or self._end_waits) and lane.confidence == Confidence.LOST:
                    # nothing in view says where to go now: straight on, not on with the lock
                    self.last = Command(wheel=WHEEL_CENTER, speed=self.last.speed)
                return None
        side = 0 if self._opened(lane) else self.corner_side
        return Command(wheel=float(WHEEL_CENTER + side * (WHEEL_MAX - WHEEL_CENTER)), speed=self._turn_speed())

    def _goes_other_way(self, lane: LaneEstimate) -> bool:
        """With corner_other_way_deg: the road ahead of this corner's lock goes to the other side, and so does the way
        to its steering point: an S-bend's second half. (A line across that goes on to the lock's own side says no.)"""
        p = self.p
        return (p.corner_other_way_deg > 0 and not self._uturn_turn and self._by_angle()
                and self._turned >= OTHER_WAY_MIN_DEG and lane.confidence != Confidence.LOST
                and lane.corner_side != self.corner_side and lane.heading_deg is not None and lane.target_cm is not None
                and self.corner_side * lane.heading_deg <= -p.corner_other_way_deg
                and self.corner_side * lane.target_cm[0] <= -OTHER_WAY_CM)

    @property
    def may_open(self) -> bool:
        """With path_open_cm: a left corner's lock, not opened so far, in the part of the turn (OPEN_DEG) in which the
        path shows where it will end."""
        return (self.p.path_open_cm != 0 and self.corner_since is not None and self.corner_side < 0
                and not self._uturn_turn and self._open_cm is None and self._by_angle()
                and OPEN_DEG[0] <= self._turned <= OPEN_DEG[1])

    def _opened(self, lane: LaneEstimate) -> bool:
        """With path_open_cm: this left lock's wheels are straight now, because it would end too far to the inner
        side: once, for as far as is missing to path_open_cm (a cm straight on moves the end out by the cosine of the
        angle that the car has turned by then)."""
        if self._open_cm is not None:
            self._open_cm -= self._driven_cm()
        elif self.may_open:
            self._turn_ends.update(lane.left_lock_end_cm, 0.0)       # (on its circle the car changes nothing about it)
            end = self._turn_ends.sure_cm(OPEN_READINGS)
            missing = self.p.path_open_cm - end if end is not None else 0.0
            if missing >= OPEN_LEAST_CM:
                self._open_cm = min(OPEN_MAX_CM, missing / math.cos(math.radians(self._turned + OPEN_ANSWER_DEG)))
        return self._open_cm is not None and self._open_cm > 0

    def _turn_speed(self) -> float:
        """The speed on the full-lock circle: turn_fast_speed until the turn is far enough to slow
        down for its end, or the road already lies straight ahead (unless corner_end_deg allows for the
        car's speed there), while the camera reads the angle; else corner_speed. In the turn's last part
        turn_leave_speed instead of turn_fast_speed, when there is one. A turn that followed another one at once may have a
        speed of its own instead of both (turn_again_speed, uturn_after_turn_speed)."""
        p = self.p
        slow = min(p.corner_speed, p.speed_max)
        until = p.uturn_fast_to_deg if self._uturn_turn else p.turn_fast_to_deg
        ending = self._corner_done > 0 and p.corner_end_deg <= 0
        if self._yaw is None or not self._by_angle() or self._turned >= until or ending:
            return slow
        if self._own_speed > 0:
            return self._own_speed
        leaving = p.turn_leave_speed > 0 and self._turned >= (p.uturn_leave_deg if self._uturn_turn else p.turn_leave_deg)
        return max(slow, p.turn_leave_speed if leaving else p.turn_fast_speed)

    def _resting(self, side: int, t: float, rest_s: Optional[float] = None) -> bool:
        """Too soon after the last corner turn for one to side (rest_s, else corner_rest_s)."""
        p = self.p
        return (self._corner_end_t is not None and t - self._corner_end_t < (rest_s or p.corner_rest_s)
                and not (p.corner_rest_same_side and side != self._corner_end_side))

    def _driven_cm(self) -> float:
        """How far the car drove since the last step: as measured, else by its command (a video gap: the car
        stood the rest)."""
        if self._seen_cm_s is not None:
            return max(0.0, self._seen_cm)
        return max(0.0, travel_cm_s(self.last, self.p)) * min(self._step_dt, GAP_TURN_MAX_S)

    def _left_end_moved_cm(self, again: bool) -> float:
        """How far the place where a left lock would end (turn_plan.lock_end) moved since the last step: with the car's way
        and, with path_again_by_yaw right after another left lock (again), with its turning, which swings the circle's
        center around the car: a turn to the left takes it back along the road."""
        moved = self._driven_cm()
        if again and self.p.path_again_by_yaw and self._yaw is not None:
            moved += lock_radius_cm(-1, self.p) * math.radians(self._yaw)
        return moved

    def _left_by_path(self, lane: LaneEstimate, t: float) -> bool:
        """With path_lock: a left corner's full lock begins now by the path along the road, unless
        something says the road goes to the right (a line across, the far point, an island's tip).

            again: the last turn was a left one too, and ended at most AGAIN_S ago (path_lock_again)
            follow over the frames where a left lock begun now would end (LockPlan)
            right: an island's tip lies to the right, or the line across or the far point said so lately
            line: this is the second of two left corners (again), and a line across has shown it since the first
            yes, when all of these hold:
                enough frames agree that the lock ends at path_lock_left_cm or a little past it (LockPlan.ready: a
                    second left corner needs fewer of them; with line fewer too, and then it may also end far past it)
                nothing says right
                the last turn did not end just now (path_rest_s)
                the car's circle does not cut through an island on the left (_tip_short_cm)
        """
        p = self.p
        again = (p.path_lock_again and self._corner_end_side < 0 and self._corner_end_t is not None
                 and t - self._corner_end_t <= AGAIN_S)
        self._plan.update(lane.left_lock_end_cm, self._left_end_moved_cm(again))
        lately = lambda since: t - since <= p.corner_side_keep_s
        right = (lane.uturn_side > 0 or (self._seen_side > 0 and lately(self._seen_side_t))
                 or (self._far_side > 0 and lately(self._far_side_t)))
        # (a line that named its own side since that turn: the far point's word may be from before it)
        line = (again and self._seen_side < 0 and self._line_side_t > self._corner_end_t
                and sum(self._line_seen) >= p.corner_line_frames)
        return (self._plan.ready(p.path_lock_left_cm, line, p.path_again_frames if again else 0) and not right
                and not self._resting(-1, t, p.path_rest_s) and (self._tip_short_cm(lane) or 0.0) <= 0)

    def _tip_short_cm(self, lane: LaneEstimate) -> Optional[float]:
        """How far the car must drive on before its left circle no longer cuts through the island (below 0: it is past
        that). None: no island's tip to the left was seen. The path is not enough: on the second white board
        (2026-12-24, 17:39 and 17:40) it cut in front of the island in single frames, and two locks began with the tip
        16-18 cm ahead."""
        if self._left_tip_cm is None:
            return None
        lag_cm = STEER_LAG_S * max(0.0, self.soon_cm_s())
        road_cm = lane.road_width_cm if lane.road_width_cm is not None else ROAD_CM
        return self.p.path_lock_left_cm - tip_lock_end(self._left_tip_cm, road_cm, -1, lag_cm, self.p)

    def _forget_plans(self) -> None:
        """Where a lock would end, and the lines across seen so far, are known no more: a lock has begun, or the
        car was moved."""
        self._plan.clear()
        self._left_tip_cm = None
        self._line_seen.clear()
        for ends in self._ends.values():
            ends.clear()

    def _only_right_ahead(self) -> bool:
        """With path_wait: the road's middle, seen past the corner, goes to the right, and no path to the left.
        A round corner's line across has hardly a side: simulated on real_board2, one frame of the last second
        read left before the first right corner, and the car locked left. (Not the other way round: a left corner
        may come from the path alone, and once that followed the floor beside the board.)"""
        right = self._ends[1].end_cm
        left_read = sum(side < 0 for _, side in self._side_votes)
        return (self.p.path_wait and right is not None and right > -RIGHT_NEAR_CM and self._ends[-1].end_cm is None
                and left_read < SIDE_SURE)

    def _short_cm(self, side: int, lane: LaneEstimate) -> Optional[float]:
        """With path_wait: how far the car must drive on before a lock to side ends where it should (below 0:
        it is past that). None: nothing says so. For a right corner that is the path's word. A left corner's line at
        corner_turn_left_cm is where the wider left circle needs it, so there only an island in the way holds the
        lock back. (The path's word did too: on the second white board, driven the other way round, until the line
        was 7-13 cm ahead, off the board four times in a row; runs 20261224_180222 and _180318.)"""
        if not self.p.path_wait:
            return None
        if side < 0:
            return self._tip_short_cm(lane)
        end = self._ends[side].end_cm
        return self.p.path_wait_cm - end if end is not None else None

    def _sooner_cm(self, at_cm_s: float) -> float:
        """How much farther ahead (cm) the line is when a lock begins, for a car faster than at_cm_s (0 = no faster
        car asks for it): it drives on until its wheels have answered."""
        return STEER_LAG_S * max(0.0, self.soon_cm_s() - at_cm_s) if at_cm_s > 0 else 0.0

    def _came_out_before(self, side: int) -> bool:
        """With uturn_turn_by_nose: the last turn came out before a U-turn to side, the car has not passed its tip, and
        has not backed up since (that turns it by up to 60 deg, which nobody counts)."""
        return (self.p.uturn_turn_by_nose and self._ahead_side == side and self._ahead_cm > 0
                and not self._ahead_moved)

    def _uturn_turn_cm(self, side: int) -> float:
        """How near a U-turn's line is when its lock to side begins: uturn_turn_cm, earlier for a car faster than
        uturn_turn_at_cm_s, and with uturn_turn_by_nose after a turn the other way: for a nose that points past the
        road, away from the island, and while the wheels still come back from that turn's lock."""
        p = self.p
        near = p.uturn_turn_cm + self._sooner_cm(p.uturn_turn_at_cm_s)
        if not self._came_out_before(side):
            return near
        if self._corner_end_t is not None:
            near += self.soon_cm_s() * max(0.0, SWING_S - (self._last_t - self._corner_end_t))
        nose = self._ahead_past - side * math.degrees(self._move[2])      # (it still turns as its last commands say)
        past, back = math.radians(max(-NOSE_MAX_DEG, min(NOSE_MAX_DEG, nose))), p.camera_to_rear_axle_cm
        # the rear axle's circle reaches radius * sin(past) deeper; the line's distance is read from the lens, along the
        # nose
        return (near + back + lock_radius_cm(side, p) * math.sin(past)) / math.cos(past) - back

    def _must_wait(self, lane: LaneEstimate, side: int, uturn: bool) -> bool:
        """A line across came within a corner's distance: True when the car drives on first, to a U-turn's own
        distance (uturn_turn_cm), and with path_wait until the lock ends where it should (_waited)."""
        p = self.p
        short = self._short_cm(side, lane)
        by_line = uturn and p.uturn_turn_cm > 0
        line_cm = lane.corner_cm - self._uturn_turn_cm(side) if by_line else 0.0
        if lane.corner_cm <= p.path_wait_line_cm:
            short = None
        if max(line_cm, short or 0.0) <= 0:
            return False
        self._wait_cm = line_cm if by_line else short
        self._wait_side, self._wait_uturn, self._wait_line = side, uturn, by_line
        self._wait_line_cm = lane.corner_cm
        return True

    def _waited(self, lane: LaneEstimate) -> bool:
        """True once the car has driven on as far as _must_wait said. The way and the line that began the wait go
        down by the car's motion, so the lock comes also when the line and the path are lost this near; a reading
        of the line close to it corrects the line's and a U-turn's own way, the path's word (path_wait) a corner's.
        With that line path_wait_line_cm ahead only a U-turn's own way still counts. (Not with any line: one frame
        showed another one 7.7 cm ahead, and past the corner the path is the next corner's.)

            the way left and the line's distance shrink by the way driven
            a line read near where that one must be by now: take the middle of the two
            a U-turn with its own distance: not over before its line is that near (_uturn_turn_cm)
            else the way left is what the path says now (_short_cm), when it says something
            the line is path_wait_line_cm near: over
            else over when no way is left, by the path's word too
        """
        p = self.p
        driven = self._driven_cm()
        self._wait_cm -= driven
        self._wait_line_cm -= driven
        if lane.corner_cm is not None and abs(lane.corner_cm - self._wait_line_cm) <= WAIT_MATCH_CM:
            self._wait_line_cm = (self._wait_line_cm + lane.corner_cm) / 2
        short = self._short_cm(self._wait_side, lane)
        if self._wait_line:
            self._wait_cm = self._wait_line_cm - self._uturn_turn_cm(self._wait_side)
            if self._wait_cm > 0:
                return False
        elif short is not None:
            self._wait_cm = short
        if self._wait_line_cm <= p.path_wait_line_cm:
            return True
        return self._wait_cm <= 0 and (short is None or short <= 0)

    def _long_enough(self, held: float) -> bool:
        """The turn may end: it was held for corner_min_s, or has turned corner_min_deg."""
        return held >= self.p.corner_min_s or (0 < self.p.corner_min_deg <= self._turned and self._by_angle())

    def _too_long(self, held: float) -> bool:
        """The turn has taken more than corner_max_s, and is not one that the camera still sees turning
        (corner_stuck_deg_s, over its last STUCK_DEG): such a one ends by its angle."""
        p = self.p
        if self._turned >= self._moved_deg + STUCK_DEG:
            self._moved_deg, self._moved_s = self._turned, held
        turning = p.corner_stuck_deg_s * (held - self._moved_s) <= STUCK_DEG and self._by_angle()
        return held > p.corner_max_s and not (p.corner_stuck_deg_s > 0 and turning)

    def _vote_side(self, votes: Deque[Tuple[float, int]], side: int, t: float, keep: float) -> int:
        """The corner's side, or the far point's: this frame's, or with corner_side_votes the side
        most of the frames within the last `keep` seconds saw (a tie: this frame's). On run 152404 a
        right corner was seen for 0.9 s; at the turn the car turned left at full lock off the
        board, so one frame must have read the side as left (the replay does not show which)."""
        if not self.p.corner_side_votes:
            return side
        votes.append((t, side))
        while votes and t - votes[0][0] > keep:
            votes.popleft()
        total = sum(s for _, s in votes)
        return side if total == 0 else (1 if total > 0 else -1)

    def _right_corner_ahead(self, lane: LaneEstimate, t: float) -> bool:
        """A right corner's line across within corner_out_from_cm (its side seen lately), no
        corner turn yet: the way into a right full lock (corner_out_right_cm, corner_pre_right_wheel)."""
        p = self.p
        if self._wait_cm is not None:
            return self._wait_side > 0
        return (p.corner and self.corner_since is None and lane.corner_cm is not None
                and lane.corner_cm <= p.corner_out_from_cm
                and self._seen_side > 0 and t - self._seen_side_t <= p.corner_side_keep_s)

    def _start_angle(self) -> None:
        """A corner turn's angle and its camera counts start again."""
        self._turned, self._turn_frames, self._turn_missing = 0.0, 0, 0
        self._sure = None
        self._end_waits = False
        self._open_cm = None
        self._turn_ends.clear()
        self._moved_deg = self._moved_s = 0.0
        self._cam_deg = self._cam_s = 0.0
        self._turn_by_time = False
        self._turn_steps.clear()

    def _still_deg(self, frames: Optional[float] = None) -> float:
        """With steer_ahead_s: how far (deg) the car still turns once this lock is told to end: until it answers, and
        for the frames that must agree first (corner_done_frames, less the one that says it). At 15 deg/s that was 5 deg; at 45 (run 20261224_235458) 15 to 20: the
        lock on the way to the real mat's second U-turn turned the car 126 deg, 105 at the slower speed, and it
        left the mat in the U-turn."""
        p = self.p
        turned_s = sum(s for s, _ in self._turn_steps)
        if p.steer_ahead_s <= 0 or turned_s <= 0:
            return 0.0
        rate = max(0.0, sum(deg for _, deg in self._turn_steps) / turned_s)
        frames = p.corner_done_frames - 1 if frames is None else frames
        return rate * (p.steer_ahead_s + frames * self._frame_dt())

    def _turn_step(self) -> float:
        """This frame's degrees toward the corner turn's side: the camera's yaw; in a frame without
        one, the camera's rate so far in this turn (from RATE_MIN_S of its frames; before that the
        last turn's to the same side), else the commands' yaw. The commands read the mat's right lock
        0.42-0.85x the camera's at 6.05 %, the left 1.09-1.30x at 7.06 % (2026-12-22/23 runs).
        A frame after a video gap counts at most GAP_TURN_MAX_S of it: the car stood the rest."""
        side, dt = self.corner_side, min(self._step_dt, GAP_TURN_MAX_S)
        self._turn_frames += 1
        if self._yaw is not None:
            self._cam_deg += side * self._yaw
            self._cam_s += dt
            return side * self._yaw
        rate = self._cam_deg / self._cam_s if self._cam_s >= RATE_MIN_S else self._side_rate.get(side)
        if rate is not None:
            return rate * dt
        self._turn_missing += 1                    # only the commands' guess counts as missing
        return side * self._own_yaw(dt)

    def _by_angle(self) -> bool:
        """The corner turn's gates count degrees: turn_by_angle on, and the commands' guess filled at
        most yaw_missing_max of the turn's frames (else its angle is mostly guessed: the seconds rule,
        for the rest of the turn, so the gates do not swap back and forth)."""
        p = self.p
        if not p.turn_by_angle or self._turn_by_time:
            return False
        if self._turn_frames >= MISSING_MIN_FRAMES and self._turn_missing > p.yaw_missing_max * self._turn_frames:
            self._turn_by_time = True
            return False
        return True

    def _past_max_angle(self) -> bool:
        """With turn_by_angle: the turn has gone past corner_max_deg (a U-turn: uturn_max_deg)."""
        p = self.p
        if not self._by_angle():
            return False
        cap = p.uturn_max_deg if self._uturn_turn and p.uturn_max_deg > 0 else p.corner_max_deg
        return 0 < cap < self._turned

    def _done_confidence(self, held: float, t: float) -> int:
        """How sure the lane must be to end the turn: corner_done_confidence, but one edge
        after corner_done_one_edge_s (when set; in a U-turn, uturn_done_one_edge_s), or with
        turn_by_angle past corner_done_one_edge_deg (uturn_done_one_edge_deg, or sooner by
        uturn_done_one_edge_then_deg; to the right
        corner_done_one_edge_right_deg, unless corner_done_clear_s says otherwise), or right after a
        frame that was that sure (corner_done_first_sure). On the real
        mat the car circled at full lock for 15-20 s three times, the road straight ahead with one
        edge in view, while the turn waited for the dashes or both edges (2026-12-22 run 131048);
        good turns took 5-11 s.

            gate: how far the turn must have come for one edge to end it (0 = one edge never does)
            the turn's angle is known: gate in degrees
                a U-turn: its own one; it is reached sooner when the car will have turned uturn_done_one_edge_then_deg
                    by the time it answers
                to the right: its own one, unless no line lay across the road for the last corner_done_clear_s
                else corner_done_one_edge_deg
            it is not known: gate in seconds, a U-turn's own or corner_done_one_edge_s
            the gate is reached, or the frame before showed the turn's end (corner_done_first_sure): one edge
            else corner_done_confidence
        """
        p = self.p
        if self._by_angle():
            gate, done = p.corner_done_one_edge_deg, self._turned
            if self._uturn_turn and p.uturn_done_one_edge_deg > 0:
                gate = p.uturn_done_one_edge_deg
                if 0 < p.uturn_done_one_edge_then_deg <= self._turned + self._still_deg():
                    gate = min(gate, self._turned)
            elif (self.corner_side > 0 and p.corner_done_one_edge_right_deg > 0
                  and not 0 < p.corner_done_clear_s <= t - self._across_t):
                gate = p.corner_done_one_edge_right_deg
        else:
            gate, done = p.corner_done_one_edge_s, held
            if self._uturn_turn and p.uturn_done_one_edge_s > 0:
                gate = p.uturn_done_one_edge_s         # a U-turn: one edge ends it only near its end
        if 0 < gate <= done or (p.corner_done_first_sure and self._corner_done > 0):
            return min(p.corner_done_confidence, int(Confidence.ONE_EDGE))
        return p.corner_done_confidence

    def _still_that_road(self, heading_deg: float) -> bool:
        """What this frame shows is the road this turn saw well just before: as much nearer to straight ahead as the
        car turned since."""
        if self._sure is None or not self._by_angle():
            return False
        since = self._turned - self._sure[0]
        return since <= SURE_DEG and abs(self._sure[1] - since - self.corner_side * heading_deg) <= SURE_OFF_DEG

    def _turned_enough(self, held: float) -> bool:
        """Far enough into the turn for the road to lie to its outer side: past corner_done_out_deg
        (a U-turn: not before its one-edge angle), or with the seconds past corner_done_out_s."""
        p = self.p
        if not self._by_angle():
            return held >= p.corner_done_out_s
        out_deg = p.corner_done_out_deg
        if self._uturn_turn and p.uturn_done_one_edge_deg > 0:
            out_deg = max(out_deg, p.uturn_done_one_edge_deg)
        return self._turned >= out_deg

    def _approach_fits(self, lane: LaneEstimate) -> Optional[bool]:
        """With corner_on_to_uturn and a U-turn the other way ahead: this turn may end, the car comes out
        of it where the U-turn's circle fits around the island. None: no such U-turn, or not enough seen
        of it yet (or the turn's angle is not measured): the lane's own view decides. A U-turn is never the
        way into another one: in it the outer line's own corner looked like a tip (simulated real_mat)."""
        if not self.p.corner_on_to_uturn or self._uturn_turn or not self._by_angle():
            return None
        tip = lane.uturn_side == -self.corner_side and lane.uturn_lateral_cm is not None
        if self._approach is None:
            if not tip:
                return None
            self._approach = UturnApproach(lane.uturn_side, self.p)
        heading = lane.heading_deg if lane.confidence != Confidence.LOST else None
        self._approach.update(heading, self._turned, (lane.uturn_lateral_cm, lane.uturn_cm) if tip else None,
                              lane.uturn_seen_cm if tip else 0.0)
        if not self._approach.ready:
            return None
        # (at once: now, when the right moment is nearer to this frame than to the next one)
        still = self._still_deg(0.5) if self.p.uturn_fits_at_once else self._still_deg()
        return self._approach.fits(still, SWING_S * self.soon_cm_s())

    def _done_deg(self, lane: LaneEstimate) -> float:
        """How far the road may still turn to this turn's side for the turn to end: corner_done_deg, or
        corner_end_deg once the car has answered; with
        corner_on_to_uturn and a U-turn the other way ahead, almost nothing. The inner side of this turn
        is the outer side of that one, and the car has no room to spare there: every cm it is short of
        it, it comes out of the U-turn over the line. Any tip counts here, at once and until the turn's end
        (uturn_tip_seen_cm is for the lock's begin only): a true one may only flicker, and with a false one the turn
        just goes on nearer to straight ahead."""
        if (self.p.corner_on_to_uturn and not self._uturn_turn
                and (self._approach is not None or lane.uturn_side == -self.corner_side)):
            return ON_TO_UTURN_DEG + self._still_deg()
        if self.p.corner_end_deg > 0:
            return max(self.p.corner_done_deg, self.p.corner_end_deg + self._still_deg())
        return self.p.corner_done_deg

    def _target_then_cm(self, target_cm: Tuple[float, float]) -> float:
        """How far to the side (+ = right) the steering point lies; with corner_end_deg, once the car has
        answered: it drives on along the lock's circle until then."""
        if self.p.corner_end_deg <= 0:
            return target_cm[0]
        side, turn = self.corner_side, math.radians(self._still_deg())
        radius = lock_radius_cm(side, self.p)
        move = (side * radius * (1 - math.cos(turn)), radius * math.sin(turn), side * turn)
        return seen_after(target_cm, move, self.p)[0]

    def _done_past(self, held: float, confidence: Confidence) -> float:
        """How far the other way (deg) the lane may turn for the turn to end (corner_done_past_deg)."""
        p = self.p
        if p.corner_done_past_deg <= 0 or confidence < p.corner_done_confidence or not self._turned_enough(held):
            return p.corner_done_deg
        return max(p.corner_done_deg, p.corner_done_past_deg)

    def _done_out(self, held: float, confidence: Confidence) -> float:
        """How far to the turn's outer side the road may be for the turn to end.
        A lane sure enough only by corner_done_one_edge_s must be near straight ahead: at the
        end of the right U-turn (run 155009, 61.5 s) the road still turned right (114 deg), then
        one edge read off the mat's border put it 6.6 cm to the outer side, the turn ended on
        that, and the car drove off the mat."""
        p = self.p
        if p.corner_done_out_cm <= 0 or confidence < p.corner_done_confidence or not self._turned_enough(held):
            return p.corner_done_cm
        return p.corner_done_out_cm

    def _drive(self, lane: LaneEstimate, t: float) -> Command:
        """One frame of driving, without the ladder: the first of these that applies gives the command.

            a corner turn begins or goes on: full lock (_corner)
            a tight turn whose road has left the view begins or goes on: turn on (_turn_memory)
            no lane, or it is not back for recover_frames yet: keep the wheel, slowly (_memory)
            else follow the road:
                the wheel toward the steering point, or to the left of it on the way to a right corner
                with far_point: toward the outer side of a turn ahead, or just after a turn on the side where the car
                    came out (_exit_held), but only gently outward (_gentle_out)
                on the way to a right corner: the wheel stays within its limits for that
                the speed: the lowest of the curvature's, the one for what is seen (_cap), speed_max (on a long straight
                    instead of all these straight_speed) and, when a corner
                    is near, corner_speed; it rises by speed_rise_per_frame at most, and drops at once
                count the frames in a row in a tight turn to one side: the turn memory begins only in such a turn
        """
        long_straight = self._on_long_straight(lane, t)
        if self.p.corner:
            held = self._corner(lane, t)
            if held is not None:
                self.turn_since = None
                self._interrupted()
                self.last = held
                return held
        if self.turn_since is None and self._starts_turn_memory(lane):
            self.turn_since, self.agree_frames = t, 0
            self.turn_wheel = self.turn_start_wheel = self.last.wheel
        if self.turn_since is not None:
            held = self._turn_memory(lane, t)
            if held is not None:
                self._interrupted()
                self.last = held
                return held

        if lane.confidence == Confidence.LOST:
            self.good_frames = 0
            self._interrupted()
            self.last = self._memory(t)
            return self.last

        self.good_frames += 1
        if self.lost_since is not None and self.good_frames < self.p.recover_frames:
            self._interrupted()
            self.last = self._memory(t)                  # not back yet
            return self.last
        self.lost_since = None
        self._steady(lane)
        # follow the road: the wheel
        right_ahead = self._right_corner_ahead(lane, t)
        if right_ahead and self.p.corner_out_right_cm > 0 and lane.target_cm is not None:
            x, y = lane.target_cm
            lane = replace(lane, target_cm=(x - self.p.corner_out_right_cm, y))
        plain = self._steer(lane.target_cm)              # the wheel for the road alone, no shift
        if self.p.far_point:
            wanted = self._far_wanted(lane, t)
            if wanted == 0.0 and self._exit_held(t):
                wanted = self._exit_shift
            self._wide_update(wanted)
            wheel = self._steer(self._wide_target(lane))
            out = self.p.uturn_out_wheel if self._uturn_out(lane) else self.p.far_out_wheel
            wheel = self._gentle_out(wheel, plain, out)
        else:
            wheel = plain
        if right_ahead:
            out_right = self.p.corner_out_right_wheel
            if self._uturn_out(lane):
                out_right = max(out_right, self.p.uturn_out_wheel)   # a right U-turn's line ahead
            wheel = min(max(wheel, WHEEL_CENTER - out_right), WHEEL_CENTER + self.p.corner_pre_right_wheel)
        # ...the speed: the lowest of the limits that hold now
        target = min(speed_for_curvature(lane.curvature, self.p), self._cap(lane.confidence), self.p.speed_max)
        rise = self.p.speed_rise_per_frame
        left_cm = self._road_cm - self._since_turn_cm if self._road_cm is not None else None    # to the next turn, by the last lap
        if long_straight and (not self.p.lap_road or left_cm is not None and left_cm > self.p.lap_brake_cm):
            target, rise = max(target, self.p.straight_speed), self.p.straight_rise_per_frame
            self._was_fast = True
        if self.p.corner and lane.corner_cm is not None and lane.corner_cm <= self.p.corner_slow_cm:
            self._corner_near_t = t
        if self._corner_near_t is not None and t - self._corner_near_t <= self.p.corner_side_keep_s:
            target = min(target, self.p.corner_speed)    # a corner ahead (seen lately): slow before turning
        if self._was_fast and left_cm is not None and abs(left_cm) <= self.p.lap_brake_cm:
            target = min(target, self.p.corner_speed)    # the end of that straight is near, by the last lap
        speed = min(target, self.last.speed + rise)
        # ...and whether this is a tight turn (_starts_turn_memory)
        tight = abs(wheel - WHEEL_CENTER) >= self.p.turn_commit_wheel
        if self.p.far_point and self.wide_offset_cm * (wheel - WHEEL_CENTER) > 0:
            tight = abs(plain - WHEEL_CENTER) >= self.p.turn_commit_wheel   # moving out: only the road's own turn counts
        if right_ahead:
            tight = False                               # the way into a corner turn: the turn does the turning
        same_side = (wheel - WHEEL_CENTER) * (self.last.wheel - WHEEL_CENTER) > 0
        self.tight_frames = self.tight_frames + 1 if tight and same_side else int(tight)
        self.last = Command(wheel=wheel, speed=speed)
        self.turn_blocked = False                       # a normal command: memory may start again
        return self.last
