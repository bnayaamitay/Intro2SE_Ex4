"""
When to lock the wheel for a corner, and when to let it go before a U-turn: the car's own full-lock
circle, laid on the road ahead.

The car turns a corner at full lock, on a circle whose size it cannot choose (16.4 cm to the left on
the mat, the road's own bends are tighter). So where it comes out of the corner is settled where the
lock begins. The line across the road says how far the corner is, but not at what angle the car comes
to it, and on the real mat it was often seen late: in 8 of 32 left locks of ten drives (2026-12-22/23)
the lock came 1.5-8 cm too late, the line first read at 11-15 cm.

`lock_end` answers from the whole path: a lock begun now, how far beside the road's center does it
end? The answer grows by about 1 cm for every cm driven, from the inner side of the next road to its
outer side; `LockPlan` follows it over the frames and says when it reaches the wanted place. Checked
against the phone's view of the real car at the second left corner: 0.3, -0.5 and -1.2 cm predicted at
the lock's start, -1.1, -0.4 and -1.3 cm where the car came out. At the first one the path's far end
was up to 2 cm off either way.

The line begins a lock too, and on a narrow road with rounded corners it did so 5 cm too early (a white
board, 2026-12-24). So with path_wait a lock waits for the same answer, to the right as well: from the path
moved onto the road's middle (`onto_middle`), and by the median of the last readings (`LockEnds`).
"""

from __future__ import annotations

import math
from collections import deque
from typing import Deque, List, Optional, Tuple

import numpy as np

from core import car_specs
from driver.params import Params
from driver.simple.path import Path
from driver.simple.points import DASH, LEFT, RIGHT, Points

FULL_DEG = 90.0         # a U-turn's offset is judged where it has turned this much: beyond, going on
                        # straight no longer moves the circle across the road
MIN_TURN_DEG = 75.0     # a path that bends less than this has no corner in view (or not all of it)
MIN_POINTS = 8          # a path shorter than this (4 cm) says nothing
STEER_LAG_S = 0.25      # from a picture to half the turn rate it commands (56 locks, 2026-12-22/23):
                        # the car drives on straight that long
SWING_S = 0.07          # ...from straight ahead: from the other full lock the wheels need this much longer (they go from
                        # the middle to a full lock in 0.09 s: 73 locks in four drives of 2026-12-25)
SIGHTINGS = 5           # so many frames must agree before a lock begins on the path's word...
MATCH_CM = 2.0          # ...each within this of where the car's motion puts the last ones
GAIN = 0.4              # how far one frame moves the estimate
MISSES = 3              # frames in a row that disagree start the estimate over (from the last one)...
BLIND_FRAMES = 12       # ...and so many without any answer drop it
LINE_SIGHTINGS = 3      # instead of SIGHTINGS where a line across shows the same corner (path_lock_again): at 16 cm/s
                        # five frames took 4 cm (run 20261225_123822, 93.4 s)
AGAIN_S = 1.0           # a left lock this soon after another left turn is the second of two (0.2-0.6 s on the pink mat;
                        # 0.8-1.8 s in run 20261225_134705, where the car crept: more changes no lock of that drive)
# A left lock is opened (path_open_cm) by where it will end as the path shows it in this part of the turn: before, the
# wheels have not answered yet; beyond, the path's end is often the next bend's (in most of the 20 left locks of
# three drives, 2026-12-25)
OPEN_DEG = (5.0, 35.0)
OPEN_ANSWER_DEG = 15.0  # ...so far the car turns on until its wheels are straight (0.25 s at 60 deg/s)
OPEN_LEAST_CM = 1.5     # ...for less than this it goes on as it is...
OPEN_MAX_CM = 6.0       # ...and it goes straight for this at most
OPEN_READINGS = 5       # ...by so many readings at least, the last of which must ask for it too. By three, 3 of the 6
                        # openings in 59 recorded left locks (2026-12-25) came from a misread first frame, for 2.7-3.5 cm:
                        # after one of them the path read -5.9, -2.6, -5.3 and -2.9
ENDS_KEEP_CM = 3.0      # LockEnds: a reading counts until the car has driven this far since (0.6-0.8 s)...
ENDS_READINGS = 9       # ...at most the last so many...
ENDS_LEAST = 3          # ...and so many must be there. On the white board of 20261224_145116 the readings
                        # before the first corner jumped between -6.5 and -10.5 cm, both far too early
LATE_CM = 3.5           # a corner first understood this far past the wanted place is not believed: both
                        # false ones in those ten drives appeared at once 6-8 cm to the outer side
# The path is mostly one line moved in by half the road's width, and it keeps one width for the whole road: where
# the road is wider or narrower than that (the pink mats' square outer corners; a board drawn by hand, 9-14.5 cm) it
# is up to 3 cm off the middle. The dashes lie on the middle, and so does the way between the two lines
DASH_NEAR = 0.45        # a dash belongs to the path when it is within this part of the road's width beside it...
LINE_NEAR = 0.9         # ...and a line within this part
DASH_GAP_CM = 0.8       # dash points farther apart than this, along the path and from each other, are two dashes
DASH_POINTS = 3         # a dash has at least so many points
DASH_REACH_CM = 3.0     # this near to a dash the lines are not asked
PAST_DEG = 45.0         # the middle must be seen where the road has turned this far: before the corner it says
                        # nothing about the road after it
RIGHT_TURN_DEG = 50.0   # a right corner is read from this much of its bend in view on (MIN_TURN_DEG is for the lock
                        # that begins by the path alone; this only makes one wait)
SAME_TURNS = 3          # LapMemory: this turn and the two before it are the place
MEMORY_TURNS = 24       # ...so many turns are kept (six a lap on the first pink mat)
SAME_ROAD_CM = 8.0      # LapMemory.road_cm: the road before a turn is as long as in the last lap, to within this much...
LAP_DEG = 75.0          # ...and the car has turned a whole circle since, to within this much (304-375 deg a lap in six drives)
ROAD_LAPS = 3           # ...the shortest of so many laps counts
AT_ONCE_CM = 18.0       # a turn follows another at once: after this much road at most. On the pink mats 2-15 cm lie between the two left
                        # turns and between them and the second U-turn, 22-53 cm before the corners (77 pairs in four drives). The time
                        # does not tell them apart: 0.1-1.0 s and 0.9-2.6 (sometimes the car crept from one left turn to the next)
UTURN_MIN_DEG = 135.0   # a turn of this much was a U-turn: 171-191 deg on the pink mats, their corners 78-117
STRAIGHT_OFF_CM = 2.0   # a path that stays this near to its chord goes straight on (runs_straight)...
STRAIGHT_NEAR_CM, STRAIGHT_NOSE_DEG = 4.5, 12.0     # ...and the car drives along it: the middle is this near beside the camera, the nose
                        # turned from it by no more. On the pink mat's long straight 0-4.5 cm and 0-9 deg; right after its
                        # first corner 6-25 deg (runs 20261227_122811, _123156, _123336)
# An island's tip is believed once the car has driven this far with it in view: for a left lock or a tip the
# car has passed to be a U-turn's, and for the way into a U-turn (UturnApproach) to end a turn. In ten
# drives of 2026-12-22/23 it was 2.9-28 cm for the true ones (in the turn before the U-turn 5-16.5) and
# 1.1 cm at most for the false ones: the second left corner's inner edge at the lens's dark corner (144744,
# 261.4 s; 230502, 62.6 s), two lines cut off by the view's side in the first right turn (144744, 223.7 s).
# At a right lock any tip still ahead does (a real U-turn's was seen in 4 frames, run 20261222_190012), unless
# uturn_tip_seen_cm asks for more. A way and not a time or a number of frames: a faster car or a slower computer
# sees less of the same tip
TIP_SEEN_CM = 2.0
# The way out of a turn into a U-turn the other way (UturnApproach), measured on three filmed drives
APPROACH_FAR_CM = 16.0  # the lane's heading is the road's before the U-turn while the island's tip is this
                        # far ahead of the rear axle (-7 to +9 deg off, median -1); nearer, the lane bends
                        # into the U-turn (8 deg off, up to 15)
APPROACH_PULL_DEG = 4.0 # ...but on the median it is pulled into the U-turn even there: the direction got from
                        # it was 4 deg off on those drives (-3 to +8), 5-8 deg on the simulated mat
APPROACH_SIGHTINGS = 5  # so many headings before their median counts
APPROACH_TURN_DEG = 45.0    # a heading by which the whole turn is less than this is not the next road's: it is
                        # the old road's, still straight ahead, or a wrong one (-76 deg in a right turn, 144744)
APPROACH_GAIN = 0.4     # how far one sighting of the tip moves the car's place beside the island
APPROACH_SHORT_DEG = 10.0   # ...and never ends more than this short of it
UTURN_TIP_CM = 5.0      # the U-turn's circle begins when the tip is this far ahead of the rear axle


def lock_radius_cm(side: int, params: Params) -> float:
    """The rear axle's circle at full lock to side (+1 right, -1 left)."""
    lock = params.max_steer_deg if side > 0 else params.max_steer_left_deg
    share = car_specs.MAT_STEER_SHARE if params.on_mat else 1.0
    return params.wheelbase_cm / math.tan(math.radians(lock * share))


def lock_end(path: Optional[Path], side: int, lag_cm: float, params: Params,
             min_turn_deg: float = MIN_TURN_DEG, full_deg: float = FULL_DEG) -> Optional[float]:
    """A full lock to side begun now, after lag_cm straight on: how far (cm) from the road's center the
    rear axle is once it has turned as far as the road does (full_deg at most), + = to the corner's
    outer side. None when the path shows no such corner (of min_turn_deg at least).

        turn: how far the road ahead of the car turns to side, full_deg at most; less than min_turn_deg: None
        the car: lag_cm straight on, then along its full-lock circle until it has turned as far
        the road: the first place ahead where it points that way
        the answer: how far the car is beside the road there
    """
    if path is None or len(path.xy) < MIN_POINTS:
        return None
    xy, back = path.xy, params.camera_to_rear_axle_cm
    bend = np.degrees(path.heading_at(path.s)) * side        # how far the road has turned to side, from the car
    ahead = xy[:, 1] > -back - 1.0
    if not ahead.any():
        return None
    turn = min(full_deg, float(bend[ahead].max()))
    if turn < min_turn_deg:
        return None
    a, r = math.radians(turn), lock_radius_cm(side, params)
    x, y = side * r * (1 - math.cos(a)), -back + lag_cm + r * math.sin(a)
    k = int(np.argmax(ahead & (bend >= turn - 1e-6)))        # where the road first points that way
    return float(side * ((y - xy[k, 1]) * math.sin(side * a) - (x - xy[k, 0]) * math.cos(a)))


def turn_end(path: Optional[Path], side: int, turned_deg: float, params: Params) -> Optional[float]:
    """lock_end for a full lock that has turned turned_deg so far: where it ends if it goes on."""
    return lock_end(path, side, 0.0, params, MIN_TURN_DEG - turned_deg, FULL_DEG - turned_deg)


def tip_lock_end(tip_cm: float, road_cm: float, side: int, lag_cm: float, params: Params) -> float:
    """lock_end by the island's tip, tip_cm ahead of the camera: the road's middle goes around it half a road beyond it."""
    return lock_radius_cm(side, params) + lag_cm - params.camera_to_rear_axle_cm - (tip_cm + road_cm / 2)


def runs_straight(path: Optional[Path], to_cm: float) -> bool:
    """Whether the car drives along a road that goes straight on to to_cm ahead of the camera: this frame's lines show the
    path that far, up to there it stays within STRAIGHT_OFF_CM of the straight line between its ends, and that line begins
    near the car and goes where the nose points (STRAIGHT_NEAR_CM, STRAIGHT_NOSE_DEG)."""
    if path is None:
        return False
    ahead, far = np.flatnonzero(path.xy[:, 1] > 0), np.flatnonzero((path.xy[:, 1] >= to_cm) & path.seen)
    if len(ahead) == 0 or len(far) == 0 or far[0] <= ahead[0]:
        return False
    near_cm = path.xy[ahead[0], 0]
    part = path.xy[ahead[0]:far[0] + 1] - path.xy[ahead[0]]
    if abs(near_cm) > STRAIGHT_NEAR_CM or abs(math.degrees(math.atan2(*part[-1]))) > STRAIGHT_NOSE_DEG:
        return False
    off = np.abs(part[-1, 0] * part[:, 1] - part[-1, 1] * part[:, 0]) / np.hypot(*part[-1])
    return bool(off.max() <= STRAIGHT_OFF_CM)


def _beside(path: Path, points: Points, kind: int, near_cm: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The points of one kind beside the path (not past its ends): (along it, sorted; how far to its right; their xy)."""
    xy = points.xy[points.kind == kind]
    if len(xy) == 0:
        return np.zeros(0), np.zeros(0), xy
    along, beside = path.nearest_s(xy), path.offset(xy)
    on = (np.abs(beside) <= near_cm) & (along > 0) & (along < path.length)
    order = np.argsort(along[on])
    return along[on][order], beside[on][order], xy[on][order]


def road_middle(path: Path, points: Points, width_cm: float) -> List[Tuple[float, float]]:
    """Where this frame shows the road's middle: (along the path, how far to its right). Each dash, and away from
    the dashes the middle between the two lines wherever both are in view."""
    along, beside, xy = _beside(path, points, DASH, DASH_NEAR * width_cm)
    # (inside a bend a dash is spread out along the path: there its points' own distance keeps it together)
    cuts = np.flatnonzero(np.minimum(np.diff(along), np.hypot(*np.diff(xy, axis=0).T)) > DASH_GAP_CM) + 1
    dashes = [(float(np.median(s)), float(np.median(d))) for s, d in zip(np.split(along, cuts), np.split(beside, cuts))
              if len(s) >= DASH_POINTS]
    (left_at, left, _), (right_at, right, _) = (_beside(path, points, kind, LINE_NEAR * width_cm)
                                                for kind in (LEFT, RIGHT))
    between = []
    for at in np.arange(0.5, path.length, 1.0):
        l = left[(np.abs(left_at - at) <= 1.0) & (left < 0)]
        r = right[(np.abs(right_at - at) <= 1.0) & (right > 0)]
        if len(l) and len(r) and all(abs(at - s) > DASH_REACH_CM for s, _ in dashes):
            between.append((float(at), float(np.median(l) + np.median(r)) / 2))
    return sorted(dashes + between)


def onto_middle(path: Optional[Path], points: Points, width_cm: float) -> Optional[Path]:
    """The path moved sideways onto the road's middle as this frame shows it (road_middle; between two places
    evenly, beyond the last ones as at them). None when it shows it at fewer than two, or nowhere past the
    corner (PAST_DEG)."""
    if path is None or len(path.xy) < MIN_POINTS:
        return None
    middle = road_middle(path, points, width_cm)
    if len(middle) < 2:
        return None
    at, by = np.array(middle).T
    if np.degrees(np.abs(path.heading_at(at))).max() < PAST_DEG:
        return None
    move, heading = np.interp(path.s, at, by), path.heading_at(path.s)
    return Path(path.xy + np.stack([move * np.cos(heading), -move * np.sin(heading)], axis=1), path.seen)


class LockEnds:
    """The last readings of lock_end to one side, moved with the car, and their median: what a lock that
    waits for its place goes by. (LockPlan begins a lock: there the frames must agree one by one.)"""

    def __init__(self):
        self.clear()

    def clear(self) -> None:
        """Forget the readings: the next ones are of another corner."""
        self._ends: Deque[Tuple[float, float]] = deque(maxlen=ENDS_READINGS)    # driven since, where it ends now

    def update(self, seen_cm: Optional[float], driven_cm: float) -> None:
        """This frame's lock_end (None: no corner in view), driven_cm after the last frame's."""
        moved = [(since + driven_cm, end + driven_cm) for since, end in self._ends]
        self._ends = deque([e for e in moved if e[0] <= ENDS_KEEP_CM], maxlen=ENDS_READINGS)
        if seen_cm is not None:
            self._ends.append((0.0, seen_cm))

    @property
    def end_cm(self) -> Optional[float]:
        """Where a lock begun now would end; None: too few readings."""
        return float(np.median([end for _, end in self._ends])) if len(self._ends) >= ENDS_LEAST else None

    def sure_cm(self, readings: int) -> Optional[float]:
        """The same by so many readings at least, and no farther to the inner side than the last one says."""
        return max(self.end_cm, self._ends[-1][1]) if len(self._ends) >= max(readings, ENDS_LEAST) else None


class LockPlan:
    """The predicted end of a lock to one side, followed over the frames."""

    def __init__(self):
        self.clear()

    def clear(self) -> None:
        """No corner is known: the next frame that shows one is the first."""
        self.end_cm: Optional[float] = None     # where a lock begun now would end (lock_end), None = no corner
        self.sightings = 0                      # frames that agree on it
        self._misses = 0

    def update(self, seen_cm: Optional[float], moved_cm: float) -> None:
        """This frame's lock_end (None: no corner in view); the car's own motion since the last frame moved it by
        moved_cm.

            the estimate moves with the car
            no corner in this frame: a miss; the BLIND_FRAMES-th in a row drops the estimate
            this frame agrees with it (within MATCH_CM): one more sighting, the estimate goes a part of the way there
            it says something else: a miss; the MISSES-th in a row starts over from what it says
            there was no estimate: this frame's is the first
        """
        if self.end_cm is not None:
            self.end_cm += moved_cm
        if seen_cm is None:
            self._misses += 1
            if self._misses >= BLIND_FRAMES:
                self.clear()
        elif self.end_cm is not None and abs(seen_cm - self.end_cm) <= MATCH_CM:
            self.end_cm += GAIN * (seen_cm - self.end_cm)
            self.sightings, self._misses = self.sightings + 1, 0
        else:
            self._misses += 1
            if self.end_cm is None or self._misses >= MISSES:
                self.end_cm, self.sightings, self._misses = seen_cm, 1, 0

    def ready(self, wanted_cm: float, line: bool = False, again_frames: int = 0) -> bool:
        """Lock now: enough frames, the last one too, agree that it ends at wanted_cm or past it. line: a line
        across shows the same corner: fewer frames will do, and one understood late is believed. again_frames
        (path_again_frames): so many that agree will do, and one frame after them may be missing or odd, with a line
        across too."""
        enough = LINE_SIGHTINGS if line else again_frames or SIGHTINGS
        return (self.end_cm is not None and self.sightings >= enough and self._misses <= (1 if again_frames else 0)
                and self.end_cm >= wanted_cm and (line or self.end_cm <= wanted_cm + LATE_CM))


class LapMemory:
    """The full locks of this drive, one after the other: what followed this turn the last time the car came to it. A
    lap is the same turns again, and SAME_TURNS of them in a row (to which side, a corner or a U-turn) tell one place of the
    pink mats from any other. (On one of 94 boards, random:15, they do not: a corner there waits as if a U-turn followed.)"""

    def __init__(self):
        self.clear()

    def clear(self) -> None:
        """The car was put down somewhere, or went back: it does not come to the next turn as in the last lap."""
        # side, cm of road before it, deg turned in all, whether an island's place ended it
        self._turns: Deque[Tuple[int, float, float, bool]] = deque(maxlen=MEMORY_TURNS)
        self._heads: Deque[float] = deque(maxlen=MEMORY_TURNS)      # which way the car pointed when each began (deg, all turning added up)

    def begins(self, side: int, after_cm: float, heading_deg: float = 0.0) -> None:
        """A turn to side begins, after_cm of road since the last one's end; heading_deg: all that the car has turned so far."""
        self._turns.append((side, after_cm, 0.0, False))
        self._heads.append(heading_deg)

    def ends(self, turned_deg: float, by_place: bool = False) -> None:
        """...and is over: it will have turned the car so many degrees when its wheels answer. by_place: the place of the
        next U-turn's island ended it (UturnApproach)."""
        if self._turns:
            self._turns[-1] = self._turns[-1][:2] + (turned_deg, by_place)

    def road_cm(self) -> Optional[float]:
        """The last turn is over: how long was the road from here to the next one in the last laps? None = not known.

            from the newest turn before this one back: was it this turn, in a lap before?
                it went to the same side, a corner or a U-turn as this one, and so did the one before it
                the road between the two was as long (SAME_ROAD_CM)
                since then the car has turned a whole circle, or several (LAP_DEG)
            then the road after it is an answer. Of the last ROAD_LAPS of them the shortest counts: a turn that begins
            sooner than the car expects costs more than one that begins later
        """
        turns, heads = list(self._turns), list(self._heads)
        kinds = [(side, turned_deg >= UTURN_MIN_DEG) for side, _, turned_deg, _ in turns]
        roads: List[float] = []
        for k in range(len(turns) - 2, 0, -1):
            turned_deg = abs(heads[-1] - heads[k])
            circles = max(1, round(turned_deg / 360.0))
            if (len(roads) < ROAD_LAPS and kinds[k - 1:k + 1] == kinds[-2:] and abs(turns[k][1] - turns[-1][1]) <= SAME_ROAD_CM
                    and abs(turned_deg - 360.0 * circles) <= LAP_DEG):
                roads.append(turns[k + 1][1])
        return min(roads, default=None)

    def after_uturn(self) -> bool:
        """Whether the last turn was a U-turn."""
        return bool(self._turns) and self._turns[-1][2] >= UTURN_MIN_DEG

    def last_time(self) -> Tuple[int, Optional[float]]:
        """For a corner (a U-turn is never followed at once by another one to its own side, and is not asked about): the
        side of the U-turn that followed it at once the last time it came (0 = none did, or not known), and how far this
        turn turned the car the last time the island's place ended it (None = it never did).

            from the newest turn before this one back: was it a corner to this side, and were the SAME_TURNS - 1 before it
                the same as those before this one? Then it was this turn in a lap before
                the turn after it was no U-turn, or did not begin at once: no more laps are asked
                else its side is the answer, and with the island's place this turn's angle too
        """
        turns, uturn = list(self._turns), 0
        kinds = [(side, turned_deg >= UTURN_MIN_DEG) for side, _, turned_deg, _ in turns]
        for k in range(len(turns) - 2, SAME_TURNS - 2, -1):
            if kinds[k] == (turns[-1][0], False) and kinds[k - SAME_TURNS + 1:k] == kinds[len(turns) - SAME_TURNS:-1]:
                side, after_cm, turned_deg, _ = turns[k + 1]
                if after_cm > AT_ONCE_CM or turned_deg < UTURN_MIN_DEG:
                    break
                uturn = uturn or side
                if turns[k][3]:
                    return uturn, turns[k][2]
        return uturn, None


class UturnApproach:
    """The way out of a turn into a U-turn the other way: where that U-turn's circle would lie if this
    turn ended now. The circle fills both roads, so its center belongs on the island's axis; the car
    has to come in one radius beside it. The road's direction is read from the lane while the tip is
    far ahead, and from then on follows the turn the camera measured. The car's place beside the island
    comes from the tip, and between its sightings from this turn's own circle."""

    def __init__(self, side: int, params: Params):
        """A turn to the other side than the U-turn's has begun: nothing is known of its way out yet."""
        self.side = side                            # the U-turn's, +1 right, -1 left
        self.past_deg: Optional[float] = None       # the nose past the road's direction, away from the island
        self.center_cm: Optional[float] = None      # the circle's center beside the axis, + = away from the island
        self._ways: List[float] = []                # the road's direction, from where the nose was at the turn's start
        self._seen_cm, self._held_cm = 0.0, 0.0     # driven with the tip in view: in all, and by the last frame
        self.known_frames = 0                       # so many frames have passed since enough was seen (ready)
        self._turned = 0.0
        self._at: Optional[Tuple[float, float]] = None      # the rear axle: beside the axis, before the tip (cm)
        self._radius_cm, self._turn_cm = lock_radius_cm(side, params), lock_radius_cm(-side, params)
        self._back_cm = params.camera_to_rear_axle_cm
        self._wanted_cm, self._past_max_deg = params.uturn_center_cm, params.uturn_past_deg
        self._by_nose = params.uturn_turn_by_nose

    @property
    def ready(self) -> bool:
        """Enough was seen to say where the car comes out: the road's direction in APPROACH_SIGHTINGS frames, and the
        island's tip over TIP_SEEN_CM of the way."""
        return len(self._ways) >= APPROACH_SIGHTINGS and self._seen_cm >= TIP_SEEN_CM

    @property
    def tip_cm(self) -> float:
        """How far ahead of the rear axle the tip is, along the road (once ready)."""
        return self._at[1]

    def update(self, heading_deg: Optional[float], turned_deg: float, apex: Optional[Tuple[float, float]],
               seen_cm: float) -> None:
        """This frame's lane heading (+ = right, None = no lane), how far this turn has turned the car,
        the island's tip (lateral, forward of the lens; None = not in view) and how far the car drove with it
        in view (it starts over when the tip was lost and is seen again: the stretches are added up).

            add up how far the car drove with the tip in view
            tip and lane in view: note the road's direction by the lane's heading, counted from where the turn began,
                while the tip is still far ahead (APPROACH_FAR_CM), and not when it is the old road's direction
            too little was seen yet (ready): nothing more
            past_deg: the median of those directions, and how far the car has turned since the turn began
            the car's place beside the island and before its tip moves on along this turn's own circle
            with the tip in view, it goes a part of the way (APPROACH_GAIN) to where the tip puts it
            center_cm: the U-turn's circle, if this turn ended here and the car went straight on to it
        """
        self._seen_cm += seen_cm - self._held_cm if seen_cm >= self._held_cm else seen_cm    # less: seen anew
        self._held_cm = seen_cm
        if apex is not None and heading_deg is not None:
            way = self.side * heading_deg - APPROACH_PULL_DEG - turned_deg
            past = math.radians((float(np.median(self._ways)) if self._ways else way) + turned_deg)
            if way <= -APPROACH_TURN_DEG and self._beside(apex, past)[1] >= APPROACH_FAR_CM:
                self._ways.append(way)
        if not self.ready:
            return
        self.known_frames += 1
        self.past_deg = float(np.median(self._ways)) + turned_deg
        past, was = math.radians(self.past_deg), math.radians(self.past_deg - (turned_deg - self._turned))
        self._turned = turned_deg
        if self._at is not None:
            self._at = (self._at[0] + self._turn_cm * (math.cos(was) - math.cos(past)),
                        self._at[1] - self._turn_cm * (math.sin(past) - math.sin(was)))
        if apex is not None:
            seen = self._beside(apex, past)
            self._at = seen if self._at is None else (self._at[0] + APPROACH_GAIN * (seen[0] - self._at[0]),
                                                      self._at[1] + APPROACH_GAIN * (seen[1] - self._at[1]))
        x, y = self._at
        self.center_cm = self._center(x, y, past)

    def _begin_cm(self, past: float) -> float:
        """How far ahead the tip is where the U-turn's lock must take hold: earlier for a nose past the road
        (uturn_turn_by_nose), whose circle reaches as much deeper into the U-turn. past: past_deg in rad."""
        return UTURN_TIP_CM + (self._radius_cm * math.sin(past) if self._by_nose else 0.0)

    def _center(self, x: float, y: float, past: float) -> float:
        """Where the U-turn begins after going straight on from (x, y), and its circle's center from there: how far it
        lies beside the island's axis (cm, signs as center_cm). past: past_deg in rad."""
        return x + max(0.0, y - self._begin_cm(past)) * math.sin(past) - self._radius_cm * math.cos(past)

    def _beside(self, apex: Tuple[float, float], past: float) -> Tuple[float, float]:
        """The rear axle's place from the tip's: beside the island's axis and before its tip (cm). apex is the tip as
        the lens sees it (lateral, forward), past is past_deg in rad."""
        lateral, ahead = self.side * apex[0], apex[1] + self._back_cm
        return (lateral * math.cos(past) - ahead * math.sin(past), lateral * math.sin(past) + ahead * math.cos(past))

    def fits(self, still_deg: float = 0.0, swing_cm: float = 0.0) -> bool:
        """End the turn now: the circle fits around the island, or the nose is as far past as it may be (or, with
        uturn_turn_by_nose, the U-turn has to begin), once the car has turned still_deg more: it does that before it
        answers. swing_cm: how far it drives while its wheels swing over from this lock (SWING_S).

            too little was seen (ready): no
            take the car still_deg on along this turn's circle
            its nose is still more than APPROACH_SHORT_DEG short of the road's direction there: no
            the U-turn's circle lies uturn_center_cm or more to the car's side of the island's axis: yes
            or the nose is uturn_past_deg past the road's direction: yes
            or, with uturn_turn_by_nose, the U-turn's lock must take hold by then (_begin_cm): yes
        """
        if not self.ready:
            return False
        past_deg, center, ahead = self.past_deg + still_deg, self.center_cm, self._at[1]
        past = math.radians(past_deg)
        if still_deg > 0:
            was = math.radians(self.past_deg)
            ahead -= self._turn_cm * (math.sin(past) - math.sin(was))
            center = self._center(self._at[0] + self._turn_cm * (math.cos(was) - math.cos(past)), ahead, past)
        late = self._by_nose and ahead <= self._begin_cm(past) + swing_cm
        return past_deg >= -APPROACH_SHORT_DEG and (center >= self._wanted_cm or past_deg >= self._past_max_deg or late)
