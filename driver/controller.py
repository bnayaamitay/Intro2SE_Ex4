"""
From the lane estimate to a driving command (wheel + speed).

Steering: "pure pursuit" — pick a point on the lane center a little ahead and
turn the wheels so the car's path goes through it.

Speed: fast on straights, slow in sharp turns, slower when we are less sure of
the lane. Speed goes up a little each frame but drops at once.

Memory mode: if the lane is lost, keep the last wheel and drive slowly; if it
stays lost for too long, stop. Coming back needs a few good frames in a row.

Turn memory: in a hairpin the road after the turn is out of the camera's view,
so the lane estimate suddenly jumps toward "straight" (or is lost). If that
happens while we are already in a tight turn, keep turning the same way, a
little harder each frame and slowly, until the lane agrees again, both edges
are seen, or a short time passes.
"""

from __future__ import annotations

import math
from typing import Optional, Tuple

import numpy as np

from core.controls import WHEEL_CENTER, WHEEL_MAX, Command
from driver.lane import Confidence, LaneEstimate
from driver.params import Params


def steer_to_wheel(target_cm: Tuple[float, float], params: Params) -> float:
    """Wheel (50 = straight, higher = right) that steers toward target_cm.

    target_cm is (lateral cm, + right; forward cm from the camera). Not clamped
    here: Command clamps it to 0..100.
    """
    x, forward = target_cm
    y = forward + params.camera_to_rear_axle_cm
    dist2 = x * x + y * y
    if dist2 <= 0:
        return float(WHEEL_CENTER)
    delta = math.degrees(math.atan(2 * params.wheelbase_cm * x / dist2))
    half = WHEEL_MAX - WHEEL_CENTER
    return WHEEL_CENTER + params.steer_gain * (delta / params.max_steer_deg) * half


def speed_for_curvature(kappa: float, params: Params) -> float:
    """Speed % for a curvature (1/cm), from the speed table (linear, clamped at the ends)."""
    ks = [k for k, _ in params.speed_table]
    ss = [s for _, s in params.speed_table]
    return float(np.interp(abs(kappa), ks, ss))


class Controller:
    def __init__(self, params: Params):
        self.p = params
        self.last = Command.stop()
        self.lost_since: Optional[float] = None   # time the lane was lost, None = not lost
        self.good_frames = 0
        self.turn_since: Optional[float] = None   # time the turn memory started, None = off
        self.turn_wheel = float(WHEEL_CENTER)
        self.turn_start_wheel = float(WHEEL_CENTER)
        self.agree_frames = 0
        self.turn_blocked = False   # after a turn memory, no new one before a normal command
        self.tight_frames = 0       # commands in a row turning tightly the same way

    @property
    def in_turn_memory(self) -> bool:
        return self.turn_since is not None

    def _cap(self, confidence: Confidence) -> float:
        if confidence == Confidence.DASHES:
            return self.p.cap_dashes
        if confidence == Confidence.ONE_EDGE:
            return self.p.cap_one_edge
        return 100.0

    def _memory(self, t: float) -> Command:
        """Lane lost (or not back yet): keep the wheel, drive slowly, then stop."""
        if self.lost_since is None:
            self.lost_since = t
        if t - self.lost_since > self.p.memory_timeout_s or self.last == Command.stop():
            return Command.stop()
        return Command(wheel=self.last.wheel, speed=min(self.last.speed, self.p.lost_speed))

    def _wanted_wheel(self, lane: LaneEstimate) -> Optional[float]:
        if lane.confidence == Confidence.LOST or lane.target_cm is None:
            return None
        return steer_to_wheel(lane.target_cm, self.p)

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
        """The command while the turn memory is on, or None when it just ended."""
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
        if (lane.confidence >= Confidence.DASHES or t - self.turn_since > p.turn_commit_s
                or self.agree_frames >= p.recover_frames):
            self.turn_since = None
            self.turn_blocked = True
            return None
        self.turn_wheel = min(WHEEL_MAX, max(0.0, self.turn_wheel + side * p.turn_commit_ramp))
        return Command(wheel=self.turn_wheel, speed=min(self.last.speed, p.turn_commit_speed))

    def step(self, lane: LaneEstimate, t: float) -> Command:
        """The command for this frame (t = time in seconds)."""
        if self.turn_since is None and self._starts_turn_memory(lane):
            self.turn_since, self.agree_frames = t, 0
            self.turn_wheel = self.turn_start_wheel = self.last.wheel
        if self.turn_since is not None:
            held = self._turn_memory(lane, t)
            if held is not None:
                self.last = held
                return held

        if lane.confidence == Confidence.LOST:
            self.good_frames = 0
            self.last = self._memory(t)
            return self.last

        self.good_frames += 1
        if self.lost_since is not None and self.good_frames < self.p.recover_frames:
            self.last = self._memory(t)                  # not back yet
            return self.last
        self.lost_since = None

        wheel = steer_to_wheel(lane.target_cm, self.p)
        target = min(speed_for_curvature(lane.curvature, self.p), self._cap(lane.confidence))
        speed = min(target, self.last.speed + self.p.speed_rise_per_frame)
        tight = abs(wheel - WHEEL_CENTER) >= self.p.turn_commit_wheel
        same_side = (wheel - WHEEL_CENTER) * (self.last.wheel - WHEEL_CENTER) > 0
        self.tight_frames = self.tight_frames + 1 if tight and same_side else int(tight)
        self.last = Command(wheel=wheel, speed=speed)
        self.turn_blocked = False                       # a normal command: memory may start again
        return self.last
