"""
From the lane estimate to a driving command (wheel + speed).

Steering: "pure pursuit" — pick a point on the lane center a little ahead and
turn the wheels so the car's path goes through it.

Speed: fast on straights, slow in sharp turns, slower when we are less sure of
the lane. Speed goes up a little each frame but drops at once.

Memory mode: if the lane is lost, keep the last wheel and drive slowly; if it
stays lost for too long, stop. Coming back needs a few good frames in a row.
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

    def step(self, lane: LaneEstimate, t: float) -> Command:
        """The command for this frame (t = time in seconds)."""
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
        self.last = Command(wheel=wheel, speed=speed)
        return self.last
