"""
C: the camera's mount (horizon row and yaw) from a straight road, at the start of a run.

The car stands centred and straight on a straight section. For a second, each frame's typed
points (left edge, right edge, dashes; the simple driver's stage 1) are mapped back to
undistorted frame pixels, where the road's lines are straight and meet at one point, the
vanishing point straight ahead. Its row is the horizon row; its column gives the yaw
(driver/camera.py: u = cx - f tan(yaw)). The result is refused, keeping the mount as it was,
when it cannot be trusted (see MountCalibration.result).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import numpy as np

from core import car_specs
from core.lens import Lens
from driver.birdseye import BirdsEye
from driver.camera import Mount, car_calibration, pinhole, pitch_deg
from driver.params import Params
from driver.simple.path import bev_to_cm, cm_to_bev
from driver.simple.points import DASH, LEFT, RIGHT, Points

MIN_LINE_ROWS = 40.0        # a line counts when its points span this many rows
STILL_PX = 3.0              # the vanishing point stays this close to its median...
STILL_SHARE = 0.8           # ...in this share of the frames
MAX_DEG = 3.0               # farther than this from the measured mount: refused
WIDTH_CM = (9.0, 15.0)      # the road's width after calibration, at WIDTH_AT_CM ahead
WIDTH_AT_CM = 15.0
PARALLEL_DEG = 3.0          # the two edges after calibration


def _fit(px: np.ndarray) -> Optional[Tuple[np.ndarray, float]]:
    """The line through the points (total least squares) as (unit normal n, c): n . p = c.
    None when the points span fewer than MIN_LINE_ROWS rows."""
    if len(px) < 2 or np.ptp(px[:, 1]) < MIN_LINE_ROWS:
        return None
    centre = px.mean(axis=0)
    _, _, vt = np.linalg.svd(px - centre)
    n = vt[1]
    return n, float(n @ centre)


def vanishing_point(lines: Sequence[np.ndarray]) -> Optional[Tuple[float, float]]:
    """The common point of the lines (each (N, 2) pixels), least squares; None with fewer
    than two lines long enough, or lines too close to parallel."""
    fits = [f for f in (_fit(np.asarray(l, float).reshape(-1, 2)) for l in lines) if f is not None]
    if len(fits) < 2:
        return None
    A = np.array([n for n, _ in fits])
    b = np.array([c for _, c in fits])
    M = A.T @ A
    if np.linalg.cond(M) > 1e6:
        return None
    u, v = np.linalg.solve(M, A.T @ b)
    return float(u), float(v)


@dataclass
class MountResult:
    ok: bool
    mount: Mount            # the new mount when ok, else the one it had
    reason: str             # what to show: the result, or why it was refused


class MountCalibration:
    """Collects a second of frames' points, then gives the mount (see the module docstring).
    birdseye: the view the points were found in (the current calibration)."""

    def __init__(self, birdseye: BirdsEye, params: Params, lens: Optional[Lens] = None,
                 mount: Mount = Mount(), seconds: float = 1.0):
        self.birdseye, self.params, self.lens, self.mount = birdseye, params, lens, mount
        self.seconds = seconds
        self._t0: Optional[float] = None
        self._frames = 0
        self._vps: List[Tuple[float, float]] = []
        self._last_lines: Optional[dict] = None

    def add(self, points: Points, t: float) -> None:
        if self._t0 is None:
            self._t0 = t
        self._frames += 1
        lines = {}
        for kind in (LEFT, RIGHT, DASH):
            xy = points.xy[points.kind == kind]
            if len(xy) >= 2:
                px = self.birdseye.bev_to_pinhole(cm_to_bev(self.birdseye, xy))
                if _fit(px) is not None:
                    lines[kind] = px
        vp = vanishing_point(list(lines.values()))
        if vp is not None:
            self._vps.append(vp)
            self._last_lines = lines

    def done(self, t: float) -> bool:
        return self._t0 is not None and t - self._t0 >= self.seconds - 1e-9

    def _refuse(self, reason: str) -> MountResult:
        return MountResult(False, self.mount, reason)

    def result(self) -> MountResult:
        if not self._vps or len(self._vps) * 2 <= self._frames:
            return self._refuse("fewer than two road lines seen: put the car on a straight section")
        vps = np.array(self._vps)
        med = np.median(vps, axis=0)
        if np.mean(np.hypot(*(vps - med).T) <= STILL_PX) < STILL_SHARE:
            return self._refuse("the picture moved: keep the car and the camera still")
        fx, fy, cx, _ = pinhole(self.lens)
        new = Mount(horizon_row=float(med[1]), yaw_deg=math.degrees(math.atan((cx - med[0]) / fx)))
        pitch = pitch_deg(new, self.lens) - pitch_deg(Mount(), self.lens)
        if abs(pitch) > MAX_DEG or abs(new.yaw_deg) > MAX_DEG:
            return self._refuse(f"pitch {pitch:+.1f}, yaw {new.yaw_deg:+.1f} deg: more than "
                                f"{MAX_DEG:.0f} degrees from the measured mount")
        check = self._check_road(new)
        if check:
            return self._refuse(check)
        return MountResult(True, new, f"Calibrated: pitch {pitch:+.1f}, yaw {new.yaw_deg:+.1f} deg")

    def _check_road(self, mount: Mount) -> Optional[str]:
        """Why the road seen through the new mount is not a straight road of the mat's width
        (None when it is)."""
        be = BirdsEye(self.params, car_calibration(mount, self.lens))
        fits = {}
        for kind, px in self._last_lines.items():
            xy = bev_to_cm(be, be.pinhole_to_bev(px))
            b, a = np.polyfit(xy[:, 1], xy[:, 0], 1)          # lateral = a + b forward
            fits[kind] = (a, b)
        at = lambda kind: fits[kind][0] + fits[kind][1] * WIDTH_AT_CM
        if LEFT in fits and RIGHT in fits:
            turn = abs(math.degrees(math.atan(fits[LEFT][1]) - math.atan(fits[RIGHT][1])))
            if turn > PARALLEL_DEG:
                return f"the edges come out {turn:.1f} deg apart, not parallel"
            width = at(RIGHT) - at(LEFT)
        else:
            edge = LEFT if LEFT in fits else RIGHT
            width = 2 * abs(at(edge) - at(DASH))
        if not WIDTH_CM[0] <= width <= WIDTH_CM[1]:
            return f"the road comes out {width:.1f} cm wide, not {WIDTH_CM[0]:.0f}-{WIDTH_CM[1]:.0f} cm"
        return None
