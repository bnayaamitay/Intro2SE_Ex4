"""
C: the camera's mount (horizon row and yaw) from a straight road, at the start of a run. How far the
camera leans sideways the road's lines do not say (Mount.roll_deg): that is given, and kept.

The car stands centred and straight on a straight section. For a second, each frame's line
points (driver/simple/points.py) are grouped into lines by where they lie across the road
(not by their labels, which on the real mat are not always right: the edges come out as
dashes at times), mapped back to undistorted frame pixels, where the road's lines are
straight and meet at one point, the vanishing point straight ahead. Its row is the horizon row; its column gives the yaw
(driver/camera.py: u = cx - f tan(yaw)). The result is refused, keeping the mount as it was,
when it cannot be trusted (see MountCalibration.result).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import numpy as np

from core.lens import Lens
from driver.birdseye import BirdsEye
from driver.camera import Mount, car_calibration, pinhole, pitch_deg, turned
from driver.params import Params
from driver.simple.path import bev_to_cm, cm_to_bev
import cv2

from core.controls import FRAME_HEIGHT, FRAME_WIDTH
from driver.simple.params import SimpleParams
from driver.simple.points import Points, find_points, place_groups

MIN_LINE_ROWS = 40.0        # a line counts when its points span this many rows
STILL_PX = 3.0              # the vanishing point stays this close to its median...
STILL_SHARE = 0.8           # ...in this share of the frames
MAX_PITCH_DEG = 3.0         # farther than this from the measured mount: refused
MAX_ROWS_OFF = 5.0          # farther than this from the car's usual horizon (usual_row): refused. Where the road narrows
                            # ahead its lines meet too low, as with a camera that points higher: C gave 197.5-201.2
                            # on the second white board (2026-12-24), and a line 15 cm ahead seemed 18 cm away
MAX_YAW_DEG = 6.0           # the real camera looks ~3.3 deg to the left on its magnet (2026-12-15)
WIDTH_CM = (9.0, 15.0)      # the road's width after calibration, at WIDTH_AT_CM ahead
WIDTH_AT_CM = 15.0
PARALLEL_DEG = 3.0          # the two edges after calibration
HALF_WIDTH_CM = (4.5, 7.5)  # two lines this far apart: an edge and the dashes (half a road)
ON_LINE_CM = 0.7            # a point this close to its line's fit is on it (the drawn lines are ~0.6 cm wide)


def line_core(g: np.ndarray, tol: float = ON_LINE_CM) -> np.ndarray:
    """The group's points (N, 2 cm) on its line: the straight line (lateral = a + b forward)
    through the most of them, from a point near the car to one far ahead, then fitted to
    those. Points off it are left out: on the track on 2026-12-16 a patch of carpet beside
    the mat joined the right edge's group near the car, and the road came out 19 cm wide and
    its lines 5 degrees apart (the tape says 11-13 cm). Fewer than 4 points: kept whole."""
    if len(g) < 4:
        return g
    order = g[np.argsort(g[:, 1])]
    k = max(2, len(order) // 3)
    step = max(1, k // 12)                              # at most ~12 x 12 pairs
    best = None
    for p in order[:k:step]:
        for q in order[-k::step]:
            if q[1] - p[1] < 1e-6:
                continue
            b = (q[0] - p[0]) / (q[1] - p[1])
            on = np.abs(g[:, 0] - (p[0] + b * (g[:, 1] - p[1]))) <= tol
            if best is None or on.sum() > best.sum():
                best = on
    if best is None:
        return g
    b, a = np.polyfit(g[best, 1], g[best, 0], 1)
    return g[np.abs(g[:, 0] - (a + b * g[:, 1])) <= tol]


def group_lines(xy: np.ndarray, slope: float = 0.0) -> List[np.ndarray]:
    """The points (N, 2 cm) split into lines, left to right. The lines run together with
    d lateral / d forward = slope (a turned camera slants them all); with that slant taken
    out, the points are grouped across the road as the driver groups them (place_groups),
    and each group keeps only the points on its line (line_core)."""
    if len(xy) == 0:
        return []
    return [line_core(xy[g]) for g in place_groups(xy[:, 0] - slope * xy[:, 1])]


def road_points(frame: np.ndarray, birdseye: BirdsEye, params: Params) -> Points:
    """A frame's line points (driver/simple/points.py; no guide: the car stands straight)."""
    small = cv2.resize(frame, (FRAME_WIDTH, FRAME_HEIGHT), interpolation=cv2.INTER_AREA)
    bev, valid = birdseye.warp(small)
    return find_points(bev, valid, params, SimpleParams(), birdseye, None)


def common_slope(points: Points) -> float:
    """The lines' shared slant, d lateral / d forward: the median of the points' directions."""
    tx, ty = points.tangent[:, 0], points.tangent[:, 1]
    along = ty > 0.5
    return float(np.median(tx[along] / ty[along])) if along.any() else 0.0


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
    birdseye: the view the points were found in (the current calibration). start: the first
    frame time to use (earlier frames are left out); None = the first frame added. Times are
    the frames' own (add and done take the same clock)."""

    def __init__(self, birdseye: BirdsEye, params: Params, lens: Optional[Lens] = None,
                 mount: Mount = Mount(), seconds: float = 1.0, start: Optional[float] = None,
                 usual_row: Optional[float] = None):
        self.birdseye, self.params, self.lens, self.mount = birdseye, params, lens, mount
        self.usual_row = usual_row
        self.seconds = seconds
        self._t0: Optional[float] = start
        self._frames = 0
        self._vps: List[Tuple[float, float]] = []
        self._last_lines: Optional[List[np.ndarray]] = None

    def add(self, points: Points, t: float) -> None:
        if self._t0 is None:
            self._t0 = t
        if t < self._t0:
            return
        self._frames += 1
        lines = []
        for xy in group_lines(points.xy, common_slope(points)):
            px = self.birdseye.bev_to_pinhole(cm_to_bev(self.birdseye, xy))
            if _fit(px) is not None:
                lines.append(px)
        vp = vanishing_point(lines)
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
        fx, fy, cx, cy = pinhole(self.lens)
        u, v = turned(med[0], med[1], -self.mount.roll_deg, cx, cy)        # in the level picture
        new = Mount(float(v), math.degrees(math.atan((cx - u) / fx)), self.mount.roll_deg)
        pitch = pitch_deg(new, self.lens) - pitch_deg(Mount(), self.lens)
        if abs(pitch) > MAX_PITCH_DEG:
            return self._refuse(f"pitch {pitch:+.1f} deg: more than {MAX_PITCH_DEG:.0f} degrees from the "
                                "measured mount")
        if self.usual_row is not None and abs(new.horizon_row - self.usual_row) > MAX_ROWS_OFF:
            return self._refuse(f"horizon {new.horizon_row - self.usual_row:+.0f} rows from its usual place: the road "
                                "narrows or bends here, use a long straight")
        if abs(new.yaw_deg) > MAX_YAW_DEG:
            return self._refuse(f"yaw {new.yaw_deg:+.1f} deg: more than {MAX_YAW_DEG:.0f} degrees to the side")
        check = self._check_road(new)
        if check:
            return self._refuse(check)
        return MountResult(True, new, f"Calibrated: pitch {pitch:+.1f}, yaw {new.yaw_deg:+.1f} deg")

    def _check_road(self, mount: Mount) -> Optional[str]:
        """Why the road seen through the new mount is not a straight road of the mat's width
        (None when it is). Its lines, left to right: the outer two are its edges when there
        are three or more; two lines are the edges, or an edge and the dashes (half a road)."""
        be = BirdsEye(self.params, car_calibration(mount, self.lens))
        fits = []
        for px in self._last_lines:
            xy = bev_to_cm(be, be.pinhole_to_bev(px))
            b, a = np.polyfit(xy[:, 1], xy[:, 0], 1)          # lateral = a + b forward
            fits.append((a, b))
        fits.sort(key=lambda f: f[0] + f[1] * WIDTH_AT_CM)
        (a0, b0), (a1, b1) = fits[0], fits[-1]
        turn = abs(math.degrees(math.atan(b0) - math.atan(b1)))
        if turn > PARALLEL_DEG:
            return f"the road's lines come out {turn:.1f} deg apart, not parallel"
        apart = (a1 + b1 * WIDTH_AT_CM) - (a0 + b0 * WIDTH_AT_CM)
        width = 2 * apart if len(fits) == 2 and HALF_WIDTH_CM[0] <= apart <= HALF_WIDTH_CM[1] else apart
        if not WIDTH_CM[0] <= width <= WIDTH_CM[1]:
            return f"the road comes out {width:.1f} cm wide, not {WIDTH_CM[0]:.0f}-{WIDTH_CM[1]:.0f} cm"
        return None
