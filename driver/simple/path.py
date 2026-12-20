"""
Stage 2: one path along the road.

Coordinates: (lateral cm, + right; forward cm from the camera's ground point), the car's
frame. The path is a chain of center points from the car outward, 0.5 cm apart along the
road. It may bend 90 degrees or more and even come back (a U-turn), which a curve
lateral = f(forward) cannot (2026-12-20: in the sim that form ran straight off the mat at
the U-turn, and lost sideways edges past a 90-degree corner).

The chain is built by walking along the road from the car (walk_path): each step looks only
near where it is going, so the other leg of a U-turn is never mixed in, and each line's inner
side follows from the walk's heading, also for a line across the view.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from driver.simple.params import SimpleParams

SAMPLE_CM = 0.5         # the chain's spacing
MIN_LENGTH_CM = 1.0     # a shorter chain is no path
CURVE_WINDOW_CM = 4.0   # the curvature is the heading change over this much road (2 cm let the walk's
                        # small wiggles read as corners: board:2001 best lap 24 s -> 21 s, board:2000 first
                        # exit 12.6 s -> 27 s, 2026-12-20)
START_BAND_CM = 3.0     # the walk starts at the estimates within this much of the nearest one
                        # (about one reach: one step's worth of points, not the road's next bend)
START_AXIS_CM = 4.0     # carried points this near the start give the walk's first heading (a
                        # gap's length: enough points for a direction, still the near part)


@dataclass
class Path:
    xy: np.ndarray                  # (N, 2) center points near to far, SAMPLE_CM apart
    seen: np.ndarray                # (N,) the points this frame's lines support
    s: np.ndarray = field(init=False, repr=False)
    _heading: np.ndarray = field(init=False, repr=False)

    def __post_init__(self):
        self.xy = np.asarray(self.xy, float).reshape(-1, 2)
        self.seen = np.asarray(self.seen, bool)
        seg = np.hypot(*np.diff(self.xy, axis=0).T) if len(self.xy) > 1 else np.zeros(0)
        self.s = np.concatenate([[0.0], np.cumsum(seg)])
        d = np.gradient(self.xy, axis=0) if len(self.xy) > 1 else np.array([[0.0, 1.0]])
        self._heading = np.unwrap(np.arctan2(d[:, 0], d[:, 1]))

    @classmethod
    def from_points(cls, xy: np.ndarray, seen: np.ndarray) -> "Path":
        """The chain through xy (near to far), resampled evenly about SAMPLE_CM apart."""
        xy, seen = np.asarray(xy, float).reshape(-1, 2), np.asarray(seen, bool)
        s = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(xy, axis=0).T))])
        n = max(2, int(round(s[-1] / SAMPLE_CM)) + 1)
        si = np.linspace(0.0, s[-1], n)
        out = np.stack([np.interp(si, s, xy[:, 0]), np.interp(si, s, xy[:, 1])], axis=1)
        near = np.clip(np.searchsorted(s, si), 0, len(s) - 1)
        return cls(out, seen[near])

    @property
    def length(self) -> float:
        return float(self.s[-1])

    @property
    def seen_any(self) -> bool:
        return bool(self.seen.any())

    @property
    def reach_cm(self) -> float:
        """How far the path's end is from the camera, along the road."""
        return float(np.hypot(*self.xy[0]) + self.length)

    def samples(self) -> np.ndarray:
        return self.xy

    def point_at(self, s: float) -> np.ndarray:
        s = min(max(s, 0.0), self.length)
        return np.array([np.interp(s, self.s, self.xy[:, 0]), np.interp(s, self.s, self.xy[:, 1])])

    def heading_at(self, s) -> np.ndarray:
        """The road's direction (radians: 0 = forward, + = to the right) at s along it."""
        return np.interp(s, self.s, self._heading)

    def curvature_at(self, s) -> np.ndarray:
        """Signed curvature (1/cm), + = bends right: the heading change over CURVE_WINDOW_CM."""
        s = np.asarray(s, float)
        half = min(CURVE_WINDOW_CM, self.length) / 2
        if half <= 0:
            return np.zeros_like(s)
        a = np.clip(s - half, 0.0, self.length - 2 * half)
        return (self.heading_at(a + 2 * half) - self.heading_at(a)) / (2 * half)

    def max_abs_curvature(self, s0: float, s1: float) -> float:
        a, b = max(s0, 0.0), min(s1, self.length)
        if b < a:
            return 0.0
        return float(np.max(np.abs(self.curvature_at(np.arange(a, b + 1e-9, SAMPLE_CM)))))

    def nearest_s(self, xy: np.ndarray) -> np.ndarray:
        """Each point's distance along the path to the path point nearest it."""
        xy = np.asarray(xy, float).reshape(-1, 2)
        d = (xy[:, None, 0] - self.xy[None, :, 0]) ** 2 + (xy[:, None, 1] - self.xy[None, :, 1]) ** 2
        return self.s[np.argmin(d, axis=1)]

    def offset(self, xy: np.ndarray) -> np.ndarray:
        """Each point's signed distance from the path (cm, + = right of the road's direction),
        to the nearest segment; beyond the path's ends its first and last segments go on
        straight (a line seen past the end of the carried path is still beside it)."""
        xy = np.asarray(xy, float).reshape(-1, 2)
        if len(self.xy) < 2:
            return xy[:, 0] - self.xy[0, 0]
        a, b = self.xy[:-1], self.xy[1:]
        ab = b - a
        l2 = np.maximum(np.sum(ab * ab, axis=1), 1e-12)
        ap = xy[:, None, :] - a[None]
        lo = np.zeros(len(ab)); lo[0] = -np.inf
        hi = np.ones(len(ab)); hi[-1] = np.inf
        t = np.clip(np.sum(ap * ab[None], axis=2) / l2[None], lo[None], hi[None])
        d = ap - t[..., None] * ab[None]
        k = np.argmin(np.sum(d * d, axis=2), axis=1)
        i = np.arange(len(xy))
        cross = ab[k, 1] * ap[i, k, 0] - ab[k, 0] * ap[i, k, 1]     # + = right of a -> b
        return np.sign(cross) * np.hypot(d[i, k, 0], d[i, k, 1])


def _unit(v: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(v)
    return v / n if n > 1e-9 else np.array([0.0, 1.0])


def walk_path(points, carried_xy: np.ndarray, carried_w: np.ndarray, sp: SimpleParams) -> Optional[Path]:
    """The path along the road, walked from the car through this frame's lines (points, typed
    and with tangents) and the carried points (with their weights). None when there is too
    little to walk on."""
    from driver.simple.points import oriented_estimates      # points.py imports this module

    est_f, est_b, line_w = oriented_estimates(points, sp)
    tangent = points.tangent
    carried_xy = np.asarray(carried_xy, float).reshape(-1, 2)
    carried_w = np.asarray(carried_w, float)
    ok = carried_w > 0
    carried_xy, carried_w = carried_xy[ok], carried_w[ok]
    if len(est_f) == 0 and len(carried_xy) == 0:
        return None

    # the start: the estimates (as seen from the car: tangents forward) and carried points
    # nearest the car
    first = np.vstack([est_f, carried_xy])
    first_w = np.concatenate([line_w, carried_w])
    dist = np.hypot(first[:, 0], first[:, 1])
    band = dist <= dist.min() + START_BAND_CM
    pos = np.average(first[band], axis=0, weights=first_w[band] + 1e-9)
    heading = np.array([0.0, 1.0])
    if len(carried_xy):
        idx = np.flatnonzero(np.hypot(*(carried_xy - pos).T) <= START_AXIS_CM)
        if len(idx) >= 3:
            near = carried_xy[idx]
            evals, evecs = np.linalg.eigh(np.cov(near.T))
            axis = evecs[:, np.argmax(evals)]
            # the memory keeps each path near to far: the way its points run is the road's way
            # (a sideways road gives no "forward" to go by)
            way = float(axis @ np.sum((near - near.mean(axis=0)) * (idx - idx.mean())[:, None], axis=0))
            if abs(way) < 1e-6:
                way = axis[1]                                  # else away from the car
            heading = _unit(axis if way >= 0 else -axis)

    max_turn = sp.step_cm / sp.min_radius_cm
    chain, seen = [pos.copy()], [False]
    gap = 0.0
    for _ in range(int(sp.max_length_cm / sp.step_cm)):
        ahead = pos + heading * sp.step_cm
        est = np.where(((tangent @ heading) >= 0)[:, None], est_f, est_b) if len(est_f) else est_f
        # only what lies ahead of the walk: past the last estimates their mean falls behind
        # it, and turning toward that curled the end of every stretch (review, 2026-12-20)
        near_l = ((np.hypot(*(est - ahead).T) <= sp.reach_cm) & ((est - pos) @ heading > 0)
                  if len(est) else np.zeros(0, bool))
        near_c = ((np.hypot(*(carried_xy - ahead).T) <= sp.reach_cm) & ((carried_xy - pos) @ heading > 0)
                  if len(carried_xy) else np.zeros(0, bool))
        if near_l.any() or near_c.any():
            target = np.average(np.vstack([est[near_l], carried_xy[near_c]]), axis=0,
                                weights=np.concatenate([line_w[near_l], carried_w[near_c]]) + 1e-9)
            want = _unit(target - pos)
            turn = math.atan2(heading[0] * want[1] - heading[1] * want[0], heading @ want)
            turn = max(-max_turn, min(max_turn, turn))
            c, s_ = math.cos(turn), math.sin(turn)
            heading = _unit(np.array([c * heading[0] - s_ * heading[1], s_ * heading[0] + c * heading[1]]))
            gap = 0.0
        else:
            gap += sp.step_cm
            if gap >= sp.gap_cm:
                gap -= sp.step_cm                              # this step was not taken
                break
        pos = pos + heading * sp.step_cm
        chain.append(pos.copy())
        seen.append(bool(near_l.any()))
    keep = len(chain) - int(round(gap / sp.step_cm))          # the unsupported tail goes
    chain, seen = np.array(chain[:max(keep, 1)]), np.array(seen[:max(keep, 1)])
    if len(chain) >= 3:                                        # 3-point moving average
        chain[1:-1] = (chain[:-2] + chain[1:-1] + chain[2:]) / 3
    if len(chain) < 2 or np.sum(np.hypot(*np.diff(chain, axis=0).T)) < MIN_LENGTH_CM:
        return None
    return Path.from_points(chain, seen)


def cm_to_bev(birdseye, xy: np.ndarray) -> np.ndarray:
    """(N, 2) car-frame cm -> (N, 2) bird's-eye pixels (x, row)."""
    xy = np.asarray(xy, float).reshape(-1, 2)
    return np.stack([birdseye.width_px / 2 + xy[:, 0] * birdseye.px_per_cm,
                     birdseye.forward_cm_to_row(xy[:, 1])], axis=1)


def bev_to_cm(birdseye, px: np.ndarray) -> np.ndarray:
    """(N, 2) bird's-eye pixels (x, row) -> (N, 2) car-frame cm."""
    px = np.asarray(px, float).reshape(-1, 2)
    return np.stack([(px[:, 0] - birdseye.width_px / 2) / birdseye.px_per_cm,
                     birdseye.row_to_forward_cm(px[:, 1])], axis=1)
