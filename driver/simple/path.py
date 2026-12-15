"""
Stage 2: one path through the center estimates.

Coordinates: (lateral cm, + right; forward cm from the camera's ground point), the car's
frame. The path is a curve lateral = f(forward), fitted to every estimate at once with one
weight per estimate; estimates farther than outlier_cm from the first fit are dropped and
the fit is made once more.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from driver.simple.params import SimpleParams

MIN_SPAN_CM = 1.0       # points closer together than this (forward) do not make a path


@dataclass
class Path:
    coeffs: np.ndarray              # lateral = np.polyval(coeffs, forward)
    y0: float                       # forward range of the points it was fitted to
    y1: float
    seen0: Optional[float] = None   # forward range of this frame's points among them
    seen1: Optional[float] = None   # (None: only carried points)

    def lateral(self, y):
        return np.polyval(self.coeffs, y)

    def curvature(self, y):
        """Signed curvature (1/cm), + = bends right."""
        d1 = np.polyval(np.polyder(self.coeffs), y) if len(self.coeffs) > 1 else 0.0
        d2 = np.polyval(np.polyder(self.coeffs, 2), y) if len(self.coeffs) > 2 else 0.0
        return d2 / (1.0 + d1 * d1) ** 1.5

    def max_abs_curvature(self, lo: float, hi: float) -> float:
        a, b = max(lo, self.y0), min(hi, self.y1)
        if b < a:
            return 0.0
        ys = np.arange(a, b + 1e-9, 0.5)
        return float(np.max(np.abs(self.curvature(ys))))

    def samples(self, step_cm: float = 0.5) -> np.ndarray:
        """(N, 2) points along the path from y0 to y1, near first."""
        ys = np.arange(self.y0, self.y1 + 1e-9, step_cm)
        if len(ys) == 0 or ys[-1] < self.y1 - 1e-9:
            ys = np.append(ys, self.y1)
        return np.stack([self.lateral(ys), ys], axis=1)


def _poly(xy: np.ndarray, weight: np.ndarray, sp: SimpleParams) -> Optional[np.ndarray]:
    y = xy[:, 1]
    if len(xy) < 3 or y.max() - y.min() < MIN_SPAN_CM:
        return None
    deg = 2 if y.max() - y.min() >= sp.curve_min_span_cm else 1
    return np.polyfit(y, xy[:, 0], deg, w=np.sqrt(weight))


def fit_path(xy: np.ndarray, weight: np.ndarray, seen: np.ndarray, sp: SimpleParams) -> Optional[Path]:
    """The path through the estimates xy (N, 2) with their weights; seen marks this
    frame's estimates (the others are carried). None when there are too few."""
    xy, weight, seen = np.asarray(xy, float).reshape(-1, 2), np.asarray(weight, float), np.asarray(seen, bool)
    ok = weight > 0
    xy, weight, seen = xy[ok], weight[ok], seen[ok]
    coeffs = _poly(xy, weight, sp)
    if coeffs is None:
        return None
    keep = np.abs(np.polyval(coeffs, xy[:, 1]) - xy[:, 0]) <= sp.outlier_cm
    xy, weight, seen = xy[keep], weight[keep], seen[keep]
    coeffs = _poly(xy, weight, sp)
    if coeffs is None:
        return None
    ys = xy[:, 1]
    seen_ys = ys[seen]
    return Path(coeffs, float(ys.min()), float(ys.max()),
                float(seen_ys.min()) if len(seen_ys) else None,
                float(seen_ys.max()) if len(seen_ys) else None)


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
