"""
The road's width, measured where a frame shows both edges, and kept between frames.

Stage 2 turns each edge point into a center estimate by moving it half the road width inward.
A fixed width is wrong on a road of another width: then the center from the left edge and the
one from the right edge disagree, and the path jumps whenever an edge comes into or out of
view. So the driver measures the width (the distance between the two edges, across the road)
and moves its kept value a part of the way toward each measurement.
"""

from __future__ import annotations

from typing import Optional

import numpy as np

from driver.simple.params import SimpleParams
from driver.simple.points import LEFT, RIGHT, Points

STEP_CM = 0.5
MIN_POINTS = 4


def _edge_fit(points: Points, kind: int, sp: SimpleParams):
    """(coeffs of lateral = f(forward), forward min, forward max), or None."""
    xy = points.xy[points.kind == kind]
    if len(xy) < MIN_POINTS:
        return None
    y = xy[:, 1]
    deg = 2 if y.max() - y.min() >= sp.curve_min_span_cm else 1
    return np.polyfit(y, xy[:, 0], deg), float(y.min()), float(y.max())


def measure_width(points: Points, sp: SimpleParams) -> Optional[float]:
    """The road width in cm from this frame's two edges, across the road; None without both
    edges over at least width_min_overlap_cm of forward distance."""
    left, right = _edge_fit(points, LEFT, sp), _edge_fit(points, RIGHT, sp)
    if left is None or right is None:
        return None
    y0, y1 = max(left[1], right[1]), min(left[2], right[2])
    if y1 - y0 < sp.width_min_overlap_cm:
        return None
    y = np.arange(y0, y1 + 1e-9, STEP_CM)
    slope = (np.polyval(np.polyder(left[0]), y) + np.polyval(np.polyder(right[0]), y)) / 2
    across = (np.polyval(right[0], y) - np.polyval(left[0], y)) / np.sqrt(1.0 + slope * slope)
    return float(np.clip(np.median(across), sp.width_min_cm, sp.width_max_cm))


class RoadWidth:
    def __init__(self, sp: SimpleParams):
        self.sp = sp
        self.reset()

    def reset(self) -> None:
        self.value = float(self.sp.road_width_cm)

    def update(self, measured: Optional[float]) -> None:
        """Move the kept width width_gain of the way toward a measurement (bounded)."""
        if measured is None:
            return
        m = float(np.clip(measured, self.sp.width_min_cm, self.sp.width_max_cm))
        self.value += self.sp.width_gain * (m - self.value)
