"""
Is an edge point the lane finder picked really a line painted on the sheet?

A road edge is a thin line drawn on the sheet, so the sheet goes on beyond it. The
border of the sheet (the floor beyond it), or a big blob of floor, is not a road edge.
Two measurements, each on one row of the bird's-eye view:

- thickness: how wide the line under the point is, measured across the line;
- far side: how much of a short strip just beyond the line looks like the sheet.

`pos` is the picked position, the line's inner side (toward the road); `side` is
"left" or "right"; `slope` is the edge's dx/drow near that row.
"""

from __future__ import annotations

import math
from typing import Optional

import numpy as np

_FAR_GAP_CM = 1.0     # the far-side strip starts this far beyond the line


def _outer_end(mask_row: np.ndarray, pos: float, side: str) -> int:
    """Last pixel of the line under pos, walking away from the road."""
    step = -1 if side == "left" else 1
    x = int(round(pos))
    x = min(max(x, 0), mask_row.size - 1)
    if not mask_row[x]:
        return x - step                 # not on a line (a carried point): no width
    while 0 <= x + step < mask_row.size and mask_row[x + step]:
        x += step
    return x


def line_thickness_cm(mask: np.ndarray, y: int, pos: float, side: str, slope: float,
                      px_per_cm: float) -> float:
    """Width (cm) of the line under the point, across the line (not across the row)."""
    outer = _outer_end(mask[y], pos, side)
    width_px = abs(outer - int(round(pos))) + 1
    return width_px * math.cos(math.atan(abs(slope))) / px_per_cm


def thickness_ok(mask: np.ndarray, y: int, pos: float, side: str, slope: float, px_per_cm: float,
                 max_line_cm: float) -> bool:
    return line_thickness_cm(mask, y, pos, side, slope, px_per_cm) <= max_line_cm


def far_side_fraction(bev: np.ndarray, valid: np.ndarray, mask: np.ndarray, surface: np.ndarray,
                      y: int, pos: float, side: str, px_per_cm: float, far_cm: float,
                      diff: float) -> Optional[float]:
    """Share of the strip from 1 cm to far_cm beyond the line that looks like the sheet
    (not a line pixel, and within `diff` of the road's surface colour). None when less
    than half of the strip is in view."""
    step = -1 if side == "left" else 1
    outer = _outer_end(mask[y], pos, side)
    a = outer + step * _FAR_GAP_CM * px_per_cm
    b = outer + step * far_cm * px_per_cm
    lo, hi = int(round(min(a, b))), int(round(max(a, b)))
    n = hi - lo + 1
    if n <= 0:
        return None
    lo_c, hi_c = max(lo, 0), min(hi, valid.shape[1] - 1)
    if hi_c < lo_c:
        return None
    seen = valid[y, lo_c:hi_c + 1]
    if seen.sum() < 0.5 * n:
        return None
    px = bev[y, lo_c:hi_c + 1][seen].astype(np.float32)
    close = np.abs(px - surface.astype(np.float32)).mean(axis=1) <= diff
    sheet = close & ~mask[y, lo_c:hi_c + 1][seen]
    return float(sheet.mean())


def far_side_ok(bev: np.ndarray, valid: np.ndarray, mask: np.ndarray, surface: np.ndarray,
                y: int, pos: float, side: str, px_per_cm: float, far_cm: float, diff: float,
                min_frac: float = 0.5) -> bool:
    frac = far_side_fraction(bev, valid, mask, surface, y, pos, side, px_per_cm, far_cm, diff)
    return frac is None or frac >= min_frac
