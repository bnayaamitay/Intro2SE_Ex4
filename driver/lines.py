"""
Find "line" pixels without caring about their color.

We measure the road color right in front of the car, then call every pixel that
looks clearly different a line candidate. White lines on a dark mat and black
lines on a white board both work, and everything past the edge of the board
(the mat under it) also counts as "not road".
"""

from __future__ import annotations

import cv2
import numpy as np

from driver.params import Params


def surface_color(bev: np.ndarray, valid: np.ndarray, params: Params) -> np.ndarray:
    """Road color (B, G, R) from the bottom rows, central quarter of the columns
    (narrow, so even a narrow road fills most of it). The median ignores the
    dashed line that usually runs through this patch."""
    h, w = valid.shape
    rows = max(1, int(round(h * params.surface_patch_frac)))
    c0, c1 = w * 3 // 8, w - w * 3 // 8
    patch = bev[h - rows:, c0:c1]
    ok = valid[h - rows:, c0:c1]
    if not ok.any():
        return np.zeros(3)
    return np.median(patch[ok].reshape(-1, 3), axis=0).astype(np.float64)


def line_mask(bev: np.ndarray, valid: np.ndarray, params: Params) -> np.ndarray:
    """True where a valid pixel differs strongly from the road color.

    The last pixels at the border of the camera's view are blended with the
    black outside it, so they are left out (they would look like lines)."""
    surface = surface_color(bev, valid, params)
    diff = np.abs(bev.astype(np.float32) - surface.astype(np.float32)).mean(axis=2)
    inner = cv2.erode(valid.astype(np.uint8), np.ones((3, 3), np.uint8), iterations=2).astype(bool)
    return inner & (diff > params.line_diff_threshold)
