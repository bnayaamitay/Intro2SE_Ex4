"""
Find "line" pixels without caring about their color.

We measure the road color right in front of the car, then call every pixel that
looks clearly different a line candidate. White lines on a dark mat and black
lines on a white board both work, and everything past the edge of the board
(the mat under it) also counts as "not road".
"""

from __future__ import annotations

from typing import Optional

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


def line_mask(bev: np.ndarray, valid: np.ndarray, params: Params,
              surface: Optional[np.ndarray] = None) -> np.ndarray:
    """True where a valid pixel differs strongly from the road color.

    The last pixels at the border of the camera's view are blended with the
    black outside it, so they are left out (they would look like lines). surface: the road
    color to compare with (default: surface_color of this view)."""
    if surface is None:
        surface = surface_color(bev, valid, params)
    # the sum over the channels of |pixel - surface| against 3 x the threshold (the mean's test),
    # in OpenCV: about 3x faster than numpy, and exact (2026-12-20)
    sfc = [float(v) for v in surface] + [0.0]
    total = cv2.transform(cv2.absdiff(bev.astype(np.float32), tuple(sfc)), np.ones((1, 3), np.float32))
    inner = cv2.erode(valid.astype(np.uint8), np.ones((3, 3), np.uint8), iterations=2).astype(bool)
    return inner & (total > 3.0 * brightness_scale(surface, params) * row_thresholds(valid.shape[0], params)[:, None])


def brightness_scale(surface: np.ndarray, params: Params) -> float:
    """The share of the line thresholds for a road this bright: with line_ref_brightness > 0, a
    road darker than that (sum of B, G, R) lowers them in step, down to MIN_BRIGHTNESS_SCALE;
    brighter keeps them. In the hallway (2026-12-22, run 190629) the ceiling lights in view
    darkened the whole frame: the pink road summed ~313 (the room before: ~474) and the black
    lines differed from it by ~165, under the 180 needed, so no line was found at all."""
    ref = params.line_ref_brightness
    if ref <= 0:
        return 1.0
    return float(min(1.0, max(MIN_BRIGHTNESS_SCALE, float(np.sum(surface)) / ref)))


MIN_BRIGHTNESS_SCALE = 0.4


def row_thresholds(h: int, params: Params) -> np.ndarray:
    """The line threshold of each BEV row (top = far). Far lines are thin and faint, so
    with line_far_threshold > 0 it falls from line_diff_threshold at line_far_from_cm
    (from the lens) to line_far_threshold at line_far_cm, and stays there beyond."""
    base = float(params.line_diff_threshold)
    thr = np.full(h, base)
    if params.line_far_threshold <= 0:
        return thr
    fwd = params.bev_near_cm + (h - 1 - np.arange(h)) / params.bev_px_per_cm   # cm from the lens
    a, b = params.line_far_from_cm, max(params.line_far_cm, params.line_far_from_cm + 1e-6)
    k = np.clip((fwd - a) / (b - a), 0.0, 1.0)
    return base + k * (params.line_far_threshold - base)
