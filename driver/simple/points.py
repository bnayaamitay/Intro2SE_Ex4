"""
Stage 1: points on the lines, each with a type, and the center estimate of each.

In the bird's-eye view, line pixels (driver/lines.py) split into dashes (short blobs along
the road: the old shape test) and edges (long lines). Each type is cut into cells of
CELL_CM; a cell with pixels gives one point (their mean) and the line's direction there
(the main axis of the same type's pixels in the cells around it). An edge line is left or
right of the guide (the path carried from earlier frames; straight ahead without one) by
its end nearest the car: one line is one edge, even where a turn carries it across the
guide farther ahead. There are no other decisions here.

Coordinates: (lateral cm, + right; forward cm from the camera's ground point).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Tuple

import cv2
import numpy as np

from driver.lines import line_mask
from driver.params import Params
from driver.simple.params import SimpleParams
from driver.simple.path import Path, bev_to_cm

LEFT, RIGHT, DASH = 0, 1, 2
CELL_CM = 0.5
MIN_SIDE_FRAC = 0.1      # an edge line's near end is at least this part of the road width from the guide
                         # (a line right under the car has no side; in a turn as tight as the car's lock
                         # the outer edge passes ~2.5 cm from its axis at the bottom of the view)...
MAX_SIDE_FRAC = 1.0      # ...and at most this part
NEAR_END_CM = 1.0        # an edge line's near end: its pixels within this distance of its nearest one
LINE_LIKE = 2.0          # a point's neighborhood spreads at least this much more along the line than across


@dataclass
class Points:
    xy: np.ndarray          # (N, 2) cm
    kind: np.ndarray        # (N,) LEFT, RIGHT or DASH
    tangent: np.ndarray     # (N, 2) unit vectors along the line, forward part >= 0

    @staticmethod
    def empty() -> "Points":
        return Points(np.zeros((0, 2)), np.zeros(0, np.int8), np.zeros((0, 2)))


def _guide_slope(guide: Optional[Path], forward_cm: float) -> float:
    """d lateral / d forward of the guide (0 without one)."""
    if guide is None or len(guide.coeffs) < 2:
        return 0.0
    return float(np.polyval(np.polyder(guide.coeffs), forward_cm))


def _dash_mask(mask: np.ndarray, valid: np.ndarray, width_px: float, params: Params, birdseye,
               guide: Optional[Path]) -> np.ndarray:
    """Pixels of blobs shaped like a dash: short, thin, along the road (the guide's direction),
    not cut by the side of the camera's view (the old shape test, without the chain and the
    gap check)."""
    p = params
    out = np.zeros_like(mask)
    side = valid & ~cv2.erode(valid.astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool)
    side[-3:] = False                                    # the bottom row of the view is not a side
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    long_max = p.dash_max_len_frac * width_px
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        if area < 4 or max(w, h) > 2 * long_max:
            continue
        blob = labels[y:y + h, x:x + w] == i
        ys, xs = np.nonzero(blob)
        pts = np.stack([xs + x, ys + y], axis=1).astype(np.float32)
        (_, _), (rw, rh), _ = cv2.minAreaRect(pts)
        long_side, short_side = max(rw, rh) + 1, min(rw, rh) + 1
        if not (p.dash_min_len_frac * width_px <= long_side <= long_max):
            continue
        if short_side > p.dash_max_thick_frac * width_px or long_side / short_side < p.dash_min_aspect:
            continue
        evals, evecs = np.linalg.eigh(np.cov(pts.T))
        axis = evecs[:, np.argmax(evals)]                # (dx, drow)
        road = np.array([-_guide_slope(guide, birdseye.row_to_forward_cm(y + h / 2)), 1.0])
        cos = abs(axis @ road) / np.linalg.norm(road)
        if math.degrees(math.acos(min(1.0, cos))) > p.dash_max_angle_deg:
            continue
        if (blob & side[y:y + h, x:x + w]).any():
            continue
        out[y:y + h, x:x + w] |= blob
    return out


def _long_lines(mask: np.ndarray, min_len_px: float, min_span_px: float) -> np.ndarray:
    """Blobs that reach far enough forward to be an edge line, or that are longer than the
    road is wide (the outer edge of a hairpin runs sideways): a label image, 0 elsewhere."""
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    keep = np.zeros(n, bool)
    h, w = stats[1:, cv2.CC_STAT_HEIGHT], stats[1:, cv2.CC_STAT_WIDTH]
    keep[1:] = (h >= min_len_px) | (np.hypot(h, w) >= min_span_px)
    return np.where(keep[labels], labels, 0)


def _near_end_offset(line: np.ndarray, birdseye, guide: Optional[Path]) -> float:
    """Lateral cm of an edge line's end nearest the car, from the guide there."""
    ys, xs = np.nonzero(line)
    near = ys >= ys.max() - NEAR_END_CM * birdseye.px_per_cm
    x, forward = bev_to_cm(birdseye, np.array([[xs[near].mean(), ys[near].mean()]]))[0]
    return float(x - (guide.lateral(forward) if guide is not None else 0.0))


def _cells(mask: np.ndarray, cell_px: float) -> Tuple[np.ndarray, np.ndarray]:
    """One point per cell with pixels (on the line's middle, BEV px) and the line's direction
    there (the main axis of the pixels in the 3 x 3 cells around it, (dx, drow), unit). Cells
    whose neighborhood is not line-like (a line's end) give no point."""
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return np.zeros((0, 2)), np.zeros((0, 2))
    gh, gw = int(mask.shape[0] // cell_px) + 1, int(mask.shape[1] // cell_px) + 1
    cy, cx = (ys // cell_px).astype(int), (xs // cell_px).astype(int)
    xs, ys = xs.astype(np.float64), ys.astype(np.float64)
    grids = []
    for values in (np.ones_like(xs), xs, ys, xs * xs, xs * ys, ys * ys):
        g = np.zeros((gh, gw))
        np.add.at(g, (cy, cx), values)
        grids.append(g)
    count = grids[0]
    box = [cv2.filter2D(g, -1, np.ones((3, 3)), borderType=cv2.BORDER_CONSTANT) for g in grids]
    rows, cols = np.nonzero(count)
    n = count[rows, cols]
    centers = np.stack([grids[1][rows, cols] / n, grids[2][rows, cols] / n], axis=1)
    bn = box[0][rows, cols]
    mx, my = box[1][rows, cols] / bn, box[2][rows, cols] / bn
    sxx = box[3][rows, cols] / bn - mx * mx
    sxy = box[4][rows, cols] / bn - mx * my
    syy = box[5][rows, cols] / bn - my * my
    angle = 0.5 * np.arctan2(2 * sxy, sxx - syy)          # main axis of the 2 x 2 covariance
    axis = np.stack([np.cos(angle), np.sin(angle)], axis=1)
    # the end of a line is not longer than it is thick: no direction there
    half_sum, half_diff = (sxx + syy) / 2, np.hypot((sxx - syy) / 2, sxy)
    line_like = half_sum + half_diff >= LINE_LIKE * (half_sum - half_diff)
    # a cell may hold only one side of a thick line: put its point on the line's middle (the
    # main axis through the mean of the cells around it)
    mean = np.stack([mx, my], axis=1)
    along = np.sum((centers - mean) * axis, axis=1)
    points = mean + along[:, None] * axis
    return points[line_like], axis[line_like]


def _to_car(birdseye, centers_px: np.ndarray, axis_px: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    xy = bev_to_cm(birdseye, centers_px)
    t = np.stack([axis_px[:, 0], -axis_px[:, 1]], axis=1)  # rows grow backward
    t[t[:, 1] < 0] *= -1                                   # forward part >= 0
    return xy, t / np.linalg.norm(t, axis=1, keepdims=True)


def find_points(bev: np.ndarray, valid: np.ndarray, params: Params, sp: SimpleParams, birdseye,
                guide: Optional[Path]) -> Points:
    mask = line_mask(bev, valid, params)
    width_px = sp.road_width_cm * birdseye.px_per_cm
    dashes = _dash_mask(mask, valid, width_px, params, birdseye, guide)
    edges = _long_lines(mask & ~dashes, params.edge_min_len_frac * width_px,
                        params.edge_min_span_frac * width_px)
    cell_px = CELL_CM * birdseye.px_per_cm
    parts = []
    for label in np.unique(edges[edges > 0]):          # one edge line at a time
        line = edges == label
        offset = _near_end_offset(line, birdseye, guide)
        if not MIN_SIDE_FRAC * sp.road_width_cm <= abs(offset) <= MAX_SIDE_FRAC * sp.road_width_cm:
            continue
        centers, axis = _cells(line, cell_px)
        if len(centers):
            xy, t = _to_car(birdseye, centers, axis)
            parts.append((xy, np.full(len(xy), LEFT if offset < 0 else RIGHT, np.int8), t))
    centers, axis = _cells(dashes, cell_px)
    if len(centers):
        xy, t = _to_car(birdseye, centers, axis)
        offset = xy[:, 0] - (guide.lateral(xy[:, 1]) if guide is not None else 0.0)
        keep = np.abs(offset) <= sp.road_width_cm / 2
        parts.append((xy[keep], np.full(int(keep.sum()), DASH, np.int8), t[keep]))
    if not parts:
        return Points.empty()
    return Points(np.vstack([q[0] for q in parts]), np.concatenate([q[1] for q in parts]),
                  np.vstack([q[2] for q in parts]))


def center_estimates(points: Points, sp: SimpleParams) -> Tuple[np.ndarray, np.ndarray]:
    """Each point's estimate of the road's center, and its fit weight. An edge point moves
    half the road width inward along the line's normal; a dash point moves by the dashes'
    offset from the center."""
    t = points.tangent
    right = np.stack([t[:, 1], -t[:, 0]], axis=1)          # the normal on the line's right side
    shift = np.where(points.kind == LEFT, sp.road_width_cm / 2,
                     np.where(points.kind == RIGHT, -sp.road_width_cm / 2, -sp.dash_offset_cm))
    weight = np.where(points.kind == DASH, sp.dash_weight, sp.edge_weight).astype(float)
    return points.xy + right * shift[:, None], weight
