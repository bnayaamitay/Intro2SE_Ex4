"""
Find "line" pixels without caring about their color.

We measure the road color right in front of the car, then call every pixel that
looks clearly different a line candidate. White lines on a dark mat and black
lines on a white board both work, and everything past the edge of the board
(the mat under it) also counts as "not road".
"""

from __future__ import annotations

import math
from typing import List, Optional, Tuple

import cv2
import numpy as np

from driver.params import Params


def surface_color(bev: np.ndarray, valid: np.ndarray, params: Params, near_cm: Optional[float] = None) -> np.ndarray:
    """Road color (B, G, R) from the bottom rows, central quarter of the columns
    (narrow, so even a narrow road fills most of it). The median ignores the
    dashed line that usually runs through this patch. near_cm: from its nearest so many cm only."""
    h, w = valid.shape
    rows = max(1, int(round(h * params.surface_patch_frac if near_cm is None else near_cm * params.bev_px_per_cm)))
    c0, c1 = w * 3 // 8, w - w * 3 // 8
    patch = bev[h - rows:, c0:c1]
    ok = valid[h - rows:, c0:c1]
    if not ok.any():
        return np.zeros(3)
    return np.median(patch[ok].reshape(-1, 3), axis=0).astype(np.float64)


def line_mask(bev: np.ndarray, valid: np.ndarray, params: Params,
              surface: Optional[np.ndarray] = None) -> np.ndarray:
    """True where a valid pixel differs strongly from the road color, or mends a broken line."""
    return find_lines(bev, valid, params, surface)[0]


def color_of(bgr: np.ndarray) -> np.ndarray:
    """A color without its brightness: the red and green shares of B + G + R, from grey's (a third each)."""
    b, g, r = (float(v) for v in bgr)
    total = max(b + g + r, 1.0)
    return np.array([r / total - 1 / 3, g / total - 1 / 3])


def colors_of(bgr: np.ndarray) -> np.ndarray:
    """color_of each of (N, 3) pixels, or sums of pixels: (N, 2)."""
    total = np.maximum(bgr.sum(axis=1), 1.0)
    return np.stack([bgr[:, 2] / total - 1 / 3, bgr[:, 1] / total - 1 / 3], axis=1)


def color_share(bgr: np.ndarray, color: np.ndarray) -> np.ndarray:
    """How much of that color (color_of) each of (N, 3) pixels, or sums of pixels, has: 1 = the same, 0 = grey."""
    return colors_of(bgr) @ color / float(color @ color)


def find_lines(bev: np.ndarray, valid: np.ndarray, params: Params, surface: Optional[np.ndarray] = None,
               color: Optional[np.ndarray] = None) -> Tuple[np.ndarray, np.ndarray]:
    """(the line pixels, those of them that only the mending drew: a line they are part of is no dash).

    A line pixel differs strongly from the road color. The last pixels at the border of the camera's
    view are blended with the black outside it, so they are left out (they would look like lines).
    surface: the road color to compare with (default: surface_color of this view).
    color: the road's own color (driver/mat.py): only the lines on it are left (on_mat)."""
    if surface is None:
        surface = surface_color(bev, valid, params)
    # the sum over the channels of |pixel - surface| against 3 x the threshold (the mean's test),
    # in OpenCV: about 3x faster than numpy, and exact (2026-12-20). |pixel - surface| comes from
    # a table of the 256 levels: the same numbers, ~0.5 ms a call less than converting the picture
    table = np.abs(_LEVELS - np.asarray(surface, np.float32).reshape(1, 1, 3))
    total = cv2.transform(cv2.LUT(bev, table), np.ones((1, 3), np.float32))
    inner = cv2.erode(valid.astype(np.uint8), np.ones((3, 3), np.uint8), iterations=2).astype(bool)
    limits = 3.0 * brightness_scale(surface, params) * row_thresholds(valid.shape[0], params)[:, None]
    mask = inner & (total > limits)
    if color is not None:
        mask = on_mat(mask, bev, valid, color, limits, params.bev_px_per_cm)
    if params.mend_gap_cm <= 0:
        return mask, np.zeros_like(mask)
    whole = mend_lines(mask, bev, params, float(np.sum(surface)))
    return whole, whole & ~mask


_LEVELS = np.repeat(np.arange(256, dtype=np.float32), 3).reshape(256, 1, 3)


def nonzero(mask: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """np.nonzero of a 2-D bool picture (rows, columns, row by row), about twice as fast."""
    found = cv2.findNonZero(mask.view(np.uint8))
    if found is None:
        return np.zeros(0, np.intp), np.zeros(0, np.intp)
    found = found.reshape(-1, 2)                      # (N, 1, 2) or (N, 2), by OpenCV's version
    return found[:, 1].astype(np.intp), found[:, 0].astype(np.intp)


def view_side(valid: np.ndarray) -> np.ndarray:
    """The pixels of the view within 4 of its sides."""
    side = valid & ~cv2.erode(valid.astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool)
    side[-3:] = False                                    # the bottom row of the view is not a side
    return side


def blob_points(blob: np.ndarray, x: int, y: int) -> np.ndarray:
    """(N, 2) float32 (x, row) of the pixels of a blob cut from the picture at (x, row)."""
    ys, xs = nonzero(blob)
    pts = np.empty((len(xs), 2), np.float32)
    pts[:, 0], pts[:, 1] = xs + x, ys + y
    return pts


def covariance(pts: np.ndarray) -> np.ndarray:
    """np.cov(pts.T) for (N, 2) points: the same arithmetic without its checks, ~5x faster."""
    d = np.array(pts.T, np.float64)
    d -= d.mean(axis=1)[:, None]
    c = np.dot(d, d.T)
    c *= np.true_divide(1, d.shape[1] - 1)
    return c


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


# A line on the mat has the mat's color around it, on the floor the floor's (driver/mat.py). The share of
# the mat's color around 17,000 thin lines of 16 real drives: on the floor -0.5 to 0.3, on the mat 0.5 to
# 1.4, few between
ON_MAT_SHARE = 0.4
AROUND_CM = 0.5             # around a line: this far from it
FLOOR_CM2 = 4.0             # a piece this large, with less than SOLID of its own area around it, is no line (a line
SOLID = 0.3                 # 0.6 cm thick has 1.7 times its area around it): floor as far from the mat's color as a
                            # line is, or what stands on it


def on_mat(mask: np.ndarray, bev: np.ndarray, valid: np.ndarray, color: np.ndarray, limits: np.ndarray,
           ppc: float) -> np.ndarray:
    """The line pixels on the road's own surface (color: color_of it), piece by piece. Where the floor is
    in the mask too, a road line that touches it is one piece with it: such a piece is taken apart, and
    what differs from the floor as a line does (limits: of |B| + |G| + |R|, by row) is looked at again."""
    labels, area, off = _off_mat(mask, bev, valid, color, ppc)
    if not off.any():
        return mask
    kept = mask & ~off[labels]
    if area[off].max() >= FLOOR_CM2 * ppc * ppc:
        gone = mask & ~kept
        floor = np.median(bev[gone][::7], axis=0)
        table = np.abs(_LEVELS - np.asarray(floor, np.float32).reshape(1, 1, 3))
        ink = gone & (cv2.transform(cv2.LUT(bev, table), np.ones((1, 3), np.float32)) > limits)
        if ink.any():
            labels, _, off = _off_mat(ink, bev, valid, color, ppc)
            kept |= ink & ~off[labels]
    return kept


def _off_mat(mask: np.ndarray, bev: np.ndarray, valid: np.ndarray, color: np.ndarray,
             ppc: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The pieces of the mask: (their labels, each one's pixels, which of them are not lines on the mat).
    One with nothing in view around it counts as on the mat: there is no sign against it."""
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8, ltype=cv2.CV_16U)
    k = 2 * max(1, int(round(AROUND_CM * ppc))) + 1
    near = cv2.dilate(labels, np.ones((k, k), np.uint8))
    at = np.flatnonzero((near > 0) & ~mask & valid)
    owner, pixels = near.ravel()[at], bev.reshape(-1, 3)[at]
    sums = np.stack([np.bincount(owner, pixels[:, c], n) for c in range(3)], axis=1)
    around = np.bincount(owner, minlength=n)
    area = stats[:, cv2.CC_STAT_AREA]
    off = (around > 0) & (color_share(sums, color) < ON_MAT_SHARE)
    off |= (area >= FLOOR_CM2 * ppc * ppc) & (around < SOLID * area)
    off[0] = False                                       # the road itself
    return labels, area, off


# A line that a lamp's glare broke (mend_gap_cm). Run 20261223_230502, 65.1 s: rows of ceiling lamps
# mirrored in the glossy marker of the road's edge, and 6-7 cm of it came as near the road's color as
# half the threshold. The piece left near the car was as short as a dash, so the neighbouring road's
# line became the edge, and the line across the corner ahead was not found.
MEND_TO_CM = 26.0           # both ends of the gap are at most this far ahead (farther, dashes blur into a line)
MEND_PIECE_CM = 1.5         # the line on each side of the gap is at least this long,
MEND_LONG_CM = 5.0          # on one side this long (the mat's dashes: 4.7 cm at most). Far ahead two dashes blur
                            # into each other, and the gap between them looked like a line in 16 frames of three
                            # drives; all 35 mended frames of the failed drive have such a piece...
MEND_THICK_CM = 1.2         # ...and on average at most this thick (the mat's lines are ~0.6 cm)
MEND_END_CM = 2.0           # a piece's direction at its end is that of its last 2 cm,
MEND_TURN_DEG = 40.0        # and the other piece starts at most this far off it
MEND_MIN_GAP_CM = 1.0       # two of the mat's dashes lie 0.5 cm apart: a gap this short tells nothing
MEND_DARKER = 25.0          # the line is still seen where it differs this much (the sum of B, G and R; a line in
MEND_BESIDE_CM = 1.0        # full view: ~165) from the road this far to both its sides,
MEND_ACROSS_CM = 0.2        # at most this far off the smooth curve from one piece to the other...
MEND_SEEN = 0.85            # ...along this part of the gap: the broken line of the failed drive was seen along
                            # 72-100 % of its gap, the clean road between two dashes along 80 % at most (1025 gaps
                            # in 8 real drives)


def mend_lines(mask: np.ndarray, bev: np.ndarray, params: Params, surface_sum: float) -> np.ndarray:
    """The line pixels with each line whole that a lamp's glare broke: two pieces of a line that
    go on from one another, at most mend_gap_cm apart, are joined where the line is still seen
    between them, too weak for the threshold. Real gaps show clean road. surface_sum: the road
    color's B + G + R (tells of each piece whether it is a darker line or a lighter one: a dark
    line's pieces and a strip of a lamp's light beside them are not one line)."""
    ppc = params.bev_px_per_cm
    top = max(0, int(mask.shape[0] - (MEND_TO_CM - params.bev_near_cm) * ppc))
    if top >= mask.shape[0]:                             # the view starts farther ahead than that
        return mask
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask[top:].astype(np.uint8), connectivity=8)
    size = np.hypot(stats[:, cv2.CC_STAT_WIDTH], stats[:, cv2.CC_STAT_HEIGHT])
    piece = (size >= MEND_PIECE_CM * ppc) & (stats[:, cv2.CC_STAT_AREA] <= MEND_THICK_CM * ppc * size)
    piece[0] = False                                     # the road itself
    ids = np.flatnonzero(piece)
    if len(ids) < 2 or size[ids].max() < MEND_LONG_CM * ppc:     # no pair would have a long side
        return mask
    ends = [e for k in ids for e in _line_ends(labels, stats[k], k, ppc)]
    own, at, out = np.repeat(ids, 2), np.array([e[0] for e in ends]), np.array([e[1] for e in ends])
    i, j = np.triu_indices(len(own), 1)
    across = at[j] - at[i]
    gap = np.hypot(across[:, 0], across[:, 1])
    ahead = math.cos(math.radians(MEND_TURN_DEG)) * gap
    facing = ((own[i] != own[j])
              & (np.maximum(size[own[i]], size[own[j]]) >= MEND_LONG_CM * ppc)
              & (gap >= MEND_MIN_GAP_CM * ppc) & (gap <= params.mend_gap_cm * ppc)
              & (np.sum(across * out[i], axis=1) >= ahead) & (np.sum(across * out[j], axis=1) <= -ahead))
    if not facing.any():
        return mask
    # darker or lighter than the road: only for the pieces that face another (most frames have
    # none), each inside its own box (~1 ms a call less than over the whole picture)
    light = cv2.transform(bev[top:].astype(np.float32), np.ones((1, 3), np.float32))
    sign = np.zeros(n)
    for k in np.unique(np.concatenate([own[i[facing]], own[j[facing]]])):
        x, y, w, h, area = stats[k]
        inside = labels[y:y + h, x:x + w] == k
        sign[k] = 1.0 if float(light[y:y + h, x:x + w][inside].sum(dtype=np.float64)) / area <= surface_sum else -1.0
    facing &= sign[own[i]] == sign[own[j]]
    if not facing.any():
        return mask
    road = cv2.blur(light, (3, 3))
    mended = mask.astype(np.uint8)
    for a, b in zip(i[facing], j[facing]):
        curve, k = _joint(at[a], out[a], at[b], -out[b]), sign[own[a]]
        if _seen_share(k * light, k * road, curve, piece[_at(labels, curve)], ppc) >= MEND_SEEN:
            cv2.polylines(mended[top:], [np.round(curve).astype(np.int32)], False, 1, max(1, round(0.4 * ppc)))
    return mended.astype(bool)


def _main_axis(points: np.ndarray) -> np.ndarray:
    """The unit direction the points (N, 2) lie along."""
    x, y = (points - points.mean(axis=0)).T
    angle = 0.5 * math.atan2(2.0 * float(x @ y), float(x @ x - y @ y))
    return np.array([math.cos(angle), math.sin(angle)])


def _line_ends(labels: np.ndarray, stat: np.ndarray, k: int, ppc: float) -> List[Tuple[np.ndarray, np.ndarray]]:
    """Both ends of the piece of line labeled k: (its middle there, the direction out of it)."""
    x, y, w, h = (int(v) for v in stat[:4])
    ys, xs = nonzero(labels[y:y + h, x:x + w] == k)
    points = np.stack([xs + x, ys + y], axis=1).astype(float)
    along = points @ _main_axis(points)
    ends = []
    for tip in (points[np.argmin(along)], points[np.argmax(along)]):
        tail = points[np.hypot(*(points - tip).T) <= MEND_END_CM * ppc]
        middle, axis = tail.mean(axis=0), _main_axis(tail)
        reach = float(axis @ (tip - middle))
        ends.append((middle + reach * axis, axis if reach >= 0 else -axis))
    return ends


def _joint(a: np.ndarray, a_dir: np.ndarray, b: np.ndarray, b_dir: np.ndarray) -> np.ndarray:
    """The smooth curve (a point a pixel) from a, leaving in a_dir, to b, arriving in b_dir."""
    length = float(np.hypot(*(b - a)))
    s = np.linspace(0.0, 1.0, int(round(length)) + 1)[:, None]
    return ((2 * s ** 3 - 3 * s ** 2 + 1) * a + (s ** 3 - 2 * s ** 2 + s) * length * a_dir
            + (3 * s ** 2 - 2 * s ** 3) * b + (s ** 3 - s ** 2) * length * b_dir)


def _at(image: np.ndarray, points: np.ndarray) -> np.ndarray:
    """The image at the points (x, row), rounded and kept inside it."""
    q = np.round(points).astype(int)
    return image[np.clip(q[:, 1], 0, image.shape[0] - 1), np.clip(q[:, 0], 0, image.shape[1] - 1)]


def _seen_share(light: np.ndarray, road: np.ndarray, curve: np.ndarray, skip: np.ndarray, ppc: float) -> float:
    """The part of the curve along which a line is seen: darker than the road at both its sides.
    skip: the points on other pieces of line, which tell nothing (a dash between two dashes)."""
    if len(curve) - np.count_nonzero(skip) < MEND_MIN_GAP_CM * ppc:
        return 0.0
    t = np.gradient(curve, axis=0)
    t /= np.maximum(np.hypot(t[:, 0], t[:, 1]), 1e-6)[:, None]
    normal = np.stack([-t[:, 1], t[:, 0]], axis=1)
    line = np.min([_at(light, curve + k * MEND_ACROSS_CM * ppc * normal) for k in (-1.0, -0.5, 0.0, 0.5, 1.0)], axis=0)
    beside = np.min([_at(road, curve + side * MEND_BESIDE_CM * ppc * normal) for side in (-1, 1)], axis=0)
    return float(np.mean((beside - line >= MEND_DARKER)[~skip]))
