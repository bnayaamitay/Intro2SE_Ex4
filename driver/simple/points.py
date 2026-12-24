"""
Stage 1: points on the lines, each with a type, and the center estimate of each.

In the bird's-eye view, line pixels (driver/lines.py) split into dashes (short blobs along
the road: the old shape test) and edges (long lines). Each type is cut into cells of
CELL_CM; a cell with pixels gives one point (their mean) and the line's direction there
(the main axis of the same type's pixels in the cells around it). An edge line is left or
right of the guide (the path carried from earlier frames; straight ahead without one) by
its end nearest the car: one line is one edge, even where a turn carries it across the
guide farther ahead.

The shape test is not enough on the real mat: the car's camera sees a solid edge in pieces,
each as short as a dash may be. So the points are also grouped into lines by where they lie
across the road (place_groups), and a dash-shaped piece is an edge when its line is one:
the outer line of three that lie like an edge, the dashes and an edge; or, of two lines with no
long edge between them, the two edges a road apart, or the longer-pieced of two lines half a
road apart (the dashes are short). There are no other decisions here.

Coordinates: (lateral cm, + right; forward cm from the camera's ground point).
"""

from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass
from typing import List, Optional, Tuple

import cv2
import numpy as np

from driver.lines import blob_points, covariance, find_lines, nonzero, view_side
from driver.params import Params
from driver.simple.params import SimpleParams
from driver.simple.path import Path, bev_to_cm

LEFT, RIGHT, DASH = 0, 1, 2
CELL_CM = 0.5
MIN_SIDE_FRAC = 0.1      # an edge line's near end is at least this part of the road width from the guide
                         # (a line right under the car has no side; in a turn as tight as the car's lock
                         # the outer edge passes ~2.5 cm from its axis at the bottom of the view)...
MAX_SIDE_FRAC = 1.0      # ...and at most this part
WIDE_CM = 2.5            # a blob part thicker than this is no line (lines are 0.6-1.5 cm) but an area,
                         # like the floor beyond the mat's edge (sim real_mat, 2026-12-20: its strip
                         # gave 75-139 false edge points a frame at the side of the view)
NEAR_END_CM = 1.0        # an edge line's near end: its pixels within this distance of its nearest one
LINE_LIKE = 2.0          # a point's neighborhood spreads at least this much more along the line than across
PLACE_GAP_CM = 2.0       # points this far apart across the road belong to different lines
PLACE_MIN_POINTS = 5     # a line has at least this many points
HALF_ROAD = (0.3, 0.7)   # two lines this part of the road width apart: an edge and the dashes
FULL_ROAD = (0.75, 1.25) # ...: the two edges
# An island's tip (a U-turn ahead, #50). Run 204554 before the second right U-turn: the tip ~7 x 6 cm
# in view at 9.5-19 cm ahead, its near leg ~0.45-0.5 road widths from the guide; the sign drawn
# beyond the outer line ~1.0 road widths. A prototype over 4 runs found tips only before U-turns,
# and blurred far lines (30-56 cm ahead) in isolated frames.
TIP_MIN_LEN_FRAC = 0.5   # a tip holds at least this part of a road width of line...
TIP_END_HOPS = 3         # ...an end's way is the mean of its points this few hops from it, which
TIP_END_STEADY = 0.7     # point one way (that mean at least this long: a ring's two halves cancel)...
TIP_TURN_COS = -0.7      # ...and the two ends point opposite ways (turned back by 135 degrees or more)
TIP_OPEN_CM = 0.5        # ...its farthest point lies between its ends along the line and this far beyond
                         # both (it opens toward the car; a U opening away has its farthest point at an end)
TIP_WIDTH_FRAC = 1.0     # ...its legs lie at most a road width apart (wider: the U-turn's outer edge)
TIP_SIDE_FRAC = (0.2, 0.7)  # ...its point nearest the guide lies this part of a road width from it
TIP_MAX_CM = 30.0        # ...and its apex at most this far ahead
TIP_JOIN_CM = 4.5        # two lines whose far ends come this close are one tip whose apex the view lost:
                         # ~20 cm ahead a line across the view is too thin for the mask (run 223430,
                         # 42.3-42.8 s: the legs' ends 4.0 -> 1.6 cm apart; the tip showed only at 16 cm)
TIP_JOIN_END_CM = 2.0    # ...each end within this of its line's farthest point,
TIP_JOIN_LEG_CM = 7.0    # ...each line this long ahead: the island's legs 11-12 cm (run 223430); two slanted
                         # pieces 5 cm ahead, their ends 4 cm apart, made a false tip (run 193052, 126.7 s)


@dataclass(frozen=True)
class Tip:
    """An island's tip ahead: one line that turns back on itself, opening toward the car. The
    road goes around it: a U-turn to its side."""
    side: int                       # +1: right of the guide, -1: left
    apex: Tuple[float, float]       # its farthest point ahead, (lateral, forward) cm
    seen_cm: float = 0.0            # how far the car drove with it in view (TipMemory counts)


@dataclass
class Points:
    xy: np.ndarray          # (N, 2) cm
    kind: np.ndarray        # (N,) LEFT, RIGHT or DASH
    tangent: np.ndarray     # (N, 2) unit vectors along the line: forward part >= 0, or where
                            # along is True, pointing along the line away from its end nearest the car
    along: Optional[np.ndarray] = None   # (N,) the tangent's direction along the line is known
    tips: Tuple[Tip, ...] = ()           # islands' tips in view (with uturn_cue)

    @staticmethod
    def empty() -> "Points":
        return Points(np.zeros((0, 2)), np.zeros(0, np.int8), np.zeros((0, 2)), np.zeros(0, bool))


ORIENT_NEAR_CM = 1.5     # a line point's way along its line is taken from its neighbors this near
LINK_CM = 1.0            # line points this near are linked (they are 0.5 cm apart, in cells)
SLOPE_MAX = 3.0          # a guide slope (d lateral / d forward) is kept within this (72 degrees):
                         # a guide running across the view has no useful slope, and tan grows without bound


def _guide_slopes(guide: Optional[Path], xy: np.ndarray) -> np.ndarray:
    """d lateral / d forward of the guide at its point nearest each of xy (0 without one)."""
    xy = np.asarray(xy, float).reshape(-1, 2)
    if guide is None:
        return np.zeros(len(xy))
    return np.clip(np.tan(guide.heading_at(guide.nearest_s(xy))), -SLOPE_MAX, SLOPE_MAX)


def _guide_offset(guide: Optional[Path], xy: np.ndarray) -> np.ndarray:
    """Signed cm across the road from the guide (+ = right); the lateral cm without one."""
    xy = np.asarray(xy, float).reshape(-1, 2)
    return guide.offset(xy) if guide is not None else xy[:, 0]


def _dash_mask(mask: np.ndarray, valid: np.ndarray, width_px: float, params: Params, birdseye,
               guide: Optional[Path], any_angle: bool = False,
               any_from_cm: float = math.inf, joints: Optional[np.ndarray] = None) -> np.ndarray:
    """Pixels of blobs shaped like a dash: short, thin, along the road (the guide's direction),
    not cut by the side of the camera's view (the old shape test, without the chain and the
    gap check), and not a broken line that was mended (its joints are in it)."""
    p = params
    out = np.zeros_like(mask)
    side = view_side(valid)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    long_max = p.dash_max_len_frac * width_px
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        if area < 4 or max(w, h) > 2 * long_max:
            continue
        blob = labels[y:y + h, x:x + w] == i
        pts = blob_points(blob, x, y)
        (_, _), (rw, rh), _ = cv2.minAreaRect(pts)
        long_side, short_side = max(rw, rh) + 1, min(rw, rh) + 1
        if not (p.dash_min_len_frac * width_px <= long_side <= long_max):
            continue
        if short_side > p.dash_max_thick_frac * width_px or long_side / short_side < p.dash_min_aspect:
            continue
        evals, evecs = np.linalg.eigh(covariance(pts))
        axis = evecs[:, np.argmax(evals)]                # (dx, drow)
        mid = bev_to_cm(birdseye, pts.mean(axis=0, keepdims=True))
        road = np.array([-_guide_slopes(guide, mid)[0], 1.0])
        cos = abs(axis @ road) / np.linalg.norm(road)
        free = any_angle or mid[0, 1] >= any_from_cm
        if not free and math.degrees(math.acos(min(1.0, cos))) > p.dash_max_angle_deg:
            continue
        if (blob & side[y:y + h, x:x + w]).any():
            continue
        if joints is not None and (blob & joints[y:y + h, x:x + w]).any():
            continue
        out[y:y + h, x:x + w] |= blob
    return out


def _pieces(mask: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """(label image, stats) of the mask's connected pieces."""
    _, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    return labels, stats


def _long_lines(stats: np.ndarray, min_len_px: float, min_span_px: float) -> np.ndarray:
    """The labels of the pieces that reach far enough forward to be an edge line, or that are
    longer than the road is wide (the outer edge of a hairpin runs sideways)."""
    h, w = stats[1:, cv2.CC_STAT_HEIGHT], stats[1:, cv2.CC_STAT_WIDTH]
    return np.flatnonzero((h >= min_len_px) | (np.hypot(h, w) >= min_span_px)) + 1


def _near_end_offset(line: np.ndarray, origin: Tuple[int, int], birdseye, guide: Optional[Path]) -> float:
    """Lateral cm of an edge line's end nearest the car, from the guide there. line: a mask cut
    from the BEV at origin (x, row)."""
    ys, xs = nonzero(line)
    xs, ys = xs + origin[0], ys + origin[1]
    near = ys >= ys.max() - NEAR_END_CM * birdseye.px_per_cm
    x, forward = bev_to_cm(birdseye, np.array([[xs[near].mean(), ys[near].mean()]]))[0]
    return float(_guide_offset(guide, np.array([[x, forward]]))[0])


def _cells(mask: np.ndarray, cell_px: float, origin: Tuple[int, int] = (0, 0)) -> Tuple[np.ndarray, np.ndarray]:
    """One point per cell with pixels (on the line's middle, BEV px) and the line's direction
    there (the main axis of the pixels in the 3 x 3 cells around it, (dx, drow), unit). Cells
    whose neighborhood is not line-like (a line's end) give no point. origin: where the mask's
    corner lies in the BEV (x, row), for a mask cut from it (the same cells, less work)."""
    ys, xs = nonzero(mask)
    if len(xs) == 0:
        return np.zeros((0, 2)), np.zeros((0, 2))
    ys, xs = ys + origin[1], xs + origin[0]
    gh, gw = int((mask.shape[0] + origin[1]) // cell_px) + 1, int((mask.shape[1] + origin[0]) // cell_px) + 1
    cy, cx = (ys // cell_px).astype(int), (xs // cell_px).astype(int)
    xs, ys = xs.astype(np.float64), ys.astype(np.float64)
    # the sums in each cell and in the 3 x 3 around it (bincount and one filter for all six:
    # ~3x faster than np.add.at and a filter each; whole numbers, so the same sums)
    cell = cy * gw + cx
    grids = np.stack([np.bincount(cell, values, gh * gw)
                      for values in (np.ones_like(xs), xs, ys, xs * xs, xs * ys, ys * ys)],
                     axis=1).reshape(gh, gw, 6)
    box = cv2.filter2D(grids, -1, np.ones((3, 3)), borderType=cv2.BORDER_CONSTANT)
    rows, cols = nonzero(grids[:, :, 0] != 0)
    grids, box = grids[rows, cols].T, box[rows, cols].T   # (6, cells with pixels)
    n = grids[0]
    centers = np.stack([grids[1] / n, grids[2] / n], axis=1)
    bn = box[0]
    mx, my = box[1] / bn, box[2] / bn
    sxx = box[3] / bn - mx * mx
    sxy = box[4] / bn - mx * my
    syy = box[5] / bn - my * my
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


def _hops(near: List[List[int]], start: int) -> np.ndarray:
    """Hops from start through the neighbor graph near (each point's neighbors); inf where
    unreached. Plain lists: a line is a long thin graph, ~10x faster than a matrix step a hop."""
    dist = [math.inf] * len(near)
    dist[start] = 0
    front, k = [start], 0
    while front:
        k += 1
        ahead = []
        for i in front:
            for j in near[i]:
                if dist[j] == math.inf:
                    dist[j] = k
                    ahead.append(j)
        front = ahead
    return np.array(dist, float)


def _rank_along(xy: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """(rank, d2): each point's place along one line, in hops through neighboring points from
    the line's end nearer the car (inf where not linked to it), and the squared distances
    between the points. The ends are the points farthest in hops (the point nearest the car may
    be the middle of a line across the view, and a greedy chain skips points and comes back to
    them: both turned half a line around, review 2026-12-20)."""
    d2 = (xy[:, 0, None] - xy[None, :, 0]) ** 2 + (xy[:, 1, None] - xy[None, :, 1]) ** 2
    linked = d2 <= LINK_CM ** 2
    np.fill_diagonal(linked, False)
    near: List[List[int]] = [[] for _ in range(len(xy))]
    for i, j in zip(*(a.tolist() for a in nonzero(linked))):
        near[i].append(j)
    def far_end(start: int) -> Tuple[int, np.ndarray]:
        hops = _hops(near, start)
        top = np.flatnonzero(hops == np.max(np.where(np.isfinite(hops), hops, -1)))
        return int(top[np.argmax(d2[start, top])]), hops     # of the farthest in hops, the farthest

    e1, _ = far_end(int(np.argmin(np.hypot(xy[:, 0], xy[:, 1]))))
    e2, h1 = far_end(e1)
    return (h1 if np.hypot(*xy[e1]) <= np.hypot(*xy[e2]) else _hops(near, e2)), d2


def _orient_along(xy: np.ndarray, tangent: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """(tangents, known): the tangents of one line's points turned to point along it, away from
    its end nearer the car, and where that is known (see _rank_along). Points not linked to
    that end keep their tangent."""
    tangent, known, _ = _orient_ranked(xy, tangent)
    return tangent, known


def _orient_ranked(xy: np.ndarray, tangent: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """_orient_along, and the points' rank along the line."""
    n = len(xy)
    if n < 2:
        return tangent, np.zeros(n, bool), np.full(n, np.inf)
    rank, d2 = _rank_along(xy)
    known = np.isfinite(rank)
    # the way along the line at each point: its neighbors farther along minus those nearer
    close = d2 <= ORIENT_NEAR_CM ** 2
    r = np.where(known, rank, 0.0)
    later = np.sign(r[None, :] - r[:, None]) * close * (known[None, :] & known[:, None])
    way = later @ xy - later.sum(axis=1)[:, None] * xy           # sum of later[i, j] (xy_j - xy_i)
    sign = np.sign(np.sum(tangent * way, axis=1))
    sign[sign == 0] = 1.0
    sign[~known] = 1.0
    return tangent * sign[:, None], known & (np.abs(np.sum(tangent * way, axis=1)) > 0), rank


def _tip(xy: np.ndarray, tangent: np.ndarray, guide: Optional[Path], width_cm: float) -> Optional[Tip]:
    """The line of these points (cm, tangents from _cells) as an island's tip, or None (see
    the TIP_ constants)."""
    if xy[:, 1].max() > TIP_MAX_CM:                  # no tip's apex is that far: most edge lines
        return None                                  # end here, before the costly ordering
    tangent, known, rank = _orient_ranked(xy, tangent)
    if known.sum() < TIP_MIN_LEN_FRAC * width_cm / CELL_CM:
        return None
    r = rank[known]
    first = known & (rank <= r.min() + TIP_END_HOPS)
    last = known & (rank >= r.max() - TIP_END_HOPS)
    w1, w2 = tangent[first].mean(axis=0), tangent[last].mean(axis=0)
    n1, n2 = float(np.hypot(*w1)), float(np.hypot(*w2))
    if min(n1, n2) < TIP_END_STEADY or float(w1 @ w2) / (n1 * n2) > TIP_TURN_COS:
        return None
    a = int(np.argmax(xy[:, 1]))
    apex = xy[a]
    p1, p2 = xy[first].mean(axis=0), xy[last].mean(axis=0)
    if (apex[1] > TIP_MAX_CM or not known[a] or not r.min() + TIP_END_HOPS < rank[a] < r.max() - TIP_END_HOPS
            or apex[1] - max(p1[1], p2[1]) < TIP_OPEN_CM):
        return None
    gap = p2 - p1
    if abs(w1[0] * gap[1] - w1[1] * gap[0]) / n1 > TIP_WIDTH_FRAC * width_cm:   # across the legs
        return None
    off = _guide_offset(guide, xy)
    if not TIP_SIDE_FRAC[0] * width_cm <= float(np.min(np.abs(off))) <= TIP_SIDE_FRAC[1] * width_cm:
        return None
    return Tip(1 if float(np.median(off)) > 0 else -1, (float(apex[0]), float(apex[1])))


def _tips(labels: np.ndarray, stats: np.ndarray, birdseye, guide: Optional[Path],
          width_cm: float) -> Tuple[Tip, ...]:
    """The islands' tips among the lines of a mask (BEV px, given as its _pieces), each line
    tested whole: close to the car a tip is a U too short to be an edge line (run 204554, 43.1 s).
    With none, each two lines whose far ends nearly meet are tested as one (_joined)."""
    out, pieces = [], []
    for i in range(1, len(stats)):
        x, y, w, h, _ = stats[i]
        if max(w, h) < TIP_MIN_LEN_FRAC * width_cm * birdseye.px_per_cm / 2:
            continue                                     # too small to hold that much line
        piece = (labels[y:y + h, x:x + w] == i, (int(x), int(y)))
        pieces.append(piece)
        tip = _line_tip(*piece, birdseye, guide, width_cm)
        if tip is not None:
            out.append(tip)
    if not out:
        for piece in _joined(pieces, birdseye):
            tip = _line_tip(*piece, birdseye, guide, width_cm)
            if tip is not None:
                out.append(tip)
    return tuple(out)


def _line_tip(line: np.ndarray, origin: Tuple[int, int], birdseye, guide: Optional[Path],
              width_cm: float) -> Optional[Tip]:
    """One line (a mask cut from the BEV at origin (x, row)) as an island's tip, or None."""
    centers, axis = _cells(line, CELL_CM * birdseye.px_per_cm, origin)
    if len(centers) < TIP_MIN_LEN_FRAC * width_cm / CELL_CM:
        return None
    return _tip(*_to_car(birdseye, centers, axis), guide, width_cm)


def _joined(pieces: List[Tuple[np.ndarray, Tuple[int, int]]], birdseye) -> List[Tuple[np.ndarray, Tuple[int, int]]]:
    """Each two lines (masks cut from the BEV, with their origins) whose far ends (near each
    line's farthest point) come within TIP_JOIN_CM, as one line with a bridge between those
    ends: a U whose apex the view lost. Their tips are tested like any line's, so two lines that
    do not turn back stay no tip."""
    ppc = birdseye.px_per_cm
    join_px, end_px = TIP_JOIN_CM * ppc, int(round(TIP_JOIN_END_CM * ppc))
    legs = []
    for line, (x, y) in pieces:
        if line.shape[0] < TIP_JOIN_LEG_CM * ppc:        # forward = up the rows
            continue
        yx = np.argwhere(line[:end_px + 1]) + (y, x)     # the far end: the top rows
        legs.append((line, (x, y), yx[::max(1, len(yx) // 150)]))
    out = []
    for a in range(len(legs)):
        for b in range(a + 1, len(legs)):
            (la, (xa0, ya0), ea), (lb, (xb0, yb0), eb) = legs[a], legs[b]
            if max(xa0, xb0) - min(xa0 + la.shape[1], xb0 + lb.shape[1]) > join_px:
                continue                                 # too far apart across
            d2 = ((ea[:, None, :] - eb[None, :, :]) ** 2).sum(axis=2)
            k = int(np.argmin(d2))
            if d2.flat[k] > join_px ** 2:
                continue
            (ya, xa), (yb, xb) = ea[k // d2.shape[1]], eb[k % d2.shape[1]]
            x0, y0 = min(xa0, xb0), min(ya0, yb0)
            x1 = max(xa0 + la.shape[1], xb0 + lb.shape[1])
            y1 = max(ya0 + la.shape[0], yb0 + lb.shape[0])
            both = np.zeros((y1 - y0, x1 - x0), np.uint8)
            both[ya0 - y0:ya0 - y0 + la.shape[0], xa0 - x0:xa0 - x0 + la.shape[1]] |= la.astype(np.uint8)
            both[yb0 - y0:yb0 - y0 + lb.shape[0], xb0 - x0:xb0 - x0 + lb.shape[1]] |= lb.astype(np.uint8)
            cv2.line(both, (int(xa - x0), int(ya - y0)), (int(xb - x0), int(yb - y0)), 1,
                     max(1, int(round(0.5 * ppc))))
            out.append((both.astype(bool), (x0, y0)))
    return out


def place_groups(across: np.ndarray) -> List[np.ndarray]:
    """The points' indices split into lines, left to right, by where they lie across the road
    (cm; the lines' slant taken out): sorted, a gap of PLACE_GAP_CM starts a new line. Lines
    of fewer than PLACE_MIN_POINTS are dropped."""
    order = np.argsort(across)
    cuts = np.flatnonzero(np.diff(across[order]) > PLACE_GAP_CM) + 1
    return [g for g in np.split(order, cuts) if len(g) >= PLACE_MIN_POINTS]


def _across(xy: np.ndarray, tangent: np.ndarray, guide: Optional[Path]) -> np.ndarray:
    """Each point's place across the road: lateral cm from the guide, less the lines' common
    slant from it (the median of the points' directions)."""
    off, guide_slope = _guide_offset(guide, xy), _guide_slopes(guide, xy)
    along = tangent[:, 1] > 0.5
    slope = float(np.median(tangent[along, 0] / tangent[along, 1] - guide_slope[along])) if along.any() else 0.0
    return off - slope * xy[:, 1]


def _by_place(xy: np.ndarray, kind: np.ndarray, tangent: np.ndarray, piece_cm: np.ndarray,
              guide: Optional[Path], width_cm: float) -> np.ndarray:
    """The kinds with dash-shaped points on an edge's line made edges (see the docstring)."""
    across = _across(xy, tangent, guide)
    groups = place_groups(across)
    if len(groups) < 2:
        return kind
    mid = [float(np.median(across[g])) for g in groups]
    half = lambda d: HALF_ROAD[0] * width_cm <= d <= HALF_ROAD[1] * width_cm
    full = lambda d: FULL_ROAD[0] * width_cm <= d <= FULL_ROAD[1] * width_cm
    kind = kind.copy()

    def edge(g, side):
        kind[g[kind[g] == DASH]] = side

    for a in range(len(groups) - 2):                    # an edge, the dashes, an edge
        if half(mid[a + 1] - mid[a]) and half(mid[a + 2] - mid[a + 1]) and full(mid[a + 2] - mid[a]):
            edge(groups[a], LEFT)
            edge(groups[a + 2], RIGHT)
            return kind
    if len(groups) == 2 and np.all(kind[np.concatenate(groups)] == DASH):
        apart = mid[1] - mid[0]
        if full(apart) and mid[0] < 0 < mid[1]:         # the two edges, the dashes not seen
            edge(groups[0], LEFT)
            edge(groups[1], RIGHT)
        elif half(apart):                               # an edge and the dashes: the dashes are short
            longer = int(piece_cm[groups[1]].max() > piece_cm[groups[0]].max())
            edge(groups[longer], RIGHT if longer else LEFT)
    return kind


def _piece_cm(mask: np.ndarray, centers_px: np.ndarray, birdseye) -> np.ndarray:
    """The length (cm, its box's diagonal) of the mask's piece under each point."""
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    length = np.hypot(stats[:, cv2.CC_STAT_WIDTH], stats[:, cv2.CC_STAT_HEIGHT]) / birdseye.px_per_cm
    length[0] = 0.0
    h, w = labels.shape
    # the highest label in the 3 x 3 window of each point, all windows at once (~0.3 ms less than
    # one by one); at the picture's side the window's pixels outside repeat the ones inside
    x, y = np.rint(centers_px).astype(int).T
    d = np.arange(-1, 2)
    rows, cols = np.clip(y[:, None] + d, 0, h - 1), np.clip(x[:, None] + d, 0, w - 1)
    return length[labels[rows[:, :, None], cols[:, None, :]].max(axis=(1, 2))]


def _drop_areas(mask: np.ndarray, px_per_cm: float) -> np.ndarray:
    """The mask without its parts thicker than WIDE_CM in every direction (and their rim): an
    area that differs from the road is not a line, though lines that touch it stay."""
    k = max(3, int(round(WIDE_CM * px_per_cm)) | 1)
    wide = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_OPEN, np.ones((k, k), np.uint8))
    if not wide.any():
        return mask
    rim = cv2.dilate(wide, np.ones((5, 5), np.uint8)).astype(bool)
    return mask & ~rim


def find_points(bev: np.ndarray, valid: np.ndarray, params: Params, sp: SimpleParams, birdseye,
                guide: Optional[Path], surface: Optional[np.ndarray] = None, turning: bool = False,
                lines_seen=None) -> Points:
    """The typed line points of this view. turning (the car in a sharp turn): a dash may lie
    in any direction and anywhere an edge may, not only along the guide and within half a road
    of it. The guide is the path carried from the last frame, and in full right lock it is off:
    in the right U-turn of run 161323 most dash-shaped blobs were dropped for their direction
    or place against it (3.6 dash points a frame, against 35 in the left turns).
    lines_seen: this view's lines, when they are known already (driver/mat.py)."""
    mask, joints = find_lines(bev, valid, params, surface) if lines_seen is None else lines_seen
    mask = _drop_areas(mask, birdseye.px_per_cm)
    width_px = sp.road_width_cm * birdseye.px_per_cm
    any_from = params.dash_any_angle_from_cm if params.dash_any_angle_from_cm > 0 else math.inf
    dashes = _dash_mask(mask, valid, width_px, params, birdseye, guide, any_angle=turning,
                        any_from_cm=any_from, joints=joints)
    lines = mask & ~dashes
    labels, stats = _pieces(lines)                     # once, for the tips and for the edges
    tips = _tips(labels, stats, birdseye, guide, sp.road_width_cm) if params.uturn_cue else ()
    edges = _long_lines(stats, params.edge_min_len_frac * width_px,
                        params.edge_min_span_frac * width_px)
    cell_px = CELL_CM * birdseye.px_per_cm
    parts = []
    for label in edges:                                # one edge line at a time, in its own box
        x, y, w, h, _ = stats[label]
        line, origin = labels[y:y + h, x:x + w] == label, (int(x), int(y))
        offset = _near_end_offset(line, origin, birdseye, guide)
        if not MIN_SIDE_FRAC * sp.road_width_cm <= abs(offset) <= MAX_SIDE_FRAC * sp.road_width_cm:
            continue
        centers, axis = _cells(line, cell_px, origin)
        if len(centers):
            xy, t = _to_car(birdseye, centers, axis)
            t, known = _orient_along(xy, t)
            parts.append((xy, np.full(len(xy), LEFT if offset < 0 else RIGHT, np.int8), t,
                          np.full(len(xy), np.inf), known))
    centers, axis = _cells(dashes, cell_px)
    if len(centers):
        xy, t = _to_car(birdseye, centers, axis)
        offset = _guide_offset(guide, xy)
        keep = np.abs(offset) <= MAX_SIDE_FRAC * sp.road_width_cm    # an edge in pieces is as far as an edge
        parts.append((xy[keep], np.full(int(keep.sum()), DASH, np.int8), t[keep],
                      _piece_cm(dashes, centers[keep], birdseye), np.zeros(int(keep.sum()), bool)))
    if not parts:
        return dataclasses.replace(Points.empty(), tips=tips)
    xy, t = np.vstack([q[0] for q in parts]), np.vstack([q[2] for q in parts])
    kind = _by_place(xy, np.concatenate([q[1] for q in parts]), t,
                     np.concatenate([q[3] for q in parts]), guide, sp.road_width_cm)
    offset = _guide_offset(guide, xy)
    in_road = np.where(turning | (xy[:, 1] >= any_from), MAX_SIDE_FRAC, 0.5) * sp.road_width_cm
    keep = (kind != DASH) | (np.abs(offset) <= in_road)   # a dash is in the road
    along = np.concatenate([q[4] for q in parts])
    return Points(xy[keep], kind[keep], t[keep], along[keep], tips)


def oriented_estimates(points: Points, sp: SimpleParams) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(forward, backward, weight): each point's center estimate with its tangent as stored and
    with the tangent turned around. The walk picks one per point by its own heading. A point
    whose direction along its line is known (an edge, ordered from its near end) keeps its own:
    an edge across the view past a corner still knows its inner side, where the walk's heading,
    nearly square to it, would be a coin toss."""
    xy, weight = center_estimates(points, sp)
    along = points.along if points.along is not None else np.zeros(len(xy), bool)
    return xy, np.where(along[:, None], xy, 2 * points.xy - xy), weight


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
