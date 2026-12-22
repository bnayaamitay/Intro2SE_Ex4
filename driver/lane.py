"""
Find the lane center in a bird's-eye view (BEV) image.

How it works, in short:
  1. Mark "line" pixels (anything that differs from the road color).
  2. Find dash-shaped blobs (short, thin, pointing along the road).
  3. Scan rows from the bottom up. In each row, follow the left and right edge
     lines from where they were in the row below.
  4. Pick a center point for the row: midpoint of the edges, else a dash,
     else one edge +/- half the road width.
  5. Fit a smooth curve through the center points.

Nothing about the track is a fixed size: limits are fractions of the road
width W, which is measured while driving.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from enum import IntEnum
from typing import List, Optional, Tuple

import cv2
import numpy as np

from driver.edge_check import far_side_ok, line_thickness_cm
from driver.lines import line_mask, surface_color
from driver.params import Params


class Confidence(IntEnum):
    """How sure we are about the lane, best last."""
    LOST = 0
    ONE_EDGE = 1
    DASHES = 2
    BOTH_EDGES = 3


@dataclass
class LaneEstimate:
    center_bev: np.ndarray                    # (N, 2) BEV pixels along the center, bottom to top
    confidence: Confidence
    center_offset: Optional[float]            # -1 .. +1 at the steering point, None when lost
    target_cm: Optional[Tuple[float, float]]  # (lateral cm, forward cm) of the steering point
    curvature: float                          # max |curvature| ahead, 1/cm
    road_width_cm: Optional[float]
    heading_deg: Optional[float] = None       # the lane's direction at the steering point, + = right,
                                              # from this frame alone (not smoothed); None when lost
    curvature_raw: float = 0.0                # the curvature before the fit's uncertainty is taken off
    curvature_sigma: float = 0.0              # standard error of the fitted curvature (1/cm); inf = unknown
    bend: int = 0                             # +1 the road bends right, -1 left, 0 straight
    corner_cm: Optional[float] = None         # a sharp corner: forward cm (from the lens) of the line across
                                              # the road ahead; None = no such line
    corner_side: int = 0                      # the side the road goes on there: -1 left, +1 right, 0 unknown
    far_point_cm: Optional[Tuple[float, float]] = None   # far_point_cm along the center (the blue dot)
    far_side_cm: float = 0.0                  # how far it lies to the side of the line's near direction, + = right
    uturn_side: int = 0                       # an island's tip ahead (uturn_cue): a U-turn to this side, 0 = none
    uturn_cm: Optional[float] = None          # ...its apex's forward cm


def _lost(road_width_cm: Optional[float]) -> LaneEstimate:
    return LaneEstimate(np.zeros((0, 2)), Confidence.LOST, None, None, 0.0, road_width_cm)


def _circle_curvature(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    """Curvature of the circle through three (lateral, forward) cm points, + = bends right."""
    cross = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
    sides = np.linalg.norm(b - a) * np.linalg.norm(c - b) * np.linalg.norm(c - a)
    return float(-2 * cross / sides) if sides > 0 else 0.0


def far_point(center_cm: np.ndarray, along_cm: float, dir_cm: float,
              min_s: float = 0.0) -> Tuple[Optional[Tuple[float, float]], float]:
    """The point along_cm along a (lateral, forward) cm line from its near end (its far end if
    the line is shorter), and how far that point lies to the side (+ = right) of the line's near
    direction: the chord from its first point to the point dir_cm along it. A turn far ahead
    shows here before the near part of the line bends.
    (None, 0) for fewer than two points, or a line shorter than min_s: the caller passes the
    steering point's place on the line plus a gap, so the far point never sits on the steering
    point (on the real mat a one-edge line is often only ~7 cm long, 2026-12-22 run 120538)."""
    c = np.asarray(center_cm, float).reshape(-1, 2)
    if len(c) < 2:
        return None, 0.0
    s = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(c, axis=0).T))])
    if s[-1] < min_s:
        return None, 0.0
    def at(d: float) -> np.ndarray:
        d = min(d, s[-1])
        return np.array([np.interp(d, s, c[:, 0]), np.interp(d, s, c[:, 1])])
    far = at(along_cm)
    u = at(dir_cm) - c[0]
    n = math.hypot(u[0], u[1])
    if n < 1e-9:
        return (float(far[0]), float(far[1])), 0.0
    v = far - c[0]
    return (float(far[0]), float(far[1])), float((u[1] * v[0] - u[0] * v[1]) / n)


def keep_side(coeffs: np.ndarray, prev_coeffs: np.ndarray, steer_row: float,
              width_px: float) -> np.ndarray:
    """One edge in view: a jump of the center of more than SIDE_FLIP_FRAC of a road width at
    the steering point, where the center a road width back lies nearer the old one, is the edge
    read as the other side's: put the center back on the old side (a new array); else coeffs.
    Run 162323, 31.5 s: after a left corner the center jumped from 1.3 to 16.9 cm on a 12.4 cm
    road while the road still went left, and the car followed it off the mat."""
    jump = np.polyval(coeffs, steer_row) - np.polyval(prev_coeffs, steer_row)
    if abs(jump) <= SIDE_FLIP_FRAC * width_px:
        return coeffs
    flipped = np.array(coeffs, float)
    flipped[-1] -= math.copysign(width_px, jump)
    if abs(np.polyval(flipped, steer_row) - np.polyval(prev_coeffs, steer_row)) >= abs(jump) / 2:
        return coeffs
    return flipped


SIDE_FLIP_FRAC = 0.6


def extend_to(points_cm: np.ndarray, ahead_cm: float, dir_cm: float = 3.0) -> Tuple[float, float]:
    """The first point of a (lateral, forward) cm line at least ahead_cm from the camera's ground
    point; if the line ends nearer, it goes on straight in the direction of its last dir_cm until
    it is ahead_cm away. A steering point at the line's end comes close to the car when the line
    is short (often ~7 cm on the real mat with one edge, 2026-12-22), and the steering twitches."""
    c = np.asarray(points_cm, float).reshape(-1, 2)
    dist = np.hypot(c[:, 0], c[:, 1])
    far_enough = np.flatnonzero(dist >= ahead_cm)
    if len(far_enough):
        k = int(far_enough[0])
        return float(c[k, 0]), float(c[k, 1])
    end = c[-1]
    back = c[0]
    for k in range(len(c) - 2, -1, -1):
        back = c[k]
        if math.hypot(*(end - back)) >= dir_cm:
            break
    u = end - back
    n = math.hypot(u[0], u[1])
    if n < 1e-9:
        return float(end[0]), float(end[1])
    u = u / n
    # |end + t u| = ahead: t^2 + 2 (end . u) t + |end|^2 - ahead^2 = 0, the positive root
    b = float(end @ u)
    disc = b * b - (float(end @ end) - ahead_cm ** 2)
    t = -b + math.sqrt(max(disc, 0.0))
    return float(end[0] + t * u[0]), float(end[1] + t * u[1])


def _runs(row: np.ndarray) -> List[Tuple[int, int]]:
    """Runs of True in a 1-D bool array -> [(start, end), ...], end inclusive."""
    if not row.any():
        return []
    padded = np.concatenate([[False], row, [False]]).astype(np.int8)
    d = np.diff(padded)
    starts, ends = np.flatnonzero(d == 1), np.flatnonzero(d == -1) - 1
    return list(zip(starts.tolist(), ends.tolist()))


@dataclass
class _Row:
    y: int
    left: Optional[float] = None
    right: Optional[float] = None
    dash: Optional[float] = None
    center: Optional[float] = None
    rule: Optional[Confidence] = None
    insane: bool = False
    blind: bool = False   # a missing edge is simply outside the camera's view
    cy: Optional[float] = None   # row of the center point when it is not this row (one-edge rows)
    left_age: int = 0            # rows in a row (up to this one) in which this edge was seen
    right_age: int = 0
    flipped: int = 0             # 1: the road is beyond the one edge line, 2: and this row is on a dash


def fit_degree(ys: np.ndarray, ppc: float, p: Params) -> int:
    """The center curve's degree: poly_degree, but a straight line when the points span
    less than poly_line_span_cm of road (a curve through a short piece bends at its ends),
    and never more than the distinct rows allow."""
    deg = min(p.poly_degree, len(np.unique(ys)) - 1)
    if p.poly_line_span_cm > 0 and (ys.max() - ys.min()) / ppc < p.poly_line_span_cm:
        deg = min(deg, 1)
    return deg


class LaneFinder:
    def __init__(self, params: Params, px_per_cm: float, bev_near_cm: float):
        self.p = params
        self.ppc = px_per_cm
        self.near_cm = bev_near_cm
        self.side_jumps_ok = False   # set by the driver: in a turn the road jumps in view for real
        self.reset()

    def reset(self) -> None:
        """Forget everything learned from earlier frames."""
        self.width_px: Optional[float] = None   # running road width
        self.prev_coeffs: Optional[np.ndarray] = None  # previous center curve x(row)...
        self.prev_ys: Optional[np.ndarray] = None      # ...and the rows of its points
        self.prev_cov: Optional[np.ndarray] = None     # ...and the covariance of its fit
        self.rejected_jumps = 0                 # jumps rejected in a row
        self.odd_widths = 0                     # width measurements ignored in a row
        self.edge_points: List[Tuple[int, str, float]] = []   # this frame's picked (row, side, x)
        self.line_cm: Optional[float] = None    # usual edge line thickness, learned in both-edge frames
        self.road_color: Optional[np.ndarray] = None   # the road's color (B, G, R), learned between both edges
        self.pursuit_cm: Optional[float] = None  # distance of the steering point (None: steer_lookahead_cm),
                                                 # set by the driver from the speed

    def seed(self, center_bev: np.ndarray) -> None:
        """Start the next frame's search from this center line ((N, 2) BEV pixels, (x, row)),
        in place of this frame's: the driver knows better. Each frame looks for the edges
        around the last center, so one edge read as the other side's stays so (run 193052,
        39.3-41.4 s: out of the right U-turn, 2 s with the road a whole width to the left
        while both edges and the dashes were in view). Fewer than two rows: nothing changes."""
        c = np.asarray(center_bev, float).reshape(-1, 2)
        if len(np.unique(c[:, 1])) < 2:
            return
        coeffs = np.polyfit(c[:, 1], c[:, 0], fit_degree(c[:, 1], self.ppc, self.p))
        pad = self.p.poly_degree + 1 - len(coeffs)
        self.prev_coeffs = np.concatenate([np.zeros(pad), coeffs]) if pad > 0 else coeffs
        self.prev_ys, self.prev_cov, self.rejected_jumps = c[:, 1], None, 0

    # --- helpers -------------------------------------------------------------

    def _edge_ok(self, thickness_cm: float, bev, valid, mask, surface, y: int, pos: float,
                 side: str) -> bool:
        """Is this edge point a line drawn on the sheet? (see driver/edge_check.py) Before
        the usual thickness is learned, every point is kept."""
        p = self.p
        if self.line_cm is None:
            return True
        if thickness_cm > p.edge_max_ratio * self.line_cm:
            return False
        if p.edge_check == "learned_far":
            return far_side_ok(bev, valid, mask, surface, y, pos, side, self.ppc, p.edge_far_side_cm,
                               p.line_diff_threshold / 2)
        return True

    def _learn_line(self, thick: List[float]) -> None:
        if thick:
            frame = float(np.median(thick))
            self.line_cm = frame if self.line_cm is None else                 self.line_cm + self.p.width_smoothing * (frame - self.line_cm)

    def _row_of(self, forward_cm: float, h: int) -> float:
        return h - (forward_cm - self.near_cm) * self.ppc

    def _forward_of(self, row: float, h: int) -> float:
        return self.near_cm + (h - row) / self.ppc

    def _prev_x(self, y: float) -> Optional[float]:
        return None if self.prev_coeffs is None else float(np.polyval(self.prev_coeffs, y))

    def _road_direction(self, y: float) -> float:
        """dx/drow of the road at row y (0 = straight up)."""
        if self.prev_coeffs is None:
            return 0.0
        return float(np.polyval(np.polyder(self.prev_coeffs), y))

    # --- step 2: dash-shaped blobs -------------------------------------------

    def _dash_shapes(self, mask: np.ndarray, width_px: float, valid: np.ndarray) -> np.ndarray:
        """Pixels of blobs that look like a dash: short, thin, along the road.
        A blob cut by the side of the camera's view may be longer than it looks
        (the visible piece of an edge line), so it is not taken for a dash."""
        p = self.p
        out = np.zeros_like(mask)
        side = valid & ~cv2.erode(valid.astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool)
        side[-3:] = False                                # the bottom row of the view is not a side
        n, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
        taken: list = []                                 # (center, axis) of the dashes along the road
        turned: list = []                                # dash-shaped blobs too far from the road's direction
        for i in range(1, n):
            x, y, w, h, area = stats[i]
            if area < 4:
                continue
            long_max = p.dash_max_len_frac * width_px
            if max(w, h) > 2 * long_max:  # cheap reject of big blobs (edges, outside areas)
                continue
            ys, xs = np.nonzero(labels[y:y + h, x:x + w] == i)
            pts = np.stack([xs + x, ys + y], axis=1).astype(np.float32)
            (_, _), (rw, rh), _ = cv2.minAreaRect(pts)
            long_side, short_side = max(rw, rh) + 1, min(rw, rh) + 1
            if not (p.dash_min_len_frac * width_px <= long_side <= long_max):
                continue
            if short_side > p.dash_max_thick_frac * width_px or long_side / short_side < p.dash_min_aspect:
                continue
            # direction of the blob's long axis vs the road direction
            cov = np.cov(pts.T)
            evals, evecs = np.linalg.eigh(cov)
            axis = evecs[:, np.argmax(evals)]            # (dx, dy)
            road = np.array([self._road_direction(y + h / 2), 1.0])
            cos = abs(axis @ road) / np.linalg.norm(road)
            along = math.degrees(math.acos(min(1.0, cos))) <= p.dash_max_angle_deg
            if not along and not p.dash_chain:
                continue
            blob = labels[y:y + h, x:x + w] == i
            if (blob & side[y:y + h, x:x + w]).any():
                continue
            if p.dash_gap_check and self._has_close_piece(labels, stats, i, x, y, w, h):
                continue
            if along:
                out[y:y + h, x:x + w] |= blob
                taken.append((pts.mean(axis=0), axis))
            else:
                turned.append((pts.mean(axis=0), axis, (x, y, w, h), blob))
        self._chain(out, taken, turned)
        return out

    def _chain(self, out: np.ndarray, taken: list, turned: list) -> None:
        """Take the turned blobs that continue a taken dash (end to end, turned a little),
        growing the chain from the dashes along the road into the turn."""
        p = self.p
        reach = p.dash_chain_cm * self.ppc
        limit = math.cos(math.radians(p.dash_chain_angle_deg))
        grew = True
        while grew and turned:
            grew = False
            for k, (c, axis, (x, y, w, h), blob) in enumerate(turned):
                for tc, taxis in taken:
                    d = c - tc
                    dist = float(np.hypot(*d))
                    if dist > reach or abs(float(axis @ taxis)) < limit:
                        continue
                    mean = axis + taxis if axis @ taxis > 0 else axis - taxis
                    if abs(float(d @ mean)) < limit * dist * float(np.linalg.norm(mean)):
                        continue                         # beside the dash, not after it
                    out[y:y + h, x:x + w] |= blob
                    taken.append((c, axis))
                    del turned[k]
                    grew = True
                    break
                if grew:
                    break

    @staticmethod
    def _across(rows: List[_Row], side: str, y: float, x: Optional[float] = None,
                fallback_slope: float = 0.0) -> float:
        """sqrt(1 + slope^2) of the edge on side near row y (slope = its x change per row,
        from the nearest rows that have it, plus (y, x) if given): how much longer a
        distance from that edge is along the image row than across the road. With fewer
        than 3 points the slope is fallback_slope (e.g. the road's direction last frame)."""
        pts = [(q.y, getattr(q, side)) for q in rows if getattr(q, side) is not None]
        if x is not None:
            pts.append((y, x))
        if len(pts) < 3:
            return math.hypot(1.0, fallback_slope)
        ey = np.array([a for a, _ in pts], float)
        ex = np.array([b for _, b in pts], float)
        near = np.argsort(np.abs(ey - y))[:5]
        if len(np.unique(ey[near])) < 2:
            return math.hypot(1.0, fallback_slope)
        return math.hypot(1.0, float(np.polyfit(ey[near], ex[near], 1)[0]))

    def _flip_one_edge(self, rows: List[_Row], dash_px: np.ndarray, W: float) -> None:
        """One edge line in view, and dashes half a road beyond it in more rows than on the
        side we took: the car crossed that line (deep in a tight turn), so the road is beyond
        it. The one-edge rows move there: onto the dash where a row has one, else half a road
        beyond the line."""
        p = self.p
        if not p.one_edge_dash_side:
            return
        band = p.center_band_frac * W
        far = {}
        for r in rows:
            if r.rule != Confidence.ONE_EDGE:
                continue
            edge, sign = (r.left, -1.0) if r.left is not None else (r.right, 1.0)
            want = edge + sign * W / 2 * self._across(rows, "left" if r.left is not None else "right", r.y)
            best = None
            for s, e in _runs(dash_px[r.y]):
                mid = (s + e) / 2
                if abs(mid - want) <= band and (best is None or abs(mid - want) < abs(best - want)):
                    best = mid
            if best is not None:
                far[r.y] = best
        near = sum(1 for r in rows if r.rule == Confidence.DASHES)
        if len(far) < p.one_edge_flip_rows or len(far) <= near:
            return
        for r in rows:
            if r.rule != Confidence.ONE_EDGE:
                continue
            edge, sign = (r.left, -1.0) if r.left is not None else (r.right, 1.0)
            r.center = far.get(r.y, edge + sign * W / 2)
            r.flipped = 2 if r.y in far else 1

    def _learn_road_color(self, rows: List[_Row], bev: np.ndarray, mask: np.ndarray) -> None:
        """The road's color: the median of the pixels between both edges that are not line
        (dashes, markings), moved toward this frame's by road_color_rate."""
        samples = []
        for r in rows:
            if r.left is None or r.right is None or r.right - r.left < 4:
                continue
            a, b = int(r.left) + 2, int(r.right) - 1
            keep = ~mask[r.y, a:b]
            samples.append(bev[r.y, a:b][keep])
        if not samples:
            return
        pix = np.concatenate(samples)
        if len(pix) < 20:
            return
        now = np.median(pix.reshape(-1, 3), axis=0).astype(np.float64)
        rate = self.p.road_color_rate
        self.road_color = now if self.road_color is None else (1 - rate) * self.road_color + rate * now

    def _color_side(self, rows: List[_Row], bev: np.ndarray, valid: np.ndarray, W: float) -> None:
        """One edge line in view: the side of it whose color is the road's is the road. A quarter
        of a road into each side of the line (along its normal, clear of the dashes), the side
        clearly closer (color_side_margin) to the learned road color votes; when the far side
        wins in at least one_edge_flip_rows rows, and in more rows than the near side, the line
        is the other edge: the one-edge rows move half a road beyond it, as _flip_one_edge does.
        A car at the mat's border sees the pink road on one side of a black line and the gray
        floor on the other; by the line's place in the view alone it took the wrong edge after
        a frame with no lines (2026-12-22 run 120538)."""
        if self.road_color is None:
            return
        h, w = valid.shape
        road = self.road_color

        def color_gap(x: float, y: float) -> Optional[float]:
            xi, yi = int(round(x)), int(round(y))
            if not (1 <= xi < w - 1 and 1 <= yi < h - 1) or not valid[yi - 1:yi + 2, xi - 1:xi + 2].all():
                return None
            patch = bev[yi - 1:yi + 2, xi - 1:xi + 2].reshape(-1, 3).astype(np.float64)
            return float(np.abs(np.median(patch, axis=0) - road).sum())

        near_votes = far_votes = 0
        for side, sign in (("left", 1.0), ("right", -1.0)):
            edge = [(q.y, getattr(q, side)) for q in rows if getattr(q, side) is not None]
            if len(edge) < 3:
                continue
            ey = np.array([y for y, _ in edge], float)
            ex = np.array([x for _, x in edge], float)
            for q in rows:
                x_edge = getattr(q, side)
                other = q.right if side == "left" else q.left
                if q.rule != Confidence.ONE_EDGE or x_edge is None or other is not None or q.flipped:
                    continue
                nearest = np.argsort(np.abs(ey - q.y))[:5]
                if len(np.unique(ey[nearest])) < 2:
                    continue
                slope = np.polyfit(ey[nearest], ex[nearest], 1)[0]
                forward = np.array([-slope, -1.0]) / math.hypot(slope, 1.0)
                right = np.array([-forward[1], forward[0]])
                into = sign * W / 4 * right                    # toward where we think the road is
                g_near = color_gap(x_edge + into[0], q.y + into[1])
                g_far = color_gap(x_edge - into[0], q.y - into[1])
                if g_near is None or g_far is None:
                    continue
                if g_far + self.p.color_side_margin < g_near:
                    far_votes += 1
                elif g_near + self.p.color_side_margin < g_far:
                    near_votes += 1
        if far_votes < self.p.one_edge_flip_rows or far_votes <= near_votes:
            return
        for r in rows:
            if r.rule != Confidence.ONE_EDGE or r.flipped:
                continue
            edge_x, sign = (r.left, -1.0) if r.left is not None else (r.right, 1.0)
            r.center, r.flipped = edge_x + sign * W / 2, 1

    def _has_close_piece(self, labels, stats, i: int, x: int, y: int, w: int, h: int) -> bool:
        """True if another blob at least dash_gap_piece_cm long lies within dash_gap_cm of blob i:
        then blob i is a piece of a solid line the camera sees broken, not a dash."""
        p = self.p
        g = max(1, round(p.dash_gap_cm * self.ppc))
        H, W = labels.shape
        y0, y1, x0, x1 = max(0, y - g), min(H, y + h + g), max(0, x - g), min(W, x + w + g)
        window = labels[y0:y1, x0:x1]
        blob = (window == i).astype(np.uint8)
        near = cv2.dilate(blob, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * g + 1, 2 * g + 1)))
        piece = p.dash_gap_piece_cm * self.ppc
        for j in np.unique(window[near.astype(bool)]):
            if j not in (0, i) and max(stats[j][2], stats[j][3]) >= piece:
                return True
        return False

    # --- step 3: edges -------------------------------------------------------

    @staticmethod
    def _pick_edge(runs, side: str, predicted: float, window: float, center: float):
        """Edge position (inner side of the line) for one side, or None.

        Returns (position, carried). `carried` means a marking merged with the
        edge line (e.g. a crossing bar); we keep the predicted position then.
        """
        best, best_dist = None, None
        for s, e in runs:
            inner = e if side == "left" else s
            if side == "left" and s > center or side == "right" and e < center:
                continue
            if s <= predicted <= e and abs(inner - predicted) > window:
                return predicted, True                   # merged with something wider
            dist = abs(inner - predicted)
            if dist <= window and (best_dist is None or dist < best_dist):
                best, best_dist = float(inner), dist
        return best, False

    def _startup_edge(self, runs, side: str, center: float, min_gap: float, max_gap: float):
        """Before the road width is known: innermost line on that side, within limits."""
        cands = []
        for s, e in runs:
            inner = e if side == "left" else s
            gap = center - inner if side == "left" else inner - center
            if min_gap <= gap <= max_gap:
                cands.append((gap, float(inner)))
        return min(cands)[1] if cands else None

    def _curvature(self, coeffs, lo_cm: float, hi_cm: float, h: int, w: int) -> float:
        """Curvature (1/cm, + = bends right) of the center curve from lo_cm to hi_cm ahead."""
        if hi_cm - lo_cm < 5.0:                          # too short to see a bend
            y = self._row_of(lo_cm, h)
            slope = np.polyval(np.polyder(coeffs), y)
            bend = np.polyval(np.polyder(coeffs, 2), y) * self.ppc
            return float(bend / (1 + slope ** 2) ** 1.5)
        pts = []
        for f in (lo_cm, (lo_cm + hi_cm) / 2, hi_cm):
            x_px = np.polyval(coeffs, self._row_of(f, h))
            pts.append(np.array([(x_px - w / 2) / self.ppc, f]))
        return _circle_curvature(*pts)

    def _curvature_sigma(self, coeffs, cov, lo_cm: float, hi_cm: float, h: int, w: int) -> float:
        """Standard error of _curvature from the fit's covariance (inf when there is none)."""
        if cov is None:
            return math.inf
        jac = np.zeros(len(coeffs))
        for i, c in enumerate(coeffs):
            step = 1e-6 * max(1.0, abs(c))
            up, down = np.array(coeffs, float), np.array(coeffs, float)
            up[i] += step
            down[i] -= step
            jac[i] = (self._curvature(up, lo_cm, hi_cm, h, w) - self._curvature(down, lo_cm, hi_cm, h, w)) / (2 * step)
        return float(math.sqrt(max(0.0, jac @ cov @ jac)))

    @staticmethod
    def _missing_edges_out_of_view(r: _Row, W: float, valid: np.ndarray) -> bool:
        """True if every edge this row did not find would be outside the view."""
        h, w = valid.shape
        missing = []
        if r.left is None:
            missing.append(r.center - W / 2)
        if r.right is None:
            missing.append(r.center + W / 2)
        if not missing:
            return False
        # an edge right at the border of the view is cut off, so it counts as out of view
        margin = max(3, int(round(0.1 * W)))
        for x in missing:
            lo, hi = int(round(x)) - margin, int(round(x)) + margin
            if lo >= 0 and hi < w and valid[r.y, lo] and valid[r.y, hi]:
                return False
        return True

    def _center_slope(self, rows: List[_Row]) -> float:
        """|dx/drow| of the center over the last ~5 cm of rows that had one
        (0 when there is too little to tell: a few noisy rows are not a turn)."""
        pts = [(q.y if q.cy is None else q.cy, q.center) for q in rows if q.center is not None][-8:]
        if len(pts) < 6 or abs(pts[0][0] - pts[-1][0]) < 5 * self.ppc:
            return 0.0
        ys = np.array([y for y, _ in pts], float)
        xs = np.array([x for _, x in pts], float)
        return float(abs(np.polyfit(ys, xs, 1)[0]))

    @staticmethod
    def _long_lines(mask: np.ndarray, min_len_px: float, min_span_px: float) -> np.ndarray:
        """Keep only blobs that reach far enough forward to be an edge line, or that
        are longer than the road is wide (the outer edge of a hairpin runs sideways).
        Chevrons, checkered squares and crossing bars are short."""
        n, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
        keep = np.zeros(n, bool)
        h, w = stats[1:, cv2.CC_STAT_HEIGHT], stats[1:, cv2.CC_STAT_WIDTH]
        keep[1:] = (h >= min_len_px) | (np.hypot(h, w) >= min_span_px)
        return keep[labels]

    @staticmethod
    def _normal_centers(rows: List[_Row], W: float, halves: Optional[dict] = None) -> None:
        """For rows whose center comes from one edge: move half the road width (or the
        dashes' distance from that edge, from halves) along the edge's normal (into the
        road) instead of sideways in the row. In a tight turn the edge is strongly tilted
        and "sideways" misses the real center."""
        halves = halves or {}
        for side, sign in (("left", 1.0), ("right", -1.0)):
            edge = [(q.y, getattr(q, side)) for q in rows if getattr(q, side) is not None]
            if len(edge) < 3:
                continue                                  # too short to know its direction
            ey = np.array([y for y, _ in edge], float)
            ex = np.array([x for _, x in edge], float)
            for q in rows:
                x_edge = getattr(q, side)
                other = q.right if side == "left" else q.left
                if q.rule != Confidence.ONE_EDGE or x_edge is None or other is not None or q.flipped == 2:
                    continue
                near = np.argsort(np.abs(ey - q.y))[:5]
                if len(np.unique(ey[near])) < 2:
                    continue
                slope = np.polyfit(ey[near], ex[near], 1)[0]          # x change per row
                forward = np.array([-slope, -1.0]) / math.hypot(slope, 1.0)   # rows go up = forward
                right = np.array([-forward[1], forward[0]])           # image x right, y down
                into = -sign if q.flipped else sign               # the road is beyond a crossed line
                half = W / 2 if q.flipped else halves.get(side, W / 2)
                cx, cy = np.array([x_edge, q.y]) + into * half * right
                q.center, q.cy = float(cx), float(cy)

    def _march(self, pts: np.ndarray, edge_px: np.ndarray, dash_px: np.ndarray, valid: np.ndarray,
               W: float) -> np.ndarray:
        """Follow the road on past the end of the row scan, along its own direction.

        Rows stop cutting across the road in a tight turn (the far part of a hairpin
        runs sideways), so from the last center points we step along the road and look
        for the edges and the dash across it, on the line through the step at a right
        angle to the road, until the steering distance is reached. Returns the extra
        center points (BEV px, (x, y))."""
        p = self.p
        if len(pts) < 4:
            return np.zeros((0, 2))
        d = pts[-1] - pts[-4]
        if np.linalg.norm(d) == 0 or abs(d[0]) < p.march_min_tilt * abs(d[1]):
            return np.zeros((0, 2))                       # still crossing the rows well
        d = d / np.linalg.norm(d)
        h, w = edge_px.shape
        half, win, band = W / 2, p.edge_window_frac * W, p.center_band_frac * W
        ts = np.arange(-int(half + win) - 1, int(half + win) + 2, dtype=float)
        max_turn = p.row_step_px / (0.5 * W)             # a road bends no tighter than half its width
        pos, out, misses, length = pts[-1].astype(float), [], 0, 0.0
        while length < p.march_max_cm * self.ppc:
            q = pos + p.row_step_px * d
            right = np.array([-d[1], d[0]])               # the road's right side
            xs = np.round(q[0] + ts * right[0]).astype(int)
            ys = np.round(q[1] + ts * right[1]).astype(int)
            inside = (xs >= 0) & (xs < w) & (ys >= 0) & (ys < h)
            if not inside.any() or not valid[ys[inside], xs[inside]].any():
                break                                     # out of the camera's view
            edge = np.zeros(len(ts), bool)
            dash = np.zeros(len(ts), bool)
            edge[inside] = edge_px[ys[inside], xs[inside]]
            dash[inside] = dash_px[ys[inside], xs[inside]]
            left = ts[edge & (np.abs(ts + half) <= win)]
            right_t = ts[edge & (np.abs(ts - half) <= win)]
            dashes = ts[dash & (np.abs(ts) <= band)]
            if len(left) and len(right_t):
                tc = (left.max() + right_t.min()) / 2
            elif len(dashes):
                tc = float(dashes.mean())
            elif len(left):
                tc = left.max() + half
            elif len(right_t):
                tc = right_t.min() - half
            else:
                misses += 1
                if misses > 1:
                    break
                pos, length = q, length + p.row_step_px
                continue
            misses = 0
            c = q + tc * right
            step = (c - pos) / np.linalg.norm(c - pos)
            turn = math.atan2(d[0] * step[1] - d[1] * step[0], d @ step)
            turn = max(-max_turn, min(max_turn, turn / 2))
            d = np.array([d[0] * math.cos(turn) - d[1] * math.sin(turn), d[0] * math.sin(turn) + d[1] * math.cos(turn)])
            pos, length = c, length + p.row_step_px
            out.append(c)
            lateral, forward = (c[0] - w / 2) / self.ppc, self._forward_of(c[1], h)
            if math.hypot(lateral, forward) >= p.steer_lookahead_cm:
                break                                     # far enough for the steering point
        return np.array(out).reshape(-1, 2)

    def _cut_at_jump(self, rows: List[_Row], W: float) -> None:
        """The center points form one smooth line. Walking out from the car, a sudden
        jump sideways means the scan switched to another line (another piece of road,
        the far side of a hairpin, ...): the points from there on are dropped. The
        points near the car are the ones to trust."""
        kept = 0
        prev = None
        for q in rows:
            if q.center is None:
                continue
            pt = np.array([q.center, q.y if q.cy is None else q.cy])
            if prev is not None and np.linalg.norm(pt - prev) > self.p.center_max_step_frac * W:
                if kept >= self.p.min_center_points:
                    for r in rows[rows.index(q):]:
                        r.center, r.rule, r.cy = None, None, None
                    return
            prev = pt
            kept += 1

    def _pair_shape(self, both: List[_Row], i: int):
        """(left slope, right slope) of the edges around both[i], from neighboring
        rows that also have both edges; None when there are too few of them."""
        near = both[max(0, i - 2):i + 3]
        if len(near) < 3 or near[0].y - near[-1].y > 2 * self.p.row_step_px * (len(near) - 1):
            return None
        ys = np.array([n.y for n in near], float)
        if len(np.unique(ys)) < 2:
            return None
        return (float(np.polyfit(ys, [n.left for n in near], 1)[0]),
                float(np.polyfit(ys, [n.right for n in near], 1)[0]))

    def _drop_false_pairs(self, rows: List[_Row], W: float) -> List[float]:
        """Two lines seen in a row are the two sides of the road only if they are about
        the road's width apart and run parallel.

        A row never cuts a road narrower than it is (in a turn it cuts it wider), so two
        lines much closer than the known width are pieces of a marking, like the start
        line's squares or a crossing's stripes: both are dropped. Their widths are
        returned so that a road that really became narrower is still learned (only a
        change that lasts is). Lines that are not parallel (both crossings of one curved
        line, or a line and the border of the sheet): the edge seen in fewer rows is
        dropped. Either way the row falls back to its dash or the remaining edge."""
        both = [q for q in rows if q.left is not None and q.right is not None]
        narrow = [q for q in both if q.right - q.left < self.p.pair_min_width_frac * W]
        narrow_widths = self._cross_widths(narrow)
        for q in narrow:
            q.left = q.right = None
            q.center, q.rule, q.insane = None, None, False
            if q.dash is not None:
                q.center, q.rule = q.dash, Confidence.DASHES
        both = [q for q in both if q.left is not None]
        bad = []
        for i, q in enumerate(both):
            shape = self._pair_shape(both, i)
            if shape is not None and abs(shape[0] - shape[1]) > self.p.pair_max_slope_diff:
                bad.append(q)
        for q in bad:
            if q.left_age >= q.right_age:
                q.right = None
                q.center, q.rule = q.left + W / 2, Confidence.ONE_EDGE
            else:
                q.left = None
                q.center, q.rule = q.right - W / 2, Confidence.ONE_EDGE
            q.insane = False
            if q.dash is not None:
                q.center, q.rule = q.dash, Confidence.DASHES
        return narrow_widths

    def _cross_widths(self, rows: List[_Row]) -> List[float]:
        """Road widths measured across the road (along the normal, not along the row)
        in rows where both edges were seen and run parallel. In a turn a row cuts the
        road at a slant, and two edges that are not parallel are not the two sides of
        one road (e.g. both crossings of one curved line), so neither is measured."""
        both = [q for q in rows if q.left is not None and q.right is not None]
        out = []
        for i, q in enumerate(both):
            shape = self._pair_shape(both, i)
            if shape is None or abs(shape[0] - shape[1]) > self.p.pair_max_slope_diff:
                continue                                  # direction unknown, or not parallel
            slope = (shape[0] + shape[1]) / 2
            width = (q.right - q.left) / math.hypot(1.0, slope)
            if width >= self.p.min_road_width_cm * self.ppc:
                out.append(width)                         # narrower: two pieces of a marking
        return out

    @staticmethod
    def _bridge_dash_gaps(rows: List[_Row], max_gap_px: float) -> None:
        """The dashed line is one line with gaps. Rows in a short gap between two
        accepted dashes (and without both edges) take the line's position there."""
        dash_rows = [i for i, q in enumerate(rows) if q.dash is not None]
        for a, b in zip(dash_rows, dash_rows[1:]):
            ya, yb = rows[a].y, rows[b].y
            if b - a < 2 or abs(ya - yb) > max_gap_px:
                continue
            xa, xb = rows[a].dash, rows[b].dash
            for q in rows[a + 1:b]:
                if q.rule == Confidence.BOTH_EDGES:
                    continue
                t = (ya - q.y) / (ya - yb)
                q.center, q.rule = xa + t * (xb - xa), Confidence.DASHES

    # --- main ----------------------------------------------------------------

    def find(self, bev: np.ndarray, valid: np.ndarray) -> LaneEstimate:
        """The lane in this bird's-eye view (and, with the corner switch, a sharp corner ahead)."""
        self._edge_px = None
        est = self._find(bev, valid)
        if not self.p.corner or self._edge_px is None:
            return est
        h, w = valid.shape
        c0 = w / 2 if est.target_cm is None else w / 2 + est.target_cm[0] * self.ppc
        W = self.width_px if self.width_px is not None else self.p.startup_width_frac_of_bev * w
        cm, side = self._corner(self._edge_px, valid, c0, W)
        return replace(est, corner_cm=cm, corner_side=side) if cm is not None else est

    def _corner(self, edge_px: np.ndarray, valid: np.ndarray, c0: float, W: float) -> Tuple[Optional[float], int]:
        """A line across the road ahead: rays straight ahead across the lane hit the edge
        lines at one straight line, near "across"; the road goes on to the side where
        that line goes on past the lane (and not to the other; see goes_on). Returns (forward cm
        from the lens, side), (cm, 0) for a line across with no clear side, (None, 0) for none."""
        p = self.p
        h, w = valid.shape
        y0, top = h - 1, max(0, int(self._row_of(p.corner_max_cm, h)))
        seen = edge_px & valid

        def hit(x: float) -> Optional[int]:
            x = int(round(x))
            if not 0 <= x < w:
                return None
            idx = np.flatnonzero(seen[top:y0 + 1, x][::-1])
            return None if len(idx) == 0 else y0 - int(idx[0])

        pts = [(x, hit(x)) for x in c0 + np.linspace(-0.4, 0.4, 9) * W]
        pts = np.array([(x, y) for x, y in pts if y is not None], float)
        if len(pts) < 6:
            return None, 0
        tol = 1.5 * self.ppc
        best = None                             # the line through two hits that most hits agree with
        for i in range(len(pts)):               # (hits on a side edge line do not pull it)
            for j in range(i + 1, len(pts)):
                (xa, ya), (xb, yb) = pts[i], pts[j]
                kk = (yb - ya) / (xb - xa)
                n = int(np.sum(np.abs(pts[:, 1] - (ya + kk * (pts[:, 0] - xa))) <= tol))
                if best is None or n > best[0]:
                    best = (n, kk, ya - kk * xa)
        _, k, c = best
        pts = pts[np.abs(pts[:, 1] - (k * pts[:, 0] + c)) <= tol]
        if len(pts) < 6:
            return None, 0
        k, c = np.polyfit(pts[:, 0], pts[:, 1], 1)
        if math.degrees(math.atan(abs(k))) > p.corner_max_angle_deg:
            return None, 0
        cm = self._forward_of(k * c0 + c, h)

        step = 0.1 * W
        TOWARD = -1.0                           # goes_on: the line comes toward the car on that side

        def goes_on(sign: float) -> float:
            """The share of the rays past the lane on that side that carry the line across on:
            each hit near the last one (a rounded corner's line bends, so not one straight
            line), out from the line's end. 0 where the line comes toward the car more than
            corner_side_toward_deg: there it is the edge of the road the car is on."""
            xs = [x for x in c0 + sign * np.linspace(0.6, 1.2, 7) * W if 0 <= round(x) < w]
            if not xs:
                return 0.0
            ex, ey = pts[int(np.argmax(sign * pts[:, 0]))]      # the line's end on that side
            lx, ly, on = ex, ey, 0
            for x in xs:
                y = hit(x)
                if y is None or abs(y - ly) > tol * abs(x - lx) / step:
                    break
                lx, ly, on = x, y, on + 1
            # rows grow toward the car: ly > ey = the line comes nearer out on this side
            if on and math.degrees(math.atan2(ly - ey, abs(lx - ex))) > p.corner_side_toward_deg:
                return TOWARD
            return on / len(xs)

        def closed(sign: float) -> bool:
            """The line across bends, at its end on that side, into an edge coming toward the
            car (the outer edge of a corner the other way): edge pixels in most rows from 1 to
            4 cm nearer than the line's end, within 0.3 W out from it."""
            ex, ey = pts[int(np.argmax(sign * pts[:, 0]))]
            xa, xb = sorted((int(round(ex)), int(round(ex + sign * 0.3 * W))))
            xa, xb = max(0, xa), min(w - 1, xb)
            ya, yb = int(round(ey + self.ppc)), min(h - 1, int(round(ey + 4 * self.ppc)))
            if xb <= xa or yb <= ya:
                return False
            return float(np.mean(seen[ya:yb + 1, xa:xb + 1].any(axis=1))) >= 0.6

        left, right = goes_on(-1.0), goes_on(1.0)
        side = -1 if left >= 0.6 and right <= 0.3 else 1 if right >= 0.6 and left <= 0.3 else 0
        if side == 0:                           # the line fades on the open side (far, blurred):
            for s, near, far in ((-1, right, left), (1, left, right)):   # the outer edge says it
                if 0 <= far <= 0.3 and near <= 0.3 and closed(-s) and not closed(s):
                    side = s
        return cm, side

    def _find(self, bev: np.ndarray, valid: np.ndarray) -> LaneEstimate:
        p = self.p
        h, w = valid.shape
        mask = line_mask(bev, valid, p)
        self.edge_points = []
        checking = p.edge_check != "none"
        if checking:
            surface = surface_color(bev, valid, p)
        thick: List[float] = []                 # this frame's kept edge line thicknesses

        known_width = self.width_px is not None
        width = self.width_px if known_width else p.startup_width_frac_of_bev * w
        dash_px = self._dash_shapes(mask, width, valid)
        edge_px = self._long_lines(mask & ~dash_px, p.edge_min_len_frac * width, p.edge_min_span_frac * width)
        self._edge_px = edge_px

        rows: List[_Row] = []
        center = self._prev_x(h - 1)
        center = w / 2 if center is None else center
        left = right = None
        carried = {"left": 0, "right": 0}
        seen = {"left": False, "right": False}
        frame_width = width if known_width else None
        startup_rows = h - h / 4
        steer_row = self._row_of(p.steer_lookahead_cm, h)
        # rows beyond the speed look-ahead are never used, so do not scan them
        top_row = max(0, int(self._row_of(p.speed_lookahead_cm + 5.0, h)))

        for y in range(h - 1, top_row - 1, -p.row_step_px):
            runs = _runs(edge_px[y])
            W = frame_width if frame_width is not None else width
            win = p.edge_window_frac * W
            r = _Row(y)

            for side in ("left", "right"):
                prev = left if side == "left" else right
                pos, was_carried = None, False
                if prev is not None:
                    # follow the edge from where it was in the row below
                    pos, was_carried = self._pick_edge(runs, side, prev, win, center)
                elif y >= startup_rows and not seen[side]:
                    # near the car, an edge not seen yet in this frame is searched wide:
                    # the road may be wider or narrower than we think (edges must be long
                    # lines, so markings on the road cannot be taken for them). Once an
                    # edge was followed and lost, it is not searched wide again, so a
                    # neighboring road's edge cannot take its place.
                    pos = self._startup_edge(runs, side, center, 0.05 * w, 0.5 * w)
                elif frame_width is not None:
                    # edge reappears: only where the road width says it should be
                    predicted = center - W / 2 if side == "left" else center + W / 2
                    pos, was_carried = self._pick_edge(runs, side, predicted, win, center)
                if was_carried:
                    carried[side] += 1
                    if carried[side] > 4:
                        pos = None
                else:
                    carried[side] = 0
                if pos is not None:
                    self.edge_points.append((y, side, pos))
                    if checking:
                        slope = 0.0 if prev is None else (pos - prev) / p.row_step_px
                        t = line_thickness_cm(mask, y, pos, side, slope, self.ppc)
                        if not self._edge_ok(t, bev, valid, mask, surface, y, pos, side):
                            pos = None
                        else:
                            thick.append(t)
                setattr(r, side, pos)
                seen[side] = seen[side] or pos is not None
                prev_age = (rows[-1].left_age if side == "left" else rows[-1].right_age) if rows else 0
                setattr(r, side + "_age", prev_age + 1 if pos is not None else 0)

            # In a sharp turn the inner edge folds back and rows stop cutting
            # across the road. If an edge we were following disappears while
            # the road is already strongly tilted, stop scanning.
            lost_edge = (left is not None and r.left is None) or (right is not None and r.right is None)
            if lost_edge and self._center_slope(rows) > 0.5:
                break
            left, right = r.left, r.right

            if r.left is not None and r.right is not None and frame_width is None:
                frame_width = r.right - r.left           # first width measured in this frame
                W = frame_width

            # where a dash may be in this row
            if r.left is not None and r.right is not None:
                band_c, band_half = (r.left + r.right) / 2, p.center_band_frac * W
            elif r.left is not None:           # half the road across it: farther along a slanted row
                band_c = r.left + W / 2 * self._across(rows[-5:], "left", y, r.left, self._road_direction(y))
                band_half = p.center_band_frac * W
            elif r.right is not None:
                band_c = r.right - W / 2 * self._across(rows[-5:], "right", y, r.right, self._road_direction(y))
                band_half = p.center_band_frac * W
            elif rows and any(q.center is not None for q in rows) or self.prev_coeffs is not None:
                prev_x = self._prev_x(y)
                band_c = center if prev_x is None else prev_x
                band_half = p.center_band_frac * W
            elif y >= startup_rows:
                band_c, band_half = w / 2, p.startup_band_frac_of_bev * w
            else:
                band_c, band_half = None, None
            if not known_width and frame_width is None and band_c is not None:
                band_half = max(band_half, p.startup_band_frac_of_bev * w)

            nearest_between = None                       # for the sanity check below
            if band_c is not None:
                best = None
                for s, e in _runs(dash_px[y]):
                    mid = (s + e) / 2
                    if abs(mid - band_c) <= band_half and (best is None or abs(mid - band_c) < abs(best - band_c)):
                        best = mid
                    if r.left is not None and r.right is not None and r.left < mid < r.right and (
                            nearest_between is None or abs(mid - band_c) < abs(nearest_between - band_c)):
                        nearest_between = mid
                r.dash = best

            # center by priority
            if r.left is not None and r.right is not None:
                r.center, r.rule = (r.left + r.right) / 2, Confidence.BOTH_EDGES
                # sanity: the dashed line between our edges should be near their middle;
                # if it is far off, we may be locked onto the wrong piece of road
                if nearest_between is not None and abs(r.center - nearest_between) > p.sanity_max_frac * W:
                    r.insane = True
            elif r.dash is not None:
                r.center, r.rule = r.dash, Confidence.DASHES
            elif r.left is not None:
                r.center, r.rule = r.left + W / 2, Confidence.ONE_EDGE
            elif r.right is not None:
                r.center, r.rule = r.right - W / 2, Confidence.ONE_EDGE
            if r.center is not None:
                center = r.center
                r.blind = self._missing_edges_out_of_view(r, W, valid)
            rows.append(r)

        self._flip_one_edge(rows, dash_px, frame_width if frame_width is not None else width)
        if p.one_edge_color_side:
            self._color_side(rows, bev, valid, frame_width if frame_width is not None else width)
        narrow_widths = self._drop_false_pairs(rows, self.width_px) if known_width else []
        self._bridge_dash_gaps(rows, (frame_width or width) * p.dash_max_len_frac)
        halves = self._dash_halves(rows, frame_width if frame_width is not None else width)
        self._use_halves(rows, halves)
        self._dashes_between(rows)
        self._normal_centers(rows, frame_width if frame_width is not None else width, halves)
        if known_width:
            self._cut_at_jump(rows, self.width_px)

        # road width: running estimate from rows where both edges were seen (narrow
        # pairs too: not used for the lane, but a road that became narrower is learned)
        widths = self._cross_widths(rows) + narrow_widths
        # a few rows are not enough to set the width or to change it (a marking joined to
        # an edge line can pass for a piece of road edge in a row or two)
        if widths and len(widths) >= p.min_center_points:
            measured = float(np.median(widths))
            odd = self.width_px is not None and abs(measured - self.width_px) > p.width_max_change_frac * self.width_px
            if self.width_px is None or (odd and self.odd_widths + 1 >= p.width_reset_frames):
                self.width_px, self.odd_widths = measured, 0      # first value, or a change that lasts
            elif odd:
                self.odd_widths += 1                                # one odd frame: ignore it
            else:
                self.odd_widths = 0
                self.width_px += p.width_smoothing * (measured - self.width_px)
        width_cm = None if self.width_px is None else self.width_px / self.ppc

        pts = [(q.y if q.cy is None else q.cy, q.center) for q in rows if q.center is not None]
        # the lane is "near" when it has center points up to near_window_cm ahead; the
        # confidence comes from those up to the steering point (or all near ones)
        near_row = self._row_of(max(p.near_window_cm, p.steer_lookahead_cm), h)
        near = [q for q in rows if q.center is not None and q.y >= near_row]
        steering = [q for q in near if q.y >= steer_row] or near
        if len(pts) < p.min_center_points or not steering:
            self.prev_coeffs = self.prev_cov = None
            return _lost(width_cm)

        ys = np.array([y for y, _ in pts], float)
        xs = np.array([x for _, x in pts], float)
        deg = fit_degree(ys, self.ppc, p)
        cov = None
        if len(ys) > deg + 2:                     # enough points for the fit's uncertainty
            try:
                coeffs, cov = np.polyfit(ys, xs, deg, cov=True)
                # neighbouring points are not independent (one dash moves as a whole): count
                # one sample per curve_sample_cm of road, not one per point
                samples = max(deg + 3.0, (ys.max() - ys.min()) / self.ppc / p.curve_sample_cm)
                cov = cov * max(1.0, len(ys) / samples)
            except (ValueError, np.linalg.LinAlgError):
                coeffs, cov = np.polyfit(ys, xs, deg), None
        else:
            coeffs = np.polyfit(ys, xs, deg)
        if len(coeffs) < p.poly_degree + 1:
            pad = p.poly_degree + 1 - len(coeffs)
            coeffs = np.concatenate([np.zeros(pad), coeffs])
            if cov is not None:
                cov = np.pad(cov, ((pad, 0), (pad, 0)))
        # the lane's direction from this frame's own points: a straight line through them,
        # before the smoothing and the jump filter below (they would hide a sudden turn of
        # the car); BEV x and y share one scale, and forward is up (y falls)
        heading = math.degrees(math.atan(-np.polyfit(ys, xs, 1)[0])) if len(np.unique(ys)) > 1 else None

        # rows whose missing edge is outside the camera's view do not vote:
        # not seeing what the camera cannot see is not a sign of trouble
        voters = ([q for q in steering if not q.blind] or [q for q in near if not q.blind]
                  or steering)                    # all blind up to the steering point: look a bit farther
        confidence = min(q.rule for q in voters)
        if any(q.insane for q in steering):
            confidence = max(Confidence.ONE_EDGE, Confidence(confidence - 1))

        if checking and confidence == Confidence.BOTH_EDGES:
            self._learn_line(thick)
        if p.one_edge_color_side and confidence == Confidence.BOTH_EDGES:
            self._learn_road_color(rows, bev, mask)

        # smooth over frames; a sharp jump is not followed (likely a wrong lock)
        if (p.one_edge_keep_side and not self.side_jumps_ok and self.prev_coeffs is not None
                and confidence == Confidence.ONE_EDGE and self.width_px):
            coeffs = keep_side(coeffs, self.prev_coeffs, steer_row, self.width_px)
        if self.prev_coeffs is not None:
            jump = abs(np.polyval(coeffs, steer_row) - np.polyval(self.prev_coeffs, steer_row))
            jump_limit = p.max_jump_frac * (self.width_px or width)
            if jump > jump_limit and self.rejected_jumps < p.max_rejected_frames:
                coeffs, ys, cov = self.prev_coeffs, self.prev_ys, self.prev_cov   # do not follow (yet)
                self.rejected_jumps += 1
                confidence = max(Confidence.ONE_EDGE, Confidence(confidence - 1))
            elif jump > jump_limit:
                self.rejected_jumps = 0                             # it stayed: believe the new lane
            else:
                self.rejected_jumps = 0
                coeffs = p.curve_smoothing * self.prev_coeffs + (1 - p.curve_smoothing) * coeffs

        self.prev_coeffs, self.prev_ys, self.prev_cov = coeffs, ys, cov
        extra = np.zeros((0, 2))
        reach = max(math.hypot((x - w / 2) / self.ppc, self._forward_of(y, h)) for y, x in pts)
        if known_width and reach < p.steer_lookahead_cm:  # the rows do not reach the steering point
            order = np.array([(x, y) for y, x in pts], float)
            extra = self._march(order, edge_px, dash_px, valid, self.width_px)
        return self._estimate(coeffs, ys, confidence, width_cm, h, w, extra, heading, cov)

    def _dash_halves(self, rows: List[_Row], W: float) -> dict:
        """Where the dashes and one edge are seen in the same row (at least dash_first_rows
        rows for that edge): the dashes' median distance from that edge (across the road), used for the rows
        that have only the edge instead of half the road width. {} when off or too few."""
        n = self.p.dash_first_rows
        if n <= 0:
            return {}
        halves = {}
        for side in ("left", "right"):
            other = "right" if side == "left" else "left"
            d = [abs(q.dash - getattr(q, side)) / self._across(rows, side, q.y) for q in rows
                 if q.rule == Confidence.DASHES and not q.flipped and q.dash is not None
                 and getattr(q, side) is not None and getattr(q, other) is None]
            if len(d) >= n:
                halves[side] = float(np.median(d))
        return halves

    def _dashes_between(self, rows: List[_Row]) -> None:
        """Both edges in view and the dashes between them in at least dash_first_rows rows:
        the center goes through the dashes (a hand-drawn line need not be in the middle).
        Every two-edge row moves by the dashes' median distance from the edges' middle, so
        the rows without a dash piece move too. Off when dash_first_rows is 0."""
        n = self.p.dash_first_rows
        if n <= 0:
            return
        both = [q for q in rows if q.rule == Confidence.BOTH_EDGES and not q.insane]
        d = [q.dash - q.center for q in both if q.dash is not None and q.left < q.dash < q.right]
        if len(d) < n:
            return
        shift = float(np.median(d))
        for q in both:
            q.center += shift

    def _use_halves(self, rows: List[_Row], halves: dict) -> None:
        """One-edge rows (not moved across a crossed line): edge + the dashes' distance."""
        for q in rows:
            if q.rule != Confidence.ONE_EDGE or q.flipped:
                continue
            if q.left is not None and "left" in halves:
                q.center = q.left + halves["left"]
            elif q.right is not None and "right" in halves:
                q.center = q.right - halves["right"]

    def _to_cm(self, pts: np.ndarray, h: int, w: int) -> np.ndarray:
        """BEV px (x, y) -> (lateral cm, forward cm from the camera)."""
        return np.stack([(pts[:, 0] - w / 2) / self.ppc, self.near_cm + (h - pts[:, 1]) / self.ppc], axis=1)

    def _target(self, coeffs, ys, h, w, extra) -> Tuple[float, float]:
        """The steering point: walking the center curve outward from the car, the first
        point at least steer_lookahead_cm away from the camera (pure pursuit). If the
        curve we have data for is shorter, its farthest point (with steer_fixed it goes on
        straight to that distance instead: extend_to)."""
        rows = np.arange(ys.max(), ys.min() - 1, -1.0)
        curve = np.stack([np.polyval(coeffs, rows), rows], axis=1)
        cm = self._to_cm(np.vstack([curve, extra]), h, w)
        dist = np.hypot(cm[:, 0], cm[:, 1])
        ahead = self.p.steer_lookahead_cm if self.pursuit_cm is None else self.pursuit_cm
        if self.p.steer_fixed:
            return extend_to(cm, ahead)
        far_enough = np.flatnonzero(dist >= ahead)
        k = int(far_enough[0]) if len(far_enough) else int(np.argmax(dist))
        return float(cm[k, 0]), float(cm[k, 1])

    def _estimate(self, coeffs, ys, confidence, width_cm, h, w, extra=None,
                  heading: Optional[float] = None, cov: Optional[np.ndarray] = None) -> LaneEstimate:
        p = self.p
        top = ys.min()                                    # farthest row with a point
        far_cm = self._forward_of(top, h)
        steer_cm = min(p.steer_lookahead_cm, far_cm)
        steer_y = self._row_of(steer_cm, h)
        x = float(np.polyval(coeffs, steer_y))

        # curvature ahead (1/cm): the circle through three points of the center
        # curve, from the steering point to the speed look-ahead
        hi_cm = max(steer_cm, min(p.speed_lookahead_cm, far_cm))
        signed = self._curvature(coeffs, steer_cm, hi_cm, h, w)
        sigma = self._curvature_sigma(coeffs, cov, steer_cm, hi_cm, h, w)
        raw = abs(signed)
        # only the bend larger than the fit's uncertainty counts (wobble of hand-drawn dashes)
        curvature = max(0.0, raw - p.curve_sure_sigmas * sigma) if p.curve_sure_sigmas > 0 else raw
        extra = np.zeros((0, 2)) if extra is None else extra
        if len(extra) >= 3:                               # the road goes on sideways: a turn
            march = _circle_curvature(*self._to_cm(extra[[0, len(extra) // 2, -1]], h, w))
            if abs(march) > raw:
                signed = march
            raw = max(raw, abs(march))
            curvature = max(curvature, abs(march))

        sample = np.arange(ys.max(), top - 1, -self.p.row_step_px, dtype=float)
        center_bev = np.vstack([np.stack([np.polyval(coeffs, sample), sample], axis=1), extra])
        target = self._target(coeffs, ys, h, w, extra)
        center_cm = self._to_cm(center_bev, h, w)
        steps = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(center_cm, axis=0).T))])
        on_line = steps[int(np.argmin(np.hypot(*(center_cm - np.asarray(target)).T)))]
        far, side = far_point(center_cm, p.far_point_cm, p.far_dir_cm, on_line + p.far_min_gap_cm)
        return LaneEstimate(
            center_bev=center_bev,
            confidence=Confidence(confidence),
            center_offset=(x - w / 2) / (w / 2),
            target_cm=target,
            curvature=curvature,
            road_width_cm=width_cm,
            heading_deg=heading,
            curvature_raw=raw,
            curvature_sigma=sigma,
            bend=int(np.sign(signed)) if raw > 0 else 0,
            far_point_cm=far,
            far_side_cm=side,
        )
