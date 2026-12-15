"""
Random race tracks, hand-drawn style.

Four kinds:
- "board": a hand-drawn board of 70 x 100 cm, light pink or white, with or without a
  dashed center line ("board:<n>"), shaped like the real boards: the road runs along the
  sheet edge and winds inward with dents (a C, an S, an E); 13-17 cm roads, turns down to
  9.5 cm, at real size.
- "narrow": a 70 x 100 cm board with 12-15 cm roads winding around a grid shape, turns
  down to 9.5 cm and the road 2 cm from the sheet edge, like the real pink mat
  ("narrow:<n>"); kept at real size, so some turns are tighter than the car can drive on
  the center line; on any floor.
- "a0": one A0 sheet. Race tracks are expected to be drawn on A0 paper, and the real
  one is not known in advance, so the driver is tuned on many random ones ("random:<n>").
  Shaped like the boards (along the edge, with dents), but every turn suits the car.
- "long": a large mat (3 x 4 m) with corners of every kind, for driving
  ("long:<n>"); each one has at least one hairpin and one S-bend.

The same seed always gives the same track ("random:7" is always the same track).

check_track() says whether a track is drivable: it stays on the sheet, has no
turn tighter than the car can take, and never crosses or touches itself.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Tuple

import numpy as np

from core import car_specs
from sim.track import Track

A0_CM = (84.1, 118.9)
LONG_CM = (300.0, 400.0)
BOARD_CM = (70.0, 100.0)     # once sized for the car
MIN_RADIUS_CM = 13.0   # the car turns in about 12 cm; the traced tracks have 13-14 cm turns
SHEET_MARGIN_CM = 3.0
SIZE_FOR_CAR = car_specs.TIGHTEST_TURN_CM / MIN_RADIUS_CM
PINK_SHARE = 0.5             # boards: share of light pink ones (the others are white)
CENTER_LINE_SHARE = 0.75     # boards: share with a dashed center line
# corner radii (center line, cm): tight, medium, wide
RADIUS_BANDS = ((13.5, 16.0), (18.0, 30.0), (35.0, 60.0))
# the keys of sim.draw.FLOORS (listed here: sim.draw imports this module)
ALL_FLOORS = ("tiles", "wood", "dark_mat", "light_wood", "beige_wood", "grey_wood", "dark_carpet",
              "light_tiles")


@dataclass(frozen=True)
class Kind:
    sheet_cm: Tuple[float, float]
    corners: Tuple[int, int]            # how many corners (inclusive)
    pull_share: float                   # share of corners pulled toward the middle
    pull: Tuple[float, float]           # how far (share of the way to the middle)
    radius_weights: Tuple[float, float, float]   # chance of a tight / medium / wide corner
    width_cm: Tuple[float, float]       # road width
    dark_share: float                   # share of tracks in the dark-mat style
    attempts: int
    varied: bool                        # must have a hairpin and an S-bend
    min_length_cm: float                # shorter loops are re-drawn (a small ring in the
                                        # middle of the sheet is no race track)
    radius_bands: Tuple[Tuple[float, float], ...] = RADIUS_BANDS   # tight / medium / wide (cm)
    margin_cm: float = SHEET_MARGIN_CM  # road edge to sheet edge, at least
    min_radius_cm: float = MIN_RADIUS_CM   # no turn tighter than this (before scaling)
    floors: Tuple[str, ...] = ("dark_mat", "tiles", "wood")
    scale_to_car: bool = True           # scaled so the tightest turn suits the car (generate_track)
    winding: bool = False               # corners from a grown grid shape (hairpins, S-bends)
    grid_cm: float = 45.0               # winding: grid cell; also how close two pieces of road come
    jitter_cm: float = 4.0              # winding: how far each corner moves off the grid
    gap_cm: float = 6.0                 # road edge to the nearest other piece of road, at least
    fill_sheet: bool = False            # winding: stretch the cells so the shape fills the sheet
    carve: bool = False                 # winding: start from the full grid and cut dents in from
                                        # its sides (the road keeps to the sheet edge, like the real
                                        # boards) instead of growing a shape from one cell
    keep_share: Tuple[float, float] = (0.55, 0.85)   # carve: share of the cells kept


# A0 and board: the outline of the full grid with dents cut in from the sides, like the
# real boards (2026-12-14 photos: a C, an S and an E along the sheet edge). The A0 cells
# are big enough for the car's tightest turn; the boards are kept at real size.
KINDS = {
    "a0": Kind(A0_CM, (0, 0), 0.0, (0.0, 0.0), (0.35, 0.45, 0.20), (15.0, 22.0), 0.2, 200, True, 160.0,
               winding=True, fill_sheet=True, carve=True, grid_cm=24.0, jitter_cm=1.5),
    "long": Kind(LONG_CM, (0, 0), 0.0, (0.0, 0.0), (0.30, 0.40, 0.30), (18.0, 26.0), 0.7, 400, True, 1200.0,
                 winding=True),
    "board": Kind(BOARD_CM, (0, 0), 0.0, (0.0, 0.0), (0.35, 0.45, 0.20), (13.0, 17.0), 0.0, 300, True, 150.0,
                  radius_bands=((9.5, 11.0), (12.0, 20.0), (25.0, 40.0)), margin_cm=2.0, min_radius_cm=9.5,
                  scale_to_car=False, winding=True, fill_sheet=True, carve=True, grid_cm=17.0, jitter_cm=1.5,
                  gap_cm=4.0),
    # narrow boards like the real pink mat: 12-15 cm roads, turns the car cannot take on the
    # center line, close to the sheet edge, at real size, on any floor
    # The outline of a grown grid shape (like the long tracks) on 20 cm cells stretched to
    # fill the sheet: its dents become hairpins of about 10 cm.
    "narrow": Kind(BOARD_CM, (0, 0), 0.0, (0.0, 0.0), (0.45, 0.40, 0.15), (12.0, 15.0), 0.0, 300, False,
                   150.0, radius_bands=((9.5, 12.0), (14.0, 25.0), (30.0, 45.0)), margin_cm=2.0,
                   min_radius_cm=9.5, floors=ALL_FLOORS, scale_to_car=False, winding=True, grid_cm=20.0,
                   jitter_cm=2.0, gap_cm=5.0, fill_sheet=True),
}
NAME_PREFIX = {"a0": "random", "long": "long", "board": "board", "narrow": "narrow"}
SEED_STREAM = {"a0": None, "long": 1, "board": 2, "narrow": 3}


def _curvature(points: np.ndarray, k: int = 5) -> np.ndarray:
    """Curvature (1/cm) at each point, from the circle through points i-k, i, i+k."""
    a, b, c = np.roll(points, k, axis=0), points, np.roll(points, -k, axis=0)
    ab, bc, ca = (np.linalg.norm(b - a, axis=1), np.linalg.norm(c - b, axis=1),
                  np.linalg.norm(a - c, axis=1))
    cross = (b - a)[:, 0] * (c - a)[:, 1] - (b - a)[:, 1] * (c - a)[:, 0]
    return 2 * np.abs(cross) / np.maximum(ab * bc * ca, 1e-9)


def check_track(track: Track, min_radius_cm: float = MIN_RADIUS_CM, gap_cm: float = 6.0,
                margin_cm: float = SHEET_MARGIN_CM) -> List[str]:
    """Problems that make a track undrivable (empty list = fine)."""
    problems = []
    pts, half = track.points, track.widths / 2
    w, h = track.sheet_cm
    margin = half + margin_cm
    if (np.any(pts[:, 0] - margin < 0) or np.any(pts[:, 0] + margin > w)
            or np.any(pts[:, 1] - margin < 0) or np.any(pts[:, 1] + margin > h)):
        problems.append("the road does not stay on the sheet")
    kappa = _curvature(pts)
    if kappa.max() > 1 / min_radius_cm:
        problems.append(f"a turn is tighter than {min_radius_cm:g} cm radius "
                        f"({1 / kappa.max():.1f} cm)")
    step = max(1, len(pts) // 300)
    p, s = pts[::step], track.s[::step]
    max_w = float(track.widths.max())
    dist = np.linalg.norm(p[:, None, :] - p[None, :, :], axis=2)
    along = np.abs(s[:, None] - s[None, :])
    along = np.minimum(along, track.length - along)
    far_along = along > math.pi * max_w
    if np.any(dist[far_along] < max_w + gap_cm):
        problems.append("two parts of the road cross or come too close")
    return problems


def _stadium(sheet_cm, width_cm: float, margin_cm: float = SHEET_MARGIN_CM) -> np.ndarray:
    """Control points of a stadium (two half circles and two straights) filling the sheet."""
    w, h = sheet_cm
    inset = width_cm * 1.15 / 2 + margin_cm + 1.0
    r = w / 2 - inset
    top, bottom = inset + r, h - inset - r
    pts = []
    for a in np.linspace(math.pi, 2 * math.pi, 12, endpoint=False):       # top half circle
        pts.append((w / 2 + r * math.cos(a), top + r * math.sin(a)))
    for y in np.linspace(top, bottom, 8, endpoint=False):                   # right straight
        pts.append((w / 2 + r, y))
    for a in np.linspace(0, math.pi, 12, endpoint=False):                  # bottom half circle
        pts.append((w / 2 + r * math.cos(a), bottom + r * math.sin(a)))
    for y in np.linspace(bottom, top, 8, endpoint=False):                   # left straight
        pts.append((w / 2 - r, y))
    return np.array(pts)


def _width_profile(track: Track, base: float, rng: np.random.Generator) -> np.ndarray:
    """Road width along the lap: base +- up to 15 %, changing smoothly."""
    phase = track.s / track.length * 2 * math.pi
    k1, k2 = rng.integers(1, 4, size=2)
    p1, p2 = rng.uniform(0, 2 * math.pi, size=2)
    return base * (1 + 0.075 * np.sin(k1 * phase + p1) + 0.075 * np.sin(k2 * phase + p2))


def _corner(verts: np.ndarray, i: int, radius: float):
    """Directions in and out of corner i, its signed turn angle, and how far the
    rounded corner starts before the vertex."""
    p0, p1, p2 = verts[i - 1], verts[i], verts[(i + 1) % len(verts)]
    u = (p1 - p0) / np.linalg.norm(p1 - p0)
    v = (p2 - p1) / np.linalg.norm(p2 - p1)
    turn = math.atan2(u[0] * v[1] - u[1] * v[0], float(u @ v))
    return u, v, turn, radius * math.tan(abs(turn) / 2)


def _fits(verts: np.ndarray, radii: np.ndarray, max_turn_deg: float = 170.0) -> bool:
    """True if every corner can be rounded with its radius (no hairpin past
    max_turn_deg, and neighbouring rounded corners do not overlap)."""
    n = len(verts)
    corners = [_corner(verts, i, radii[i]) for i in range(n)]
    if any(abs(c[2]) > math.radians(max_turn_deg) for c in corners):
        return False
    return all(corners[i][3] + corners[(i + 1) % n][3] <= np.linalg.norm(verts[(i + 1) % n] - verts[i])
               for i in range(n))


def _room(verts: np.ndarray) -> np.ndarray:
    """The largest radius each corner can have if it gets at most half of each side."""
    n = len(verts)
    out = np.empty(n)
    for i in range(n):
        _, _, turn, _ = _corner(verts, i, 1.0)
        sides = min(np.linalg.norm(verts[i] - verts[i - 1]), np.linalg.norm(verts[(i + 1) % n] - verts[i]))
        out[i] = 0.5 * sides / max(math.tan(abs(turn) / 2), 1e-6)
    return out


def _rounded_polygon(verts: np.ndarray, radii: np.ndarray, step_cm: float = 2.0) -> np.ndarray:
    """Points every ~step_cm along the polygon with each corner replaced by a circle
    arc of its radius, so no turn is tighter than the smallest radius."""
    n, pts = len(verts), []
    for i in range(n):
        u, v, turn, d = _corner(verts, i, radii[i])
        side = 1.0 if turn > 0 else -1.0
        start = verts[i] - u * d
        center = start + np.array([-u[1], u[0]]) * side * radii[i]
        a0 = math.atan2(start[1] - center[1], start[0] - center[0])
        for f in np.linspace(0, 1, max(2, int(abs(turn) * radii[i] / step_cm)), endpoint=False):
            a = a0 + side * abs(turn) * f
            pts.append(center + radii[i] * np.array([math.cos(a), math.sin(a)]))
        end = verts[i] + v * d
        nxt_u, _, _, nxt_d = _corner(verts, (i + 1) % n, radii[(i + 1) % n])
        nxt = verts[(i + 1) % n] - nxt_u * nxt_d
        for f in np.linspace(0, 1, max(1, int(np.linalg.norm(nxt - end) / step_cm)), endpoint=False):
            pts.append(end + (nxt - end) * f)
    return np.array(pts)


def _random_corners(kind: Kind, width_cm: float, rng: np.random.Generator) -> np.ndarray:
    """Corners spread around the edge of the usable sheet area; some are pulled toward
    the middle, which makes S-bends and hairpins."""
    sheet_cm = kind.sheet_cm
    w, h = sheet_cm
    inset = width_cm * 1.15 / 2 + kind.margin_cm
    x0, y0, x1, y1 = inset, inset, w - inset, h - inset
    bw, bh = x1 - x0, y1 - y0
    perimeter = 2 * (bw + bh)
    n = int(rng.integers(kind.corners[0], kind.corners[1] + 1))
    where = ((np.arange(n) + rng.uniform(-0.35, 0.35, n)) / n * perimeter + rng.uniform(0, perimeter)) % perimeter
    pts = []
    for q in where:                                  # walk around the rectangle edge
        if q < bw:
            pts.append((x0 + q, y0))
        elif q < bw + bh:
            pts.append((x1, y0 + q - bw))
        elif q < 2 * bw + bh:
            pts.append((x1 - (q - bw - bh), y1))
        else:
            pts.append((x0, y1 - (q - 2 * bw - bh)))
    verts = np.array(pts)
    pull = np.where(rng.random(n) < kind.pull_share, rng.uniform(*kind.pull, n), 0.0)
    return verts + (np.array([w / 2, h / 2]) - verts) * pull[:, None]


ARM_SHARE = 0.8          # share of growth steps that extend an arm of the shape


def _hole_free(cells: np.ndarray) -> bool:
    """True if every empty cell can reach the outside (the shape has no holes) and no two
    filled cells touch only at a corner (the outline would touch itself there)."""
    g = np.pad(cells, 1)
    a, b, c, d = g[:-1, :-1], g[:-1, 1:], g[1:, :-1], g[1:, 1:]
    if np.any((a & d & ~b & ~c) | (b & c & ~a & ~d)):
        return False
    seen = np.zeros_like(g)
    stack = [(0, 0)]
    seen[0, 0] = True
    while stack:
        i, j = stack.pop()
        for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            u, v = i + di, j + dj
            if 0 <= u < g.shape[0] and 0 <= v < g.shape[1] and not g[u, v] and not seen[u, v]:
                seen[u, v] = True
                stack.append((u, v))
    return bool(np.all(seen | g))


def _outline(cells: np.ndarray) -> np.ndarray:
    """The outline of a hole-free shape of grid cells, as grid points in order (corners only)."""
    edges = {}
    for i, j in zip(*np.nonzero(cells)):           # i = column (x), j = row (y)
        for a, b, (di, dj) in (((i, j), (i + 1, j), (0, -1)), ((i + 1, j), (i + 1, j + 1), (1, 0)),
                               ((i + 1, j + 1), (i, j + 1), (0, 1)), ((i, j + 1), (i, j), (-1, 0))):
            u, v = i + di, j + dj
            if not (0 <= u < cells.shape[0] and 0 <= v < cells.shape[1] and cells[u, v]):
                edges[a] = b
    start = next(iter(edges))
    loop, p = [start], edges[start]
    while p != start:
        loop.append(p)
        p = edges[p]
    pts = np.array(loop, float)
    prev, nxt = np.roll(pts, 1, axis=0), np.roll(pts, -1, axis=0)
    cross = (pts - prev)[:, 0] * (nxt - pts)[:, 1] - (pts - prev)[:, 1] * (nxt - pts)[:, 0]
    return pts[cross != 0]


def _connected(cells: np.ndarray) -> bool:
    """True if the filled cells form one piece (side by side, not only at a corner)."""
    filled = np.argwhere(cells)
    if len(filled) == 0:
        return False
    first = tuple(filled[0])
    seen, stack = {first}, [first]
    while stack:
        i, j = stack.pop()
        for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            u, v = i + di, j + dj
            if 0 <= u < cells.shape[0] and 0 <= v < cells.shape[1] and cells[u, v] and (u, v) not in seen:
                seen.add((u, v))
                stack.append((u, v))
    return len(seen) == len(filled)


def _carved_cells(nx: int, ny: int, keep_share: Tuple[float, float], rng: np.random.Generator) -> np.ndarray:
    """The full grid with dents cut in from its sides: cells on the edge of the shape are
    taken away one at a time while it stays one piece without holes and still reaches all
    four sides of the grid (the road touches every sheet edge, as on the real boards)."""
    cells = np.ones((nx, ny), bool)
    target = int(round(rng.uniform(*keep_share) * nx * ny))
    tries = 0
    while cells.sum() > target and tries < 200:
        tries += 1
        g = np.pad(cells, 1)
        around = g[:-2, 1:-1].astype(int) + g[2:, 1:-1] + g[1:-1, :-2] + g[1:-1, 2:]
        edge = np.argwhere(cells & (around < 4))
        u, v = edge[rng.integers(len(edge))]
        cells[u, v] = False
        sides = cells[0].any() and cells[-1].any() and cells[:, 0].any() and cells[:, -1].any()
        if not sides or not _connected(cells) or not _hole_free(cells):
            cells[u, v] = True
    return cells


def _winding_corners(kind: Kind, width_cm: float, rng: np.random.Generator) -> np.ndarray:
    """Corners of a long winding loop: the outline of a random shape grown from grid cells
    (dents and arms of the shape become hairpins and S-bends), each corner moved a little
    so not every turn is 90 degrees."""
    w, h = kind.sheet_cm
    cell, jitter = kind.grid_cm, kind.jitter_cm
    inset = width_cm * 1.15 / 2 + kind.margin_cm + jitter
    nx, ny = int((w - 2 * inset) // cell), int((h - 2 * inset) // cell)
    cx = cy = cell
    if kind.fill_sheet:                                  # the road runs close to every sheet edge
        cx, cy = (w - 2 * inset) / nx, (h - 2 * inset) / ny
    x0, y0 = (w - nx * cx) / 2, (h - ny * cy) / 2
    if kind.carve:
        grid = _outline(_carved_cells(nx, ny, kind.keep_share, rng))
        verts = np.c_[x0 + grid[:, 0] * cx, y0 + grid[:, 1] * cy]
        return verts + rng.uniform(-jitter, jitter, verts.shape)
    cells = np.zeros((nx, ny), bool)
    cells[rng.integers(nx), rng.integers(ny)] = True
    target = int(rng.uniform(0.5, 0.75) * nx * ny)
    tries = 0
    while cells.sum() < target and tries < 600:
        tries += 1
        g = np.pad(cells, 1)
        around = g[:-2, 1:-1].astype(int) + g[2:, 1:-1] + g[1:-1, :-2] + g[1:-1, 2:]
        tips = np.argwhere(~cells & (around == 1))      # growing here makes arms (long laps)
        sides = np.argwhere(~cells & (around >= 1))
        pool = tips if len(tips) and rng.random() < ARM_SHARE else sides
        u, v = pool[rng.integers(len(pool))]
        cells[u, v] = True
        if not _hole_free(cells):
            cells[u, v] = False
    grid = _outline(cells)
    verts = np.c_[x0 + grid[:, 0] * cx, y0 + grid[:, 1] * cy]
    return verts + rng.uniform(-jitter, jitter, verts.shape)


START_BEFORE_CM, START_AFTER_CM = 10.0, 15.0


def _turning(track: Track, s: float) -> float:
    """Largest heading change (rad) over START_BEFORE_CM before s and START_AFTER_CM after."""
    def change(a, b):
        return abs((track.pose_at(b)[2] - track.pose_at(a)[2] + math.pi) % (2 * math.pi) - math.pi)
    return max(change(s - START_BEFORE_CM, s), change(s, s + START_AFTER_CM))


def _start_on_straight(track: Track) -> Track:
    """The same track, with the start line where the road is straightest: as on a real
    track, the car starts on a straight, not at the entry of a turn."""
    start = int(np.argmin([_turning(track, s) for s in track.s]))
    return Track(track.name, np.roll(track.points, -start, axis=0), np.roll(track.widths, -start), track.style,
                 track.sheet_cm, track.floor, track.line_cm, center_line=track.center_line)


def _radii(kind: Kind, n: int, rng: np.random.Generator) -> np.ndarray:
    bands = rng.choice(len(kind.radius_bands), size=n, p=kind.radius_weights)
    return np.array([rng.uniform(*kind.radius_bands[b]) for b in bands])


def corner_turns(track: Track, straight_kappa: float = 1 / 80) -> List[Tuple[float, float, float]]:
    """The corners of a track in lap order: (signed turn in degrees, start s, end s).
    A corner is a run of points curving the same way by more than straight_kappa (1/cm)."""
    pts = track.points
    d = np.roll(pts, -1, axis=0) - pts
    heading = np.arctan2(d[:, 1], d[:, 0])
    dh = (np.roll(heading, -1) - heading + math.pi) % (2 * math.pi) - math.pi
    ds = np.linalg.norm(d, axis=1)
    kappa = np.convolve(np.r_[dh[-2:], dh, dh[:2]], np.ones(5) / 5, mode="valid") / np.maximum(ds, 1e-9)
    sign = np.where(kappa > straight_kappa, 1, np.where(kappa < -straight_kappa, -1, 0))
    if np.all(sign == sign[0]):
        return [(math.degrees(float(dh.sum())), 0.0, track.length)] if sign[0] else []
    first = int(np.flatnonzero(sign != np.roll(sign, 1))[0])    # start at a change, so no run wraps
    order = np.roll(np.arange(len(pts)), -first)
    out = []
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and sign[order[j + 1]] == sign[order[i]]:
            j += 1
        if sign[order[i]] != 0:
            idx = order[i:j + 1]
            out.append((math.degrees(float(dh[idx].sum())), float(track.s[idx[0]]), float(track.s[idx[-1]])))
        i = j + 1
    return out


def has_variety(track: Track) -> bool:
    """At least one hairpin (a corner turning 150 degrees or more) and one S-bend (two
    corners in a row turning opposite ways, 60 degrees or more each, less than 40 cm apart)."""
    corners = corner_turns(track)
    hairpin = any(abs(t) >= 150 for t, _, _ in corners)
    s_bend = False
    for (t1, _, e1), (t2, b2, _) in zip(corners, corners[1:] + corners[:1]):
        gap = (b2 - e1) % track.length
        if t1 * t2 < 0 and abs(t1) >= 60 and abs(t2) >= 60 and gap < 40:
            s_bend = True
    return hairpin and s_bend


def generate_track(seed: int, kind: str = "a0") -> Track:
    """A random drivable track (the same seed and kind give the same track).

    The sizes in this file were chosen for an earlier estimate of the car, whose
    tightest turn was a little under MIN_RADIUS_CM. The track is scaled so that
    MIN_RADIUS_CM becomes car_specs.TIGHTEST_TURN_CM."""
    track = generate_unscaled_track(seed, kind)
    return track.scaled(SIZE_FOR_CAR) if KINDS[kind].scale_to_car else track


def generate_unscaled_track(seed: int, kind: str = "a0") -> Track:
    """generate_track before scaling to the car."""
    k = KINDS[kind]
    rng = np.random.default_rng(seed if SEED_STREAM[kind] is None else [seed, SEED_STREAM[kind]])
    sheet_cm = k.sheet_cm
    style = "dark_mat" if rng.random() < k.dark_share else "white_paper"
    floor = str(rng.choice(list(k.floors)))
    line_cm = float(rng.uniform(0.6, 1.5))
    name = f"{NAME_PREFIX[kind]}:{seed}"
    center_line = True
    if kind in ("board", "narrow"):         # drawn only for boards: the other kinds stay as they were
        style = "pink_paper" if rng.random() < PINK_SHARE else "white_paper"
        center_line = bool(rng.random() < CENTER_LINE_SHARE)

    def build(ctrl, width):
        t = Track.from_control_points(name, ctrl, width, style, sheet_cm, floor, line_cm)
        t.center_line = center_line
        t.widths = _width_profile(t, width, rng)
        t.control_points = t.control_widths = None      # the seed, not the file, defines it
        return t

    for _ in range(k.attempts):
        width = float(rng.uniform(*k.width_cm))
        corners = _winding_corners(k, width, rng) if k.winding else _random_corners(k, width, rng)
        radii = _radii(k, len(corners), rng)
        if k.winding:
            radii = np.minimum(radii, _room(corners))
            if radii.min() < k.radius_bands[0][0]:
                continue
        if not _fits(corners, radii):
            continue
        track = build(_rounded_polygon(corners, radii), width)
        if track.length < k.min_length_cm:
            continue
        if (not check_track(track, k.min_radius_cm, k.gap_cm, k.margin_cm)
                and (not k.varied or has_variety(track))):
            return _start_on_straight(track)
    width = float(rng.uniform(*k.width_cm))
    return _start_on_straight(build(_stadium(sheet_cm, width, k.margin_cm), width))
