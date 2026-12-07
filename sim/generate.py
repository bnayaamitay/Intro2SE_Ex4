"""
Random race tracks, hand-drawn style, on one A0 sheet.

Race tracks are expected to be drawn on A0 paper, and the real one is not known
in advance, so the driver is tuned on many random ones. The same seed always
gives the same track ("random:7" is always the same track).

check_track() says whether a track is drivable: it stays on the sheet, has no
turn tighter than the car can take, and never crosses or touches itself.
"""

from __future__ import annotations

import math
from typing import List, Tuple

import numpy as np

from sim.track import Track

A0_CM = (84.1, 118.9)
MIN_RADIUS_CM = 15.0   # the car turns in about 12 cm; A0 leaves no room for 20
SHEET_MARGIN_CM = 3.0
MAX_ATTEMPTS = 200


def _curvature(points: np.ndarray, k: int = 5) -> np.ndarray:
    """Curvature (1/cm) at each point, from the circle through points i-k, i, i+k."""
    a, b, c = np.roll(points, k, axis=0), points, np.roll(points, -k, axis=0)
    ab, bc, ca = (np.linalg.norm(b - a, axis=1), np.linalg.norm(c - b, axis=1),
                  np.linalg.norm(a - c, axis=1))
    cross = (b - a)[:, 0] * (c - a)[:, 1] - (b - a)[:, 1] * (c - a)[:, 0]
    return 2 * np.abs(cross) / np.maximum(ab * bc * ca, 1e-9)


def check_track(track: Track, min_radius_cm: float = MIN_RADIUS_CM, gap_cm: float = 6.0) -> List[str]:
    """Problems that make a track undrivable (empty list = fine)."""
    problems = []
    pts, half = track.points, track.widths / 2
    w, h = track.sheet_cm
    margin = half + SHEET_MARGIN_CM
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


def _stadium(sheet_cm, width_cm: float) -> np.ndarray:
    """Control points of a stadium (two half circles and two straights) filling the sheet."""
    w, h = sheet_cm
    inset = width_cm * 1.15 / 2 + SHEET_MARGIN_CM + 1.0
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


def _random_corners(sheet_cm, width_cm: float, rng: np.random.Generator) -> np.ndarray:
    """4-7 corners spread around the edge of the usable sheet area; about a third
    are pulled toward the middle, which makes S-bends and hairpins."""
    w, h = sheet_cm
    inset = width_cm * 1.15 / 2 + SHEET_MARGIN_CM
    x0, y0, x1, y1 = inset, inset, w - inset, h - inset
    bw, bh = x1 - x0, y1 - y0
    perimeter = 2 * (bw + bh)
    n = int(rng.integers(4, 8))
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
    pull = np.where(rng.random(n) < 0.35, rng.uniform(0.2, 0.6, n), 0.0)
    return verts + (np.array([w / 2, h / 2]) - verts) * pull[:, None]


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
                 track.sheet_cm, track.floor, track.line_cm)


def generate_track(seed: int, sheet_cm: Tuple[float, float] = A0_CM) -> Track:
    """A random drivable track on the sheet (the same seed gives the same track)."""
    rng = np.random.default_rng(seed)
    style = "white_paper" if rng.random() < 0.8 else "dark_mat"
    floor = str(rng.choice(["dark_mat", "tiles", "wood"]))
    line_cm = float(rng.uniform(0.6, 1.5))
    name = f"random:{seed}"

    def build(ctrl, width):
        t = Track.from_control_points(name, ctrl, width, style, sheet_cm, floor, line_cm)
        t.widths = _width_profile(t, width, rng)
        t.control_points = t.control_widths = None      # the seed, not the file, defines it
        return _start_on_straight(t)

    for _ in range(MAX_ATTEMPTS):
        width = float(rng.uniform(15.0, 30.0))
        corners = _random_corners(sheet_cm, width, rng)
        radii = rng.uniform(MIN_RADIUS_CM * 1.05, MIN_RADIUS_CM * 1.5, len(corners))
        if not _fits(corners, radii):
            continue
        track = build(_rounded_polygon(corners, radii), width)
        if not check_track(track):
            return track
    width = float(rng.uniform(15.0, 30.0))
    return build(_stadium(sheet_cm, width), width)
