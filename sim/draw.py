"""
Draw a track as a top-down picture of the floor (the "texture" the camera sees).

Three styles:
  white_paper   a hand-drawn track on a white sheet: marker lines that wobble a
                little and change thickness, uneven dashes, faint creases.
  pink_paper    the same on a light pink board; the real mat (track.surface "mat") in the
                pink and the black that the car's camera sees.
A track may have no dashed center line (track.center_line).
  dark_mat      the printed race mat: dark road, white lines, red/white curbs in
                turns, sand and grass around it, a checkered start line, chevrons
                and crossing stripes (markings the driver must not follow).

Around the sheet there is a floor (FLOORS: dark mat, tiles, light tiles, wood, light,
beige or grey wood, dark carpet, and the stone tiles the real mat lies on). Everything is in
cm; the picture has `ppc` pixels per cm.
"""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass
from typing import Optional, Tuple

import cv2
import numpy as np

from sim.generate import _curvature
from sim.track import Track

BORDER_CM = 60.0
SHIFT = 4                      # sub-pixel drawing: coordinates in 1/16 pixel
_ONE = 1 << SHIFT

ASPHALT = (64, 52, 45)         # BGR
SAND = (95, 165, 220)
GRASS = (70, 165, 95)
WHITE = (235, 235, 235)
CURB_RED = (50, 50, 205)
INKS = [(30, 30, 30), (150, 60, 20), (40, 40, 170), (40, 120, 40)]   # black, blue, red, green
PINK_RANGE = ((193, 230), (182, 220), (245, 255))   # BGR from the darker to the lighter pink
FLOORS = {"tiles": (182, 184, 186), "wood": (70, 110, 160), "dark_mat": (60, 50, 45),
          "light_wood": (112, 116, 112),     # the real floor as the car's camera sees it (2026-12-13)
          "beige_wood": (88, 102, 107),      # the same floor in warmer light (the camera's white balance)
          "grey_wood": (95, 98, 100), "dark_carpet": (45, 42, 40), "light_tiles": (215, 218, 220),
          "stone_tiles": (113, 121, 126)}    # the floor under the real mat, as the car's camera sees it: the
                                             # middle of its 18 drives of 2026-12-22 to 24...
MAT_RANGE = ((115, 146), (97, 125), (159, 198))   # ...and the mat itself: the middle half of them (B, G, R)
BOARD_WHITE = (190, 194, 193)       # the real white board, where that floor has 0.60-0.63 of its light (drive
                                    # 20261224_122836). Its lines are still darker than ours: 0.04-0.06 of its light
MAT_INK = (20, 20, 20)
# The joints between the stone tiles, with the mat as the ruler (phone video of 2026-12-24): every 60 cm each
# way, along the mat's sides, one of them at x = -14.3 and one at y = 2.3 cm on the sheet. In the car's view a
# joint is as dark as 0.15 cm of black (10-14 cm ahead), here more and there less: drawn 0.3 cm wide at about
# half the floor's light. Far ahead it breaks into pieces, like a dashed line (run 20261224_112719, 256.4 s)
JOINT_STEP_CM, JOINT_X_CM, JOINT_Y_CM, JOINT_CM = 60.0, -14.3, 2.3, 0.3
JOINT_LIGHT, JOINT_PIECE_CM = (0.3, 0.7), 1.5


@dataclass
class Texture:
    image: np.ndarray                  # BGR picture of the floor
    ppc: float                         # pixels per cm
    origin_cm: Tuple[float, float]     # world cm of pixel (0, 0)
    floor_bgr: Tuple[int, int, int]    # colour of the floor beyond the picture
    # for the lamps' reflections (sim/camera.py): the paper's colour (None: not a paper sheet) and
    # the sheet's size from world (0, 0) (None: unknown, the whole floor)
    sheet_bgr: Optional[Tuple[int, int, int]] = None
    sheet_cm: Optional[Tuple[float, float]] = None

    def world_to_px(self, xy: np.ndarray) -> np.ndarray:
        """World cm (..., 2) -> picture pixel (column, row)."""
        return (np.asarray(xy, float) - np.array(self.origin_cm)) * self.ppc


class _Pen:
    """Draws in world cm onto the texture picture."""

    def __init__(self, tex: Texture):
        self.tex = tex

    def _px(self, pts):
        return np.round(self.tex.world_to_px(pts) * _ONE).astype(np.int32)

    def line(self, a, b, color, width_cm):
        pa, pb = self._px(np.array([a, b]))
        thick = max(1, int(round(width_cm * self.tex.ppc)))
        cv2.line(self.tex.image, tuple(pa), tuple(pb), color, thick, cv2.LINE_AA, SHIFT)

    def polyline(self, pts, color, widths_cm):
        """A line through pts whose width can change from point to point."""
        widths_cm = np.broadcast_to(widths_cm, (len(pts),))
        for k in range(len(pts) - 1):
            self.line(pts[k], pts[k + 1], color, widths_cm[k])

    def poly(self, pts, color):
        cv2.fillPoly(self.tex.image, [self._px(pts)], color, cv2.LINE_AA, SHIFT)

    def rect(self, x0, y0, x1, y1, color):
        self.poly(np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], float), color)


def _closed(a: np.ndarray) -> np.ndarray:
    return np.vstack([a, a[:1]])


def _frame(track: Track):
    """Unit tangent and right-hand normal at every center-line point."""
    d = np.roll(track.points, -1, axis=0) - np.roll(track.points, 1, axis=0)
    tangent = d / np.linalg.norm(d, axis=1, keepdims=True)
    right = np.c_[-tangent[:, 1], tangent[:, 0]]
    return tangent, right


def _smooth_noise(s: np.ndarray, length: float, amplitude: float, rng) -> np.ndarray:
    """A gentle random wave along the lap, at most +-amplitude."""
    out = np.zeros_like(s)
    for _ in range(3):
        k = rng.integers(3, 25)
        out += np.sin(2 * math.pi * k * s / length + rng.uniform(0, 2 * math.pi))
    return amplitude * out / 3


def _dashes(track: Track, rng, length_cm=(4.0, 8.0), gap_cm=(4.0, 8.0)):
    """[(start index, end index), ...] of the dashes of the center line."""
    out, s = [], float(rng.uniform(0, gap_cm[1]))
    while s < track.length - gap_cm[0]:
        e = s + rng.uniform(*length_cm)
        i0, i1 = np.searchsorted(track.s, [s, min(e, track.length - 0.5)])
        if i1 > i0:
            out.append((int(i0), int(i1)))
        s = e + rng.uniform(*gap_cm)
    return out


def _floor(pen: _Pen, track: Track, rng) -> None:
    img, ppc = pen.tex.image, pen.tex.ppc
    img[:] = FLOORS[track.floor]
    h_cm, w_cm = img.shape[0] / ppc, img.shape[1] / ppc
    x0, y0 = pen.tex.origin_cm
    if track.floor == "tiles":
        for x in np.arange(x0, x0 + w_cm, 30.0):
            pen.line((x, y0), (x, y0 + h_cm), (150, 152, 154), 0.4)
        for y in np.arange(y0, y0 + h_cm, 30.0):
            pen.line((x0, y), (x0 + w_cm, y), (150, 152, 154), 0.4)
    elif track.floor == "wood":
        for y in np.arange(y0, y0 + h_cm, 12.0):
            pen.line((x0, y), (x0 + w_cm, y + rng.uniform(-2, 2)), (55, 90, 135), 0.3)
    elif track.floor in ("light_wood", "beige_wood", "grey_wood", "dark_carpet", "light_tiles", "stone_tiles"):
        _new_floor(pen, track.floor, np.random.default_rng(int(rng.integers(1 << 31))))


def _new_floor(pen: _Pen, floor: str, rng) -> None:
    """The floors added for #40; they use a generator of their own so that the older
    floors draw exactly as before."""
    img, ppc = pen.tex.image, pen.tex.ppc
    h_cm, w_cm = img.shape[0] / ppc, img.shape[1] / ppc
    x0, y0 = pen.tex.origin_cm
    base = np.array(FLOORS[floor], float)
    if floor in ("light_wood", "beige_wood", "grey_wood"):
        y = y0
        while y < y0 + h_cm:                                   # planks of uneven width
            pen.line((x0, y), (x0 + w_cm, y + rng.uniform(-1, 1)), tuple(int(v) for v in base - 30), 0.25)
            y += rng.uniform(10.0, 14.0)
        grain = cv2.resize(rng.normal(0, 1, (img.shape[0] // 8 + 1, img.shape[1] + 1)),
                           (img.shape[1], img.shape[0]))      # streaks along the planks
        noise = 9 * grain + rng.normal(0, 6, img.shape[:2])
    elif floor == "dark_carpet":
        noise = rng.normal(0, 8, img.shape[:2])
    elif floor == "stone_tiles":
        for x in np.arange(x0 + (JOINT_X_CM - x0) % JOINT_STEP_CM, x0 + w_cm, JOINT_STEP_CM):
            _joint(pen, (x, y0), (x, y0 + h_cm), base, rng)
        for y in np.arange(y0 + (JOINT_Y_CM - y0) % JOINT_STEP_CM, y0 + h_cm, JOINT_STEP_CM):
            _joint(pen, (x0, y), (x0 + w_cm, y), base, rng)
        clouds = cv2.resize(rng.normal(0, 1, (img.shape[0] // 64 + 2, img.shape[1] // 64 + 2)),
                            (img.shape[1], img.shape[0]), interpolation=cv2.INTER_CUBIC)
        noise = 4 * clouds + rng.normal(0, 4, img.shape[:2])
    else:                                                      # light tiles
        for x in np.arange(x0, x0 + w_cm, 30.0):
            pen.line((x, y0), (x, y0 + h_cm), (175, 178, 180), 0.4)
        for y in np.arange(y0, y0 + h_cm, 30.0):
            pen.line((x0, y), (x0 + w_cm, y), (175, 178, 180), 0.4)
        noise = rng.normal(0, 3, img.shape[:2])
    img[:] = np.clip(img.astype(float) + noise[:, :, None], 0, 255).astype(np.uint8)


def _joint(pen: _Pen, a, b, base: np.ndarray, rng) -> None:
    """A joint between two tiles from a to b, darker here and lighter there."""
    a, b = np.array(a, float), np.array(b, float)
    ends = np.linspace(0, 1, int(np.linalg.norm(b - a) / JOINT_PIECE_CM) + 1)
    for s, e in zip(ends[:-1], ends[1:]):
        pen.line(a + s * (b - a), a + e * (b - a), tuple(int(v) for v in base * rng.uniform(*JOINT_LIGHT)), JOINT_CM)


def _paper(pen: _Pen, track: Track, rng) -> None:
    w, h = track.sheet_cm
    if track.style == "pink_paper":
        light = rng.uniform(0, 1)
        colors = MAT_RANGE if track.surface == "mat" else PINK_RANGE
        paper = tuple(int(lo + light * (hi - lo)) for lo, hi in colors)
    else:
        tint = rng.uniform(-10, 4)
        paper = tuple(int(v + tint) for v in (BOARD_WHITE if track.surface == "mat" else (238, 240, 242)))
    pen.rect(0, 0, w, h, paper)
    pen.tex.sheet_bgr = paper
    for _ in range(int(rng.integers(1, 4))):               # faint creases
        a = np.array([rng.uniform(0, w), 0.0]); b = np.array([rng.uniform(0, w), h])
        if rng.random() < 0.5:
            a, b = np.array([0.0, rng.uniform(0, h)]), np.array([w, rng.uniform(0, h)])
        pen.line(a, b, tuple(int(v - 18) for v in paper), 0.15)

    ink = INKS[0] if rng.random() < 0.75 else INKS[int(rng.integers(1, len(INKS)))]
    if track.surface == "mat":
        ink = MAT_INK
    _, right = _frame(track)
    for side in (-1, 1):                                     # the two edge lines
        wobble = _smooth_noise(track.s, track.length, 0.3, rng)
        thick = track.line_cm * (1 + 0.3 * _smooth_noise(track.s, track.length, 1.0, rng))
        drawn = track.left_line if side < 0 else track.right_line
        if drawn is not None:                                # traced as it is drawn: no wobble of ours
            along = np.linspace(0, len(thick) - 1, len(drawn) + 1)
            pen.polyline(_closed(drawn), ink, np.interp(along, np.arange(len(thick)), thick))
            continue
        pts = track.points + right * (side * track.widths / 2 + wobble)[:, None]
        pen.polyline(_closed(pts), ink, np.append(thick, thick[0]))
    for bgr, polygon in track.marks:                         # what else is drawn on the sheet (a road sign)
        pen.poly(polygon, bgr)
    if not track.center_line:
        return
    if track.dashes is not None:
        for dash in track.dashes:
            pen.polyline(dash, ink, track.line_cm * rng.uniform(0.8, 1.2))
        return
    wobble = _smooth_noise(track.s, track.length, 0.3, rng)
    center = track.points + right * wobble[:, None]
    for i0, i1 in _dashes(track, rng):
        pen.polyline(center[i0:i1 + 1], ink, track.line_cm * rng.uniform(0.8, 1.2))


def _mat(pen: _Pen, track: Track, rng) -> None:
    w, h = track.sheet_cm
    floor = pen.tex.image.copy()
    pen.rect(0, 0, w, h, SAND)
    for _ in range(int(rng.integers(3, 8))):               # grass patches
        c = (rng.uniform(0, w), rng.uniform(0, h))
        r = rng.uniform(5, 15)
        a = np.linspace(0, 2 * math.pi, 24)
        pen.poly(np.c_[c[0] + r * np.cos(a), c[1] + r * 0.7 * np.sin(a)], GRASS)

    pts, widths = _closed(track.points), np.append(track.widths, track.widths[0])
    _, right = _frame(track)
    kappa = _curvature(track.points)
    d_in = track.points - np.roll(track.points, 3, axis=0)
    d_out = np.roll(track.points, -3, axis=0) - track.points
    turn = np.sign(d_in[:, 0] * d_out[:, 1] - d_in[:, 1] * d_out[:, 0])   # + = turning right
    curb_w = 3.0
    for i in range(len(track.points)):                     # curbs on the outside of turns
        if kappa[i] > 1 / 60:
            side = -turn[i] if turn[i] != 0 else 1       # outside = away from the turn centre
            off = side * (track.widths[i] / 2 + curb_w / 2)
            j = (i + 1) % len(track.points)
            colour = CURB_RED if int(track.s[i] // 4) % 2 else WHITE
            pen.line(track.points[i] + right[i] * off, track.points[j] + right[j] * off, colour, curb_w)
    pen.polyline(pts, ASPHALT, widths)                      # the road itself
    for side in (-1, 1):
        edge = track.points + right * (side * track.widths / 2)[:, None]
        pen.polyline(_closed(edge), WHITE, track.line_cm)
    for i0, i1 in _dashes(track, rng, (6.0, 6.0), (6.0, 6.0)):
        pen.polyline(track.points[i0:i1 + 1], WHITE, track.line_cm)

    _start_line(pen, track, right)
    straight = np.flatnonzero(kappa < 1 / 200)
    if len(straight):
        for i in rng.choice(straight, size=min(2, len(straight)), replace=False):
            _chevrons(pen, track, int(i), right)
        _crossing(pen, track, int(rng.choice(straight)), right)
    for _ in range(int(rng.integers(2, 5))):               # soft fold shading
        y = rng.uniform(0, h)
        r0, r1 = ((np.array([y - 4, y + 4]) - pen.tex.origin_cm[1]) * pen.tex.ppc).astype(int)
        r0, r1 = max(0, r0), min(pen.tex.image.shape[0], r1)
        pen.tex.image[r0:r1] = (pen.tex.image[r0:r1] * 0.93).astype(np.uint8)
    (c0, r0), (c1, r1) = np.round(pen.tex.world_to_px(np.array([[0.0, 0.0], [w, h]]))).astype(int)
    outside = np.ones(floor.shape[:2], bool)
    outside[r0:r1, c0:c1] = False
    pen.tex.image[outside] = floor[outside]                # nothing of the mat outside the mat


def _start_line(pen, track, right):
    p, r, half = track.points[0], right[0], track.widths[0] / 2
    tangent = np.array([r[1], -r[0]])
    size = track.widths[0] / 8
    for row in range(2):
        for k in range(8):
            if (k + row) % 2:
                continue
            a = p + r * (-half + k * size) + tangent * (row * size)
            quad = np.array([a, a + r * size, a + r * size + tangent * size, a + tangent * size])
            pen.poly(quad, WHITE)


def _chevrons(pen, track, i, right):
    tangent = np.array([right[i][1], -right[i][0]])
    w = track.widths[i]
    for k in range(2):
        tip = track.points[i] + tangent * (k * 5.0 + 4.0)
        base = track.points[i] + tangent * (k * 5.0)
        pen.line(base - right[i] * 0.25 * w, tip, WHITE, 1.2)
        pen.line(base + right[i] * 0.25 * w, tip, WHITE, 1.2)


def _crossing(pen, track, i, right):
    tangent = np.array([right[i][1], -right[i][0]])
    half = track.widths[i] / 2 * 0.9
    for k in range(3):
        c = track.points[i] + tangent * (k * 3.0)
        pen.line(c - right[i] * half, c + right[i] * half, WHITE, 1.5)


def render_texture(track: Track, ppc: float = 8.0, seed: int = 0) -> Texture:
    """The top-down picture of the track's floor (same seed = same picture)."""
    rng = np.random.default_rng(seed)
    w, h = track.sheet_cm
    size = (round((h + 2 * BORDER_CM) * ppc), round((w + 2 * BORDER_CM) * ppc), 3)
    tex = Texture(np.zeros(size, np.uint8), float(ppc), (-BORDER_CM, -BORDER_CM), FLOORS[track.floor],
                  sheet_cm=(w, h))
    pen = _Pen(tex)
    paper_floor = track.paper_floor or track.floor
    if paper_floor == track.floor:
        _floor(pen, track, rng)
    else:
        # A track put on another floor keeps the paper it has on its own floor: draw its own
        # floor out of sight first (the paper's random draws come after the floor's), then the
        # new floor from a generator of its own.
        own = copy.copy(track)
        own.floor = paper_floor
        _floor(_Pen(Texture(np.zeros_like(tex.image), tex.ppc, tex.origin_cm, FLOORS[paper_floor])), own, rng)
        _floor(pen, track, np.random.default_rng([seed, 1]))
    if track.style in ("white_paper", "pink_paper"):
        _paper(pen, track, rng)
    elif track.style == "dark_mat":
        _mat(pen, track, rng)
    else:
        raise ValueError(f"unknown track style {track.style!r}")
    return tex
