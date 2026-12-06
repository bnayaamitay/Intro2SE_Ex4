"""
The drawn scene above the horizon: a race stadium on a sunny day, all around the
track (a 360-degree strip that turns with the car).

The driver only looks at the floor, so this is for the eye: sky and clouds, far
hills, grandstands with a crowd, floodlights, trees, flags and a fence of boards.
It moves a little: the clouds drift, the flags wave, and the crowd flickers.
"""

from __future__ import annotations

import math
from typing import List, Tuple

import cv2
import numpy as np

CLOUD_SPEED_PX_S = 6.0       # how fast the clouds drift
CROWD_PERIOD_S = 0.4         # the crowd changes this often
CROWD_VARIANTS = 3

# BGR
SKY_TOP = (226, 150, 70)
SKY_HORIZON = (245, 222, 186)
SUN = (215, 250, 255)
HILLS = ((196, 178, 150), (170, 160, 120))
STAND = (78, 72, 70)
STAND_SHADE = (60, 56, 54)
SEATS = (110, 100, 96)
ROOF = (58, 54, 205)
ROOF_EDGE = (235, 235, 235)
TREE = ((70, 140, 60), (52, 112, 46))
TRUNK = (40, 70, 100)
POLE = (120, 120, 125)
LIGHTS = (225, 245, 255)
FENCE = ((54, 54, 216), (240, 240, 240), (63, 210, 255), (64, 49, 43))
SHIRTS = ((60, 60, 220), (220, 160, 40), (40, 200, 240), (240, 240, 240), (160, 60, 160),
          (60, 170, 60), (30, 120, 250))
FLAG = ((54, 54, 216), (63, 210, 255), (240, 240, 240))


def _gradient(h: int, w: int, top, bottom) -> np.ndarray:
    t = np.linspace(0, 1, h, dtype=np.float32)[:, None, None]
    return (np.array(top, np.float32) * (1 - t) + np.array(bottom, np.float32) * t).repeat(w, axis=1)


class Stadium:
    """A drawn stadium scene, width x height pixels around 360 degrees.

    view(cols, t) gives the picture for the strip columns `cols` (in view, may wrap
    around) at time t seconds."""

    def __init__(self, width: int, height: int, seed: int = 7):
        self.w, self.h = width, height
        rng = np.random.default_rng(seed)
        sky = self._sky(rng)
        ground = np.zeros((height, width, 3), np.uint8)
        solid = np.zeros((height, width), np.uint8)           # 255 where something stands in front of the sky
        self._hills(ground, solid, rng)
        stands = self._stands(ground, solid, rng)
        self._trees(ground, solid, rng, stands)
        self._fence(ground, solid)
        self.flags = self._flag_poles(ground, solid, stands)
        mask = solid.astype(np.float32)[..., None] / 255
        static = (sky * (1 - mask) + ground.astype(np.float32) * mask).astype(np.uint8)
        self.bases: List[np.ndarray] = []
        for _ in range(CROWD_VARIANTS):
            img = static.copy()
            self._crowd(img, stands, rng)
            self.bases.append(img)
        self.sky_only = (1.0 - mask[..., 0]).astype(np.float32)   # clouds show only on the sky
        self.cloud_rgb, self.cloud_a = self._clouds(rng)

    # --- drawing, once -----------------------------------------------------------

    def _sky(self, rng) -> np.ndarray:
        h, w = self.h, self.w
        sky = _gradient(h, w, SKY_TOP, SKY_HORIZON)
        glow = np.zeros((h, w), np.float32)
        sun = (int(w * 0.18), int(h * 0.28))
        cv2.circle(glow, sun, int(h * 0.55), 1.0, -1)
        glow = cv2.GaussianBlur(glow, (0, 0), h * 0.25)[..., None]
        sky = sky * (1 - 0.35 * glow) + np.array(SUN, np.float32) * 0.35 * glow
        disc = np.zeros((h, w), np.float32)
        cv2.circle(disc, sun, max(6, int(h * 0.07)), 1.0, -1, cv2.LINE_AA)
        return sky * (1 - disc[..., None]) + np.array(SUN, np.float32) * disc[..., None]

    def _hills(self, img, solid, rng) -> None:
        h, w = self.h, self.w
        xs = np.arange(w)
        for color, base, amp in ((HILLS[0], 0.62, 0.10), (HILLS[1], 0.72, 0.07)):
            ph = rng.uniform(0, 2 * math.pi, 3)
            k = 2 * math.pi / w                               # whole numbers of waves: seamless at 360
            y = h * (base - amp * (np.sin(3 * k * xs + ph[0]) + 0.5 * np.sin(7 * k * xs + ph[1])
                                   + 0.25 * np.sin(17 * k * xs + ph[2])))
            pts = np.vstack([np.c_[xs, y], [[w - 1, h], [0, h]]]).astype(np.int32)
            cv2.fillPoly(img, [pts], color, lineType=cv2.LINE_AA)
            cv2.fillPoly(solid, [pts], 255, lineType=cv2.LINE_AA)

    def _stands(self, img, solid, rng) -> List[Tuple[int, int, int, int]]:
        """Three grandstands around the track; returns their seat areas."""
        h, w = self.h, self.w
        floor = h - int(h * 0.08)
        top = floor - int(h * 0.40)
        seats = []
        for k in range(3):
            x0 = int(w * (0.08 + k / 3)) + int(rng.uniform(-30, 30))
            x1 = x0 + int(w * 0.17)
            body = np.array([[x0, floor], [x0 + 18, top], [x1 - 18, top], [x1, floor]], np.int32)
            cv2.fillConvexPoly(img, body, STAND, lineType=cv2.LINE_AA)
            cv2.fillConvexPoly(solid, body, 255, lineType=cv2.LINE_AA)
            cv2.rectangle(img, (x1 - 40, top), (x1 - 18, floor), STAND_SHADE, -1)       # shaded end
            for y in range(top + 8, floor - 4, 7):                                          # seat rows
                cv2.line(img, (x0 + 20, y), (x1 - 22, y), SEATS, 1)
            # roof on posts
            r0, r1 = top - int(h * 0.12), top - int(h * 0.07)
            for xp in np.linspace(x0 + 24, x1 - 24, 5):
                cv2.line(img, (int(xp), r1), (int(xp), top + 4), STAND_SHADE, 2)
                cv2.line(solid, (int(xp), r1), (int(xp), top + 4), 255, 2)
            roof = np.array([[x0 - 6, r1], [x0 + 10, r0], [x1 - 10, r0], [x1 + 6, r1]], np.int32)
            cv2.fillConvexPoly(img, roof, ROOF, lineType=cv2.LINE_AA)
            cv2.fillConvexPoly(solid, roof, 255, lineType=cv2.LINE_AA)
            cv2.line(img, (x0 - 6, r1), (x1 + 6, r1), ROOF_EDGE, 2)
            seats.append((x0 + 22, top + 4, x1 - 24, floor - 6))
            # floodlight towers at both ends
            for xt in (x0 - 14, x1 + 14):
                tower_top = r0 - int(h * 0.16)
                cv2.line(img, (xt, floor), (xt, tower_top), POLE, 3)
                cv2.line(solid, (xt, floor), (xt, tower_top), 255, 3)
                panel = (xt - 12, tower_top - 10, 24, 12)
                cv2.rectangle(img, panel[:2], (panel[0] + panel[2], panel[1] + panel[3]), POLE, -1)
                cv2.rectangle(solid, panel[:2], (panel[0] + panel[2], panel[1] + panel[3]), 255, -1)
                for i in range(4):
                    cv2.circle(img, (panel[0] + 4 + i * 5, panel[1] + 6), 2, LIGHTS, -1)
        return seats

    def _trees(self, img, solid, rng, stands) -> None:
        h, w = self.h, self.w
        floor = h - int(h * 0.08)
        for x in np.arange(10, w, 34):
            x = int(x + rng.uniform(-10, 10))
            if any(x0 - 60 <= x <= x1 + 60 for x0, _, x1, _ in stands):
                continue                                                         # keep the stands clear
            r = int(rng.uniform(9, 16))
            cy = floor - int(h * 0.10) - r
            cv2.line(img, (x, floor), (x, cy), TRUNK, 3)
            for dx, dy, rr, col in ((0, 0, r, TREE[1]), (-r // 3, -r // 4, int(r * 0.75), TREE[0])):
                cv2.circle(img, (x + dx, cy + dy), rr, col, -1, cv2.LINE_AA)
                cv2.circle(solid, (x + dx, cy + dy), rr, 255, -1, cv2.LINE_AA)

    def _fence(self, img, solid) -> None:
        """A low fence of boards in the track colours, with a few words on them."""
        h, w = self.h, self.w
        y0 = h - int(h * 0.11)
        board = 90
        words = ("FPV RACE", "", "LAP", "", "GO", "")
        for k, x in enumerate(range(0, w, board)):
            color = FENCE[k % len(FENCE)]
            cv2.rectangle(img, (x, y0), (x + board - 2, h), color, -1)
            cv2.rectangle(solid, (x, y0), (x + board - 2, h), 255, -1)
            word = words[k % len(words)]
            if word:
                ink = (40, 40, 40) if color in (FENCE[1], FENCE[2]) else (250, 250, 250)
                size = cv2.getTextSize(word, cv2.FONT_HERSHEY_SIMPLEX, 0.38, 1)[0]
                org = (x + (board - size[0]) // 2, y0 + (h - y0 + size[1]) // 2)
                cv2.putText(img, word, org, cv2.FONT_HERSHEY_SIMPLEX, 0.38, ink, 1, cv2.LINE_AA)

    def _flag_poles(self, img, solid, stands) -> List[Tuple[int, int, int, Tuple[int, int, int]]]:
        """Flags on poles in the gaps between the stands."""
        h, w = self.h, self.w
        floor = h - int(h * 0.11)
        top = floor - int(h * 0.42)
        flags = []
        for x in range(0, w, w // 18):
            if any(x0 - 50 <= x <= x1 + 50 for x0, _, x1, _ in stands):
                continue
            cv2.line(img, (x, floor), (x, top), (215, 215, 215), 2)
            cv2.line(solid, (x, floor), (x, top), 255, 2)
            flags.append((x, top, len(flags), FLAG[len(flags) % len(FLAG)]))
        return flags

    def _crowd(self, img, seats, rng) -> None:
        for x0, y0, x1, y1 in seats:
            for y in range(y0 + 5, y1, 7):
                for x in range(x0 + int(rng.integers(0, 4)), x1, 6):
                    if rng.random() < 0.12:
                        continue                                                 # an empty seat
                    shirt = SHIRTS[int(rng.integers(len(SHIRTS)))]
                    cv2.rectangle(img, (x - 2, y - 1), (x + 2, y + 2), shirt, -1)
                    cv2.circle(img, (x, y - 3), 2, (150, 185, 225), -1)          # head

    def _clouds(self, rng) -> Tuple[np.ndarray, np.ndarray]:
        h, w = self.h, self.w
        alpha = np.zeros((h, w), np.float32)
        shade = np.zeros((h, w), np.float32)
        for _ in range(16):
            cx, cy = rng.uniform(0, w), rng.uniform(0.10, 0.45) * h
            for _ in range(7):
                c = (int(cx + rng.uniform(-45, 45)), int(cy + rng.uniform(-6, 6)))
                axes = (int(rng.uniform(18, 46)), int(rng.uniform(8, 15)))
                for dx in (-w, 0, w):                                            # seamless at 360
                    cv2.ellipse(alpha, (c[0] + dx, c[1]), axes, 0, 0, 360, 1.0, -1, cv2.LINE_AA)
                    cv2.ellipse(shade, (c[0] + dx, c[1] + axes[1] // 2), axes, 0, 0, 360, 1.0, -1, cv2.LINE_AA)
        alpha = np.clip(cv2.GaussianBlur(alpha, (0, 0), 3), 0, 1) * 0.92
        shade = cv2.GaussianBlur(shade, (0, 0), 6)
        rgb = np.full((h, w, 3), 252, np.float32) - 28 * np.clip(shade, 0, 1)[..., None] * np.array([1.0, 0.9, 0.7])
        return rgb.astype(np.uint8), alpha.astype(np.float32)

    # --- each frame -------------------------------------------------------------------

    def _take(self, arr: np.ndarray, start: int, n: int) -> np.ndarray:
        """Columns start .. start+n of a 360-degree strip, wrapping around."""
        start %= self.w
        if start + n <= self.w:
            return arr[:, start:start + n]
        return np.concatenate([arr[:, start:], arr[:, :start + n - self.w]], axis=1)

    def view(self, cols: np.ndarray, t: float) -> np.ndarray:
        """The scene for the strip columns `cols` (consecutive, may wrap around) at time
        t in seconds."""
        start, n = int(cols[0]), len(cols)
        base = self._take(self.bases[int(t / CROWD_PERIOD_S) % CROWD_VARIANTS], start, n)
        drift = start + int(t * CLOUD_SPEED_PX_S)
        a = np.ascontiguousarray(self._take(self.cloud_a, drift, n) * self._take(self.sky_only, start, n))
        out = cv2.blendLinear(np.ascontiguousarray(self._take(self.cloud_rgb, drift, n)),
                              np.ascontiguousarray(base), a, 1.0 - a)
        for x, top, k, color in self.flags:
            pos = (x - start) % self.w
            if pos >= n:
                continue
            wave = [math.sin(2 * math.pi * (t * 1.6 + k * 0.3) + i) * 3 for i in range(5)]
            length = 26
            pts = [(pos + i * length / 4, top + wave[i] * i / 4) for i in range(5)]
            poly = pts + [(px, py + 14) for px, py in reversed(pts)]
            cv2.fillPoly(out, [np.round(poly).astype(np.int32)], color, lineType=cv2.LINE_AA)
        return out
