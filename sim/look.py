"""
The shared look of the simulator window (sim/broadcast.py and sim/picker_view.py):
colours, fonts, the window size on scaled screens, and small drawing helpers for
smooth rounded shapes, soft shadows and mouse-hover animation.
"""

from __future__ import annotations

import os
import sys
from functools import lru_cache
from typing import Dict, Hashable, Optional, Tuple

os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import pygame  # noqa: E402

ASPHALT = (43, 49, 64)
PANEL = (35, 41, 55)
PANEL_2 = (58, 66, 84)
CURB = (216, 54, 58)
WHITE = (255, 255, 255)
LANE = (255, 210, 63)
MUTED = (201, 208, 221)
INK = (29, 34, 48)
FONTS = "segoeui,tahoma,dejavusans,arial"   # the first ones found that have Hebrew letters

BASE_SIZE = (1280, 720)
MIN_SIZE = (640, 360)
HOVER_S = 0.1          # seconds for a hover to fade fully in or out
SUPERSAMPLE = 4        # smooth shapes are drawn this many times larger, then scaled down
BUTTON_LIFT = 2        # how far (u) a button under the mouse rises
BUTTON_LIGHT = 0.3     # ... and how much brighter it gets (grey buttons)
BUTTON_LIGHT_DARK = 0.6   # ... (near-black buttons, where 30% would not show)
BUTTON_LIGHT_ON = 0.1  # ... (yellow buttons)


# --- window size ------------------------------------------------------------------------

def display_scale() -> float:
    """The screen's scale (2.0 at 200%). On Windows this also tells Windows that the
    program handles scaling itself, so the window is drawn at real pixels and not
    stretched. Must run before the window opens. 1.0 elsewhere or on any failure."""
    if sys.platform != "win32":
        return 1.0
    try:
        import ctypes
        try:
            ctypes.windll.shcore.SetProcessDpiAwareness(2)      # per monitor
        except (AttributeError, OSError):
            ctypes.windll.user32.SetProcessDPIAware()
        return max(1.0, ctypes.windll.user32.GetDpiForSystem() / 96)
    except Exception:                                          # an old Windows, no user32 call
        return 1.0


def window_size(base: Tuple[int, int], scale: float, screen: Tuple[int, int]) -> Tuple[int, int]:
    """base times scale, shrunk (keeping its shape) to fit 92% of the screen's width
    and 85% of its height, which leaves room for the title bar and the taskbar."""
    w, h = base[0] * scale, base[1] * scale
    fit = min(1.0, 0.92 * screen[0] / w, 0.85 * screen[1] / h)
    return round(w * fit), round(h * fit)


def stage_rect(size: Tuple[int, int]) -> pygame.Rect:
    """The largest 16:9 rectangle in the middle of a window of this size."""
    w, h = size
    if w * 9 > h * 16:
        sw, sh = round(h * 16 / 9), h
    else:
        sw, sh = w, round(w * 9 / 16)
    return pygame.Rect((w - sw) // 2, (h - sh) // 2, sw, sh)


# --- hover --------------------------------------------------------------------------------

class Hover:
    """A value from 0 to 1 per key: the key under the mouse rises to 1 in HOVER_S
    seconds, and every other key falls back to 0 at the same speed."""

    def __init__(self, duration: float = HOVER_S):
        self.duration = duration
        self._values: Dict[Hashable, float] = {}

    def update(self, target: Optional[Hashable], dt: float) -> None:
        step = dt / self.duration
        for key in list(self._values):
            if key != target:
                self._values[key] = max(0.0, self._values[key] - step)
                if self._values[key] == 0.0:
                    del self._values[key]
        if target is not None:
            self._values[target] = min(1.0, self._values.get(target, 0.0) + step)

    def value(self, key: Hashable) -> float:
        return self._values.get(key, 0.0)

    def any(self) -> float:
        return max(self._values.values(), default=0.0)

    def reset(self) -> None:
        self._values.clear()


# --- smooth shapes -------------------------------------------------------------------------

def brighten(rgb: Tuple[int, int, int], f: float) -> Tuple[int, int, int]:
    """The colour with each channel times (1 + f), at most 255."""
    return tuple(min(255, round(c * (1 + f))) for c in rgb)


@lru_cache(maxsize=256)
def smooth_round_rect(size: Tuple[int, int], radius: int, rgba: Tuple[int, ...]) -> pygame.Surface:
    """A rounded rectangle with smooth corners (a shared, cached surface: do not draw on it)."""
    w, h = max(1, size[0]), max(1, size[1])
    k = SUPERSAMPLE
    big = pygame.Surface((w * k, h * k), pygame.SRCALPHA)
    pygame.draw.rect(big, rgba, big.get_rect(), border_radius=radius * k)
    return pygame.transform.smoothscale(big, (w, h))


def round_rect(surface: pygame.Surface, rgba: Tuple[int, ...], rect: pygame.Rect, radius: int) -> None:
    """Draw a smooth rounded rectangle on the surface."""
    if rect.w > 0 and rect.h > 0:
        surface.blit(smooth_round_rect(rect.size, radius, tuple(rgba)), rect)


@lru_cache(maxsize=64)
def shadow(size: Tuple[int, int], radius: int, blur: int, alpha: int = 110) -> pygame.Surface:
    """A soft black shadow of a rounded rectangle, padded by blur pixels on every side
    (a shared, cached surface: blit it at the rect's corner minus (blur, blur))."""
    w, h = max(1, size[0]), max(1, size[1])
    mask = np.zeros((h + 2 * blur, w + 2 * blur), np.uint8)
    shape = pygame.Surface((w, h), pygame.SRCALPHA)
    pygame.draw.rect(shape, (0, 0, 0, 255), shape.get_rect(), border_radius=radius)
    mask[blur:blur + h, blur:blur + w] = pygame.surfarray.pixels_alpha(shape).T
    if blur > 0:
        k = blur * 2 + 1
        mask = cv2.GaussianBlur(mask, (k, k), blur / 2)
    out = pygame.Surface((w + 2 * blur, h + 2 * blur), pygame.SRCALPHA)
    out.fill((0, 0, 0, 0))
    pixels = pygame.surfarray.pixels_alpha(out)
    pixels[:] = (mask.T.astype(np.uint16) * alpha // 255).astype(np.uint8)
    del pixels                                     # unlock the surface
    return out


@lru_cache(maxsize=256)
def _tint_layer(size: Tuple[int, int], radius: int, level: int, add: bool) -> pygame.Surface:
    """level inside the rounded rect, 0 (add) or 255 (multiply) outside, blended at the
    corners. Made from one smooth white mask per size, so an animation stays cheap."""
    layer = pygame.Surface(size)
    layer.fill((0, 0, 0))
    layer.blit(smooth_round_rect(size, radius, (255, 255, 255, 255)), (0, 0))    # 255 in, 0 out
    if add:
        layer.fill((level,) * 3, special_flags=pygame.BLEND_RGB_MULT)          # level in, 0 out
    else:
        layer.fill((255 - level,) * 3, special_flags=pygame.BLEND_RGB_MULT)    # 255 - level in, 0 out
        white = pygame.Surface(size)
        white.fill((255, 255, 255))
        white.blit(layer, (0, 0), special_flags=pygame.BLEND_RGB_SUB)           # level in, 255 out
        layer = white
    return layer


def tint(surface: pygame.Surface, rect: pygame.Rect, radius: int, amount: float) -> None:
    """Make the rounded rect on the surface brighter or darker: every pixel times
    1 + amount (like CSS brightness), so a dark panel stays dark and a picture lights up.
    Pixels outside its corners do not change."""
    shown = rect.clip(surface.get_rect())
    if shown.w <= 0 or shown.h <= 0 or abs(amount) < 1 / 128:
        return
    offset = (rect.left - shown.left, rect.top - shown.top)
    if amount > 0:
        # the pixels times amount (zero outside the corners), added back on top
        level = min(255, round(amount * 256 / 2) * 2)
        extra = surface.subsurface(shown).copy()
        extra.blit(_tint_layer(rect.size, radius, level, True), offset, special_flags=pygame.BLEND_RGB_MULT)
        surface.blit(extra, shown, special_flags=pygame.BLEND_RGB_ADD)
    else:
        level = max(0, min(255, round((1 + amount) * 256 / 2) * 2))
        layer = _tint_layer(rect.size, radius, level, False)
        surface.blit(layer, shown, area=pygame.Rect(-offset[0], -offset[1], shown.w, shown.h),
                     special_flags=pygame.BLEND_RGB_MULT)
