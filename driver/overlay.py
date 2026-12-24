"""Draw the lane center (yellow), the road the driver believes in, and the commands on a frame."""

from __future__ import annotations

from typing import Tuple, Union

import cv2
import numpy as np

from core.controls import overlay_text
from driver.driver import DriveResult
from driver.road_view import RoadView

YELLOW = (0, 255, 255)
GREEN = (80, 230, 80)
DOT = (58, 54, 216)         # the steering point: red, in a white ring
FAR_DOT = (220, 120, 30)    # the far point: blue, in a white ring
TIP_RING = (255, 0, 255)    # an island's tip ahead (a U-turn coming): a magenta ring
WHITE = (255, 255, 255)
ROAD = (200, 160, 90)          # the road band: a calm blue
ROAD_ALPHA_NEAR = 0.35         # the band fades from this near the car...
ROAD_ALPHA_FAR = 0.08          # ... to this at its far end
FADE_SLICES = 8
BORDER = (255, 255, 255)       # the borders
BORDER_SHADE = (40, 40, 40)    # a thin dark outline under them: they show on white paper too


def state_text(result: DriveResult) -> str:
    """What the driver sees: the lane's confidence; in a corner turn with turn_by_angle, also the
    angle turned so far."""
    text = result.confidence.name
    if result.turned_deg is not None:
        text += f"  turn {result.turned_deg:.0f} deg"
    return text


def _blend_band(out: np.ndarray, polys, alphas, color) -> None:
    """Tint the inside of each polygon with color at its alpha, in place: one alpha map over
    the band's bounding box and one blend in 8-bit (cheap at window size)."""
    h, w = out.shape[:2]
    pts = np.concatenate(polys)
    x0, y0 = np.maximum(pts.min(axis=0), 0)
    x1, y1 = np.minimum(pts.max(axis=0) + 1, (w, h))
    if x1 <= x0 or y1 <= y0:
        return
    alpha = np.zeros((y1 - y0, x1 - x0), np.uint8)
    for poly, a in zip(polys, alphas):
        cv2.fillPoly(alpha, [poly - (x0, y0)], int(round(255 * a)))
    roi = out[y0:y1, x0:x1]
    inv = cv2.bitwise_not(alpha)
    keep = cv2.multiply(roi, cv2.merge([inv, inv, inv]), scale=1 / 255)
    tint = cv2.merge([cv2.convertScaleAbs(alpha, alpha=c / 255) for c in color])
    cv2.add(keep, tint, dst=roi)


def draw_road(out: np.ndarray, view: RoadView, scale=1.0) -> None:
    """Draw the road view on out (in place): a see-through band between its borders in one
    color, fading toward its far end, and the borders."""
    n = len(view.left)
    if n < 2:
        return
    scale = np.broadcast_to(np.asarray(scale, float), (2,))
    thick = max(1, round(out.shape[0] / 240))
    left = np.round(view.left * scale).astype(np.int32)
    right = np.round(view.right * scale).astype(np.int32)
    cuts = np.unique(np.linspace(0, n - 1, min(FADE_SLICES, n - 1) + 1).round().astype(int))
    polys, alphas = [], []
    for i, (a, b) in enumerate(zip(cuts[:-1], cuts[1:])):
        alphas.append(ROAD_ALPHA_NEAR + (ROAD_ALPHA_FAR - ROAD_ALPHA_NEAR) * i / max(1, len(cuts) - 2))
        polys.append(np.concatenate([left[a:b + 1], right[a:b + 1][::-1]]))
    _blend_band(out, polys, alphas, ROAD)
    for border in (left, right):
        for color, t in ((BORDER_SHADE, thick + 2), (BORDER, thick)):
            cv2.polylines(out, [border.reshape(-1, 1, 2)], False, color, t, cv2.LINE_AA)


def draw_center(frame: np.ndarray, result: DriveResult,
                scale: Union[float, Tuple[float, float]] = 1.0) -> np.ndarray:
    """A copy of the frame with what draw_on draws."""
    return draw_on(frame.copy(), result, scale)


def draw_on(out: np.ndarray, result: DriveResult, scale: Union[float, Tuple[float, float]] = 1.0) -> np.ndarray:
    """Draws on the picture itself: the road the driver believes in (when it gives one), the lane
    center (yellow), the point the driver steers toward (a red dot in a white ring) and the
    far point that shows a turn ahead (a blue dot). scale is the picture's size over the size of the
    frame the driver saw, one number or (x, y) (the window scales the camera up first,
    then draws sharp lines)."""
    h = out.shape[0]
    scale = np.broadcast_to(np.asarray(scale, float), (2,))
    if result.road is not None:
        draw_road(out, result.road, scale)
    if len(result.center_image) >= 2:
        pts = np.round(np.asarray(result.center_image) * scale).astype(np.int32).reshape(-1, 1, 2)
        cv2.polylines(out, [pts], False, YELLOW, max(2, round(h / 120)), cv2.LINE_AA)
    if result.target_image is not None:
        center = tuple(int(round(v)) for v in np.asarray(result.target_image) * scale)
        r = max(3, round(h / 70))
        cv2.circle(out, center, r + max(1, round(h / 240)), WHITE, -1, cv2.LINE_AA)
        cv2.circle(out, center, r, DOT, -1, cv2.LINE_AA)
    if result.far_image is not None:                          # the far point: a blue dot
        center = tuple(int(round(v)) for v in np.asarray(result.far_image) * scale)
        r = max(3, round(h / 70))
        cv2.circle(out, center, r + max(1, round(h / 240)), WHITE, -1, cv2.LINE_AA)
        cv2.circle(out, center, r, FAR_DOT, -1, cv2.LINE_AA)
    if result.uturn_image is not None:                        # an island's tip ahead: a magenta ring
        center = tuple(int(round(v)) for v in np.asarray(result.uturn_image) * scale)
        cv2.circle(out, center, max(5, round(h / 40)), TIP_RING, max(2, round(h / 180)), cv2.LINE_AA)
    return out


def draw(frame: np.ndarray, result: DriveResult) -> np.ndarray:
    """A copy of the frame with the lane center and the Wheel / Speed text."""
    out = draw_center(frame, result)
    h, w = out.shape[:2]

    lines = list(overlay_text(result.command)) + [state_text(result)]
    scale = max(0.4, h / 700)
    thick = max(1, round(h / 400))
    line_h = int(32 * scale)
    for i, text in enumerate(lines):
        (tw, _), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)
        org = (w - tw - int(15 * scale), h - int(15 * scale) - (len(lines) - 1 - i) * line_h)
        cv2.putText(out, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thick + 2, cv2.LINE_AA)
        cv2.putText(out, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, GREEN, thick, cv2.LINE_AA)
    return out


def draw_debug(result: DriveResult) -> np.ndarray:
    """The bird's-eye view with the lane center, to help tuning."""
    out = result.bev.copy()
    if result.road_bev is not None:
        draw_road(out, result.road_bev)
    if len(result.lane.center_bev) >= 2:
        pts = np.round(result.lane.center_bev).astype(np.int32).reshape(-1, 1, 2)
        cv2.polylines(out, [pts], False, YELLOW, 2, cv2.LINE_AA)
    cv2.putText(out, state_text(result), (5, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, GREEN, 1, cv2.LINE_AA)
    return out
