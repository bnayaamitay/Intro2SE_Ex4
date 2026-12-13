"""Draw the lane center (yellow) and the commands on a frame."""

from __future__ import annotations

from typing import Tuple, Union

import cv2
import numpy as np

from core.controls import overlay_text
from driver.driver import DriveResult

YELLOW = (0, 255, 255)
GREEN = (80, 230, 80)
DOT = (58, 54, 216)         # the steering point: red, in a white ring
WHITE = (255, 255, 255)


def draw_center(frame: np.ndarray, result: DriveResult,
                scale: Union[float, Tuple[float, float]] = 1.0) -> np.ndarray:
    """A copy of the frame with the lane center (yellow) and the point the driver steers
    toward (a red dot in a white ring). scale is the frame's size over the size of the
    frame the driver saw, one number or (x, y) (the window scales the camera up first,
    then draws sharp lines)."""
    out = frame.copy()
    h = out.shape[0]
    scale = np.broadcast_to(np.asarray(scale, float), (2,))
    if len(result.center_image) >= 2:
        pts = np.round(np.asarray(result.center_image) * scale).astype(np.int32).reshape(-1, 1, 2)
        cv2.polylines(out, [pts], False, YELLOW, max(2, round(h / 120)), cv2.LINE_AA)
    if result.target_image is not None:
        center = tuple(int(round(v)) for v in np.asarray(result.target_image) * scale)
        r = max(3, round(h / 70))
        cv2.circle(out, center, r + max(1, round(h / 240)), WHITE, -1, cv2.LINE_AA)
        cv2.circle(out, center, r, DOT, -1, cv2.LINE_AA)
    return out


def draw(frame: np.ndarray, result: DriveResult) -> np.ndarray:
    """A copy of the frame with the lane center and the Wheel / Speed text."""
    out = draw_center(frame, result)
    h, w = out.shape[:2]

    lines = list(overlay_text(result.command)) + [result.confidence.name]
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
    if len(result.lane.center_bev) >= 2:
        pts = np.round(result.lane.center_bev).astype(np.int32).reshape(-1, 1, 2)
        cv2.polylines(out, [pts], False, YELLOW, 2, cv2.LINE_AA)
    cv2.putText(out, result.confidence.name, (5, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, GREEN, 1, cv2.LINE_AA)
    return out
