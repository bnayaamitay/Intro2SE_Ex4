"""Draw the lane center (yellow) and the commands on a frame."""

from __future__ import annotations

import cv2
import numpy as np

from core.controls import overlay_text
from driver.driver import DriveResult

YELLOW = (0, 255, 255)
GREEN = (80, 230, 80)


def draw_center(frame: np.ndarray, result: DriveResult) -> np.ndarray:
    """A copy of the frame with only the lane center (yellow)."""
    out = frame.copy()
    h = out.shape[0]
    if len(result.center_image) >= 2:
        pts = np.round(result.center_image).astype(np.int32).reshape(-1, 1, 2)
        cv2.polylines(out, [pts], False, YELLOW, max(2, round(h / 120)), cv2.LINE_AA)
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
