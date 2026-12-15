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
WHITE = (255, 255, 255)
ROAD_SEEN = (80, 200, 80)      # the road where this frame's lines support it: green
ROAD_MEMORY = (0, 160, 255)    # ... where it is carried from memory: orange
ROAD_ALPHA = 0.35
LEFT_POINT = (255, 140, 0)     # left edge points: blue
RIGHT_POINT = (200, 0, 200)    # right edge points: magenta
DASH_POINT = (255, 255, 0)     # dash points: cyan
POINT_COLORS = {"left": LEFT_POINT, "right": RIGHT_POINT, "dash": DASH_POINT}


def state_text(result: DriveResult) -> str:
    """What the driver is doing: the road view's state, else the lane's confidence."""
    return result.road.state if result.road is not None else result.confidence.name


def _runs(flags: np.ndarray):
    """(start, end, value) of the runs of equal values, end exclusive."""
    cuts = np.flatnonzero(np.diff(flags.astype(np.int8))) + 1
    edges = np.concatenate([[0], cuts, [len(flags)]])
    return [(int(a), int(b), bool(flags[a])) for a, b in zip(edges[:-1], edges[1:])]


def draw_road(out: np.ndarray, view: RoadView, scale=1.0) -> None:
    """Draw the road view on out (in place): a see-through band between its borders (green
    where seen, orange from memory), the borders, and the line points by type."""
    h = out.shape[0]
    scale = np.broadcast_to(np.asarray(scale, float), (2,))
    thick = max(1, round(h / 240))
    if len(view.left) >= 2:
        left = np.round(view.left * scale).astype(np.int32)
        right = np.round(view.right * scale).astype(np.int32)
        band = out.copy()
        for a, b, seen in _runs(view.seen):
            b = min(len(left), b + 1)                     # runs share their last sample: no gap
            if b - a < 2:
                continue
            color = ROAD_SEEN if seen else ROAD_MEMORY
            cv2.fillPoly(band, [np.concatenate([left[a:b], right[a:b][::-1]])], color, cv2.LINE_AA)
        cv2.addWeighted(band, ROAD_ALPHA, out, 1 - ROAD_ALPHA, 0, dst=out)
        for a, b, seen in _runs(view.seen):
            b = min(len(left), b + 1)
            color = ROAD_SEEN if seen else ROAD_MEMORY
            for border in (left, right):
                if b - a >= 2:
                    cv2.polylines(out, [border[a:b].reshape(-1, 1, 2)], False, color, thick, cv2.LINE_AA)
    r = max(1, round(h / 180))
    for name, pts in view.points.items():
        for x, y in np.round(np.asarray(pts).reshape(-1, 2) * scale).astype(int):
            cv2.circle(out, (int(x), int(y)), r, POINT_COLORS[name], -1, cv2.LINE_AA)


def draw_center(frame: np.ndarray, result: DriveResult,
                scale: Union[float, Tuple[float, float]] = 1.0) -> np.ndarray:
    """A copy of the frame with the road the driver believes in (when it gives one), the lane
    center (yellow) and the point the driver steers toward (a red dot in a white ring). scale is the frame's size over the size of the
    frame the driver saw, one number or (x, y) (the window scales the camera up first,
    then draws sharp lines)."""
    out = frame.copy()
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
