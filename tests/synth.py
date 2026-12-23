"""
Synthetic road scenes for tests, drawn directly in the bird's-eye view (BEV).

Coordinates: lateral cm (+ = right) and forward cm from the camera's ground
point, converted with the same convention as driver.birdseye:
    x_px = W/2 + lateral_cm * ppc,  row = H - (forward_cm - bev_near_cm) * ppc
"""

from __future__ import annotations

import cv2
import numpy as np

STYLES = {
    #        surface          line             outside the road
    "dark": ((60, 50, 45), (235, 235, 235), (90, 140, 200)),
    "white": ((235, 235, 235), (20, 20, 20), (60, 50, 45)),
}
YELLOW = (0, 220, 255)


def _as_func(value):
    return value if callable(value) else (lambda f, v=value: v)


class _Canvas:
    def __init__(self, params):
        self.ppc = params.bev_px_per_cm
        self.near = params.bev_near_cm
        self.w = round(params.bev_width_cm * self.ppc)
        self.h = round(params.bev_length_cm * self.ppc)

    def px(self, lateral_cm, forward_cm):
        return (self.w / 2 + lateral_cm * self.ppc, self.h - (forward_cm - self.near) * self.ppc)

    def thick(self, cm):
        return max(1, int(round(cm * self.ppc)))


def _road_geometry(cv, center, width, f0, f1, step=0.5):
    """Sample the road: center, unit normal (pointing right) and half width, in cm."""
    fs = np.arange(f0, f1 + step, step)
    cx = np.array([center(f) for f in fs])
    tangent = np.stack([np.gradient(cx, fs), np.ones_like(fs)], axis=1)
    tangent /= np.linalg.norm(tangent, axis=1, keepdims=True)
    normal = np.stack([tangent[:, 1], -tangent[:, 0]], axis=1)  # (lateral, forward), points right
    half = np.array([width(f) for f in fs]) / 2
    pts = np.stack([cx, fs], axis=1)
    return fs, pts, normal, half, tangent


def _to_px(cv, pts_cm):
    return np.int32([cv.px(x, f) for x, f in pts_cm])


def _draw_road(img, cv, colors, center, width, *, dash_len, dash_gap, line_cm, edges,
               edge_until, dashes, extras, f0, f1, extras_from=30.0, dash_offset=0.0):
    surface, line, _outside = colors
    fs, pts, normal, half, tangent = _road_geometry(cv, center, width, f0, f1)
    left = pts - normal * half[:, None]
    right = pts + normal * half[:, None]
    cv2.fillPoly(img, [np.concatenate([_to_px(cv, left), _to_px(cv, right)[::-1]])], surface)

    # Edges. A missing edge (or one past edge_until) is "out of view": the area
    # beyond it gets the road color too, so it cannot act as an edge.
    reach = cv.w  # far enough to cover the rest of the image
    for side, line_pts, sign in (("left", left, -1), ("right", right, 1)):
        visible = np.ones(len(fs), bool) if side in edges else np.zeros(len(fs), bool)
        if edge_until is not None:
            visible &= fs <= edge_until
        hidden = ~visible
        if hidden.any():
            outer = line_pts + sign * normal * (reach / cv.ppc)
            idx = np.flatnonzero(hidden)
            for a, b in _runs(idx):
                poly = np.concatenate([_to_px(cv, line_pts[a:b + 1]), _to_px(cv, outer[a:b + 1])[::-1]])
                cv2.fillPoly(img, [poly], surface)
        for a, b in _runs(np.flatnonzero(visible)):
            cv2.polylines(img, [_to_px(cv, line_pts[a:b + 1])], False, line, cv.thick(line_cm))

    if dashes:
        pts = pts + normal * dash_offset            # a hand-drawn line need not be centered
        seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
        s = np.concatenate([[0.0], np.cumsum(seg)])
        on = (s % (dash_len + dash_gap)) < dash_len
        for a, b in _runs(np.flatnonzero(on)):
            if b > a:
                cv2.polylines(img, [_to_px(cv, pts[a:b + 1])], False, line, cv.thick(line_cm))

    for extra in extras:
        _draw_extra(img, cv, extra, center, width, line, line_cm, extras_from)


def _runs(idx):
    """Consecutive runs in a sorted index array -> [(first, last), ...]."""
    if len(idx) == 0:
        return []
    breaks = np.flatnonzero(np.diff(idx) > 1)
    starts = np.concatenate([[idx[0]], idx[breaks + 1]])
    ends = np.concatenate([idx[breaks], [idx[-1]]])
    return list(zip(starts, ends))


def _draw_extra(img, cv, kind, center, width, line, line_cm, f_lo=30.0):
    if kind == "chevrons":
        for f in (f_lo + 2.0, f_lo + 12.0):
            c, w = center(f), width(f)
            v = [(c - 0.25 * w, f), (c, f + 4.0), (c + 0.25 * w, f)]
            cv2.polylines(img, [_to_px(cv, v)], False, line, cv.thick(line_cm))
    elif kind == "checkered":
        f = f_lo
        c, w = center(f), width(f)
        side = 0.1 * w
        n = int(w / side)
        for r in range(2):
            for k in range(n):
                if (k + r) % 2:
                    continue
                x0 = c - w / 2 + k * side
                y0 = f + r * side
                quad = [(x0, y0), (x0 + side, y0), (x0 + side, y0 + side), (x0, y0 + side)]
                cv2.fillPoly(img, [_to_px(cv, quad)], line)
    elif kind == "crossing":
        for i in range(4):
            f = f_lo + 8.0 + i * 2.5
            c, w = center(f), width(f)
            cv2.line(img, tuple(map(int, cv.px(c - w / 2, f))), tuple(map(int, cv.px(c + w / 2, f))),
                     YELLOW, cv.thick(0.08 * w))
    else:
        raise ValueError(f"unknown extra {kind!r}")


def make_bev(params, *, style="dark", center_cm=lambda f: 0.0, width_cm=30.0, dash_len_cm=6.0,
             dash_gap_cm=6.0, line_cm=1.5, edges=("left", "right"), edge_until_cm=None,
             dashes=True, extras=(), neighbor_offset_cm=None, extras_from_cm=30.0,
             dash_offset_cm=0.0, outside=None) -> np.ndarray:
    """A BEV-sized BGR image of a road (see module docstring for coordinates).
    outside: the colour beyond the road (default: the style's); "surface" = the sheet
    goes on beyond the edge lines, as on a real mat."""
    cv = _Canvas(params)
    colors = STYLES[style]
    if outside is not None:
        colors = (colors[0], colors[1], colors[0] if outside == "surface" else tuple(outside))
    img = np.zeros((cv.h, cv.w, 3), np.uint8)
    img[:] = colors[2]
    center, width = center_cm, _as_func(width_cm)
    f0, f1 = cv.near - 2.0, cv.near + params.bev_length_cm + 2.0
    common = dict(dash_len=dash_len_cm, dash_gap=dash_gap_cm, line_cm=line_cm, f0=f0, f1=f1)
    _draw_road(img, cv, colors, center, width, edges=edges, edge_until=edge_until_cm,
               dashes=dashes, extras=extras, extras_from=extras_from_cm,
               dash_offset=dash_offset_cm, **common)
    if neighbor_offset_cm is not None:
        _draw_road(img, cv, colors, lambda f: center(f) + neighbor_offset_cm, width,
                   edges=("left", "right"), edge_until=None, dashes=True, extras=(), **common)
    return img


def render_frame(bev_img: np.ndarray, birdseye) -> np.ndarray:
    """A 640x360 camera frame showing a synthetic BEV scene: each frame pixel looks up
    the floor point it sees; pixels above the floor area show a gray "room"."""
    from core.controls import FRAME_HEIGHT, FRAME_WIDTH
    m = birdseye._img_to_bev
    xs, ys = np.meshgrid(np.arange(FRAME_WIDTH, dtype=np.float64), np.arange(FRAME_HEIGHT, dtype=np.float64))
    pts = np.stack([xs, ys, np.ones_like(xs)], axis=-1) @ m.T
    w = pts[..., 2]
    ok = w > 1e-9
    safe = np.where(ok, w, 1.0)
    u, v = pts[..., 0] / safe, pts[..., 1] / safe
    h_px, w_px = bev_img.shape[:2]
    inside = ok & (u >= 0) & (u <= w_px - 1) & (v >= 0) & (v <= h_px - 1)
    map_x = np.where(inside, u, -1).astype(np.float32)
    map_y = np.where(inside, v, -1).astype(np.float32)
    return cv2.remap(bev_img, map_x, map_y, cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_CONSTANT, borderValue=(150, 150, 150))


# --- roads along a center chain (they may turn 90 degrees or come back) ---------------------

def straight_chain(lateral_cm: float = 0.0, f0: float = 0.0, f1: float = 70.0, step: float = 0.5) -> np.ndarray:
    """(N, 2) center points (lateral, forward cm) of a straight road, step cm apart."""
    fs = np.arange(f0, f1 + 1e-9, step)
    return np.stack([np.full(len(fs), lateral_cm), fs], axis=1)


def corner_chain(radius_cm: float, angle_deg: float, side: int, start_cm: float,
                 after_cm: float = 60.0, f0: float = 0.0, step: float = 0.5) -> np.ndarray:
    """A straight from f0 to start_cm, an arc of radius_cm turning angle_deg (side +1 = right,
    -1 = left), then after_cm straight on: center points step cm apart."""
    pts = [straight_chain(0.0, f0, start_cm, step)]
    n = max(2, int(np.ceil(radius_cm * np.radians(angle_deg) / step)) + 1)
    a = np.linspace(0.0, np.radians(angle_deg), n)
    pts.append(np.stack([side * radius_cm * (1 - np.cos(a)), start_cm + radius_cm * np.sin(a)], axis=1)[1:])
    heading = np.array([side * np.sin(a[-1]), np.cos(a[-1])])
    d = np.arange(step, after_cm + 1e-9, step)
    pts.append(pts[-1][-1] + d[:, None] * heading)
    return np.vstack(pts)


def make_bev_chain(params, center_xy: np.ndarray, *, width_cm: float = 12.0, line_cm: float = 0.6,
                   dash_len_cm: float = 6.0, dash_gap_cm: float = 6.0, style: str = "white",
                   dashes: bool = True) -> np.ndarray:
    """A BEV-sized BGR image of a road along the center chain (N, 2): both edges at half the
    width along the chain's normals, the dashes on it. The sheet goes on beyond the edges, as
    on the real mat."""
    cv = _Canvas(params)
    surface, line, _ = STYLES[style]
    img = np.zeros((cv.h, cv.w, 3), np.uint8)
    img[:] = surface
    pts = np.asarray(center_xy, float)
    tangent = np.gradient(pts, axis=0)
    tangent /= np.linalg.norm(tangent, axis=1, keepdims=True)
    normal = np.stack([tangent[:, 1], -tangent[:, 0]], axis=1)       # to the right
    thick = cv.thick(line_cm)
    for side in (-1, 1):
        cv2.polylines(img, [_to_px(cv, pts + side * normal * width_cm / 2)], False, line, thick)
    if dashes:
        s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))])
        on = (s % (dash_len_cm + dash_gap_cm)) < dash_len_cm
        for a, b in _runs(np.flatnonzero(on)):
            if b > a:
                cv2.polylines(img, [_to_px(cv, pts[a:b + 1])], False, line, thick)
    return img


# --- the room above the horizon (the camera's own yaw, driver/yaw.py) ------------------------

ROOM_TOP_DEG, ROOM_BOTTOM_DEG = 40.0, -10.0     # the panorama's rows: elevation above the horizon


def room_panorama(seed: int = 0, deg_px: float = 0.1) -> np.ndarray:
    """A gray 360-degree room as the camera's upper view sees it: random blocks on a wall.
    Columns are azimuth (deg_px each, from 0 deg), rows elevation from ROOM_TOP_DEG down to
    ROOM_BOTTOM_DEG."""
    rng = np.random.default_rng(seed)
    w, h = int(round(360 / deg_px)), int(round((ROOM_TOP_DEG - ROOM_BOTTOM_DEG) / deg_px))
    img = np.full((h, w), 110, np.uint8)
    for _ in range(w * h // 4000):
        x, y = int(rng.integers(0, w)), int(rng.integers(0, h))
        bw, bh = int(rng.integers(8, 150)), int(rng.integers(8, 250))
        cv2.rectangle(img, (x, y), (x + bw, y + bh), int(rng.integers(15, 240)), -1)
    return cv2.GaussianBlur(img, (0, 0), 0.8)


def room_rays(lens, horizon_row: float):
    """(azimuth, elevation) in degrees of the ray each pixel of the 640x360 frame sees: azimuth +
    to the right of the camera's axis, elevation above the horizon. lens: core.lens.Lens at
    640x360 (its distortion included), or None for today's pinhole (driver.camera.pinhole)."""
    from core.controls import FRAME_HEIGHT, FRAME_WIDTH
    from driver.camera import pinhole
    xs, ys = np.meshgrid(np.arange(FRAME_WIDTH, dtype=np.float64), np.arange(FRAME_HEIGHT, dtype=np.float64))
    px = np.stack([xs.ravel(), ys.ravel()], axis=1)
    fx, fy, cx, cy = pinhole(lens)
    if lens is not None:
        px = lens.undistort(px)
    x, y = (px[:, 0] - cx) / fx, (px[:, 1] - cy) / fy
    e = np.arctan2(horizon_row - cy, fy)          # the camera's axis points this far above the horizon
    yw, zw = y * np.cos(e) - np.sin(e), y * np.sin(e) + np.cos(e)
    az = np.degrees(np.arctan2(x, zw))
    el = np.degrees(np.arctan2(-yw, np.hypot(x, zw)))
    return az.reshape(xs.shape), el.reshape(xs.shape)


def room_frame(pano: np.ndarray, heading_deg: float, rays, floor=150, noise: float = 0.0,
               seed: int = 0, deg_px: float = 0.1) -> np.ndarray:
    """The BGR 640x360 frame of the room seen at this heading (+ = the car turned right), through
    the rays of room_rays; below the horizon the floor (a gray level or a 360x640 gray image).
    noise: the standard deviation of the video's noise (gray levels)."""
    az, el = rays
    col = (((az + heading_deg) % 360.0) / deg_px).astype(np.float32)
    row = ((ROOM_TOP_DEG - el) / deg_px).astype(np.float32)
    img = cv2.remap(pano, col, row, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP).astype(np.float64)
    img = np.where(el > 0, img, floor)
    if noise > 0:
        img = img + np.random.default_rng(seed).normal(0, noise, img.shape)
    gray = np.clip(np.round(img), 0, 255).astype(np.uint8)
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
