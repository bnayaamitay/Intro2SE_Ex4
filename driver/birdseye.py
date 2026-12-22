"""
Bird's-eye view: turn the camera frame into a top-down picture of the floor.

The calibration says where an A4 sheet on the floor appears in the camera frame.
From that we know how to "unfold" the perspective, at a fixed scale of
`bev_px_per_cm` pixels per cm. In the bird's-eye view (BEV):

    x grows to the right, y grows down (normal image convention);
    the car looks "up"; the bottom-center pixel is straight ahead of the car,
    `bev_near_cm` in front of the camera.
"""

from __future__ import annotations

import cv2
import numpy as np

from core.controls import FRAME_HEIGHT, FRAME_WIDTH
from driver.params import A4_LENGTH_CM, A4_WIDTH_CM, Calibration, Params


class BirdsEye:
    def __init__(self, params: Params, calibration: Calibration):
        self.px_per_cm = params.bev_px_per_cm
        self.near_cm = params.bev_near_cm
        self.width_px = round(params.bev_width_cm * self.px_per_cm)
        self.height_px = round(params.bev_length_cm * self.px_per_cm)

        cx, half = self.width_px / 2, A4_WIDTH_CM / 2 * self.px_per_cm
        near = self.forward_cm_to_row(calibration.a4_near_cm)
        far = self.forward_cm_to_row(calibration.a4_near_cm + A4_LENGTH_CM)
        self.lens = calibration.lens       # None: a pinhole camera (no distortion)
        src = np.float32(calibration.image_points)
        dst = np.float32([(cx - half, near), (cx + half, near), (cx + half, far), (cx - half, far)])
        # A homography is only defined up to sign. Fix the sign so that w > 0
        # means "in front of the camera": the A4 sheet certainly is.
        self._img_to_bev = self._positive_at(cv2.getPerspectiveTransform(src, dst), src.mean(axis=0))
        self._bev_to_img = self._positive_at(cv2.getPerspectiveTransform(dst, src), dst.mean(axis=0))
        self._build_maps()

    @staticmethod
    def _positive_at(matrix: np.ndarray, point: np.ndarray) -> np.ndarray:
        w = matrix[2] @ np.array([point[0], point[1], 1.0])
        return matrix if w > 0 else -matrix

    def _build_maps(self) -> None:
        """Precompute, for every BEV pixel, which frame pixel it comes from."""
        xs, ys = np.meshgrid(np.arange(self.width_px, dtype=np.float64),
                             np.arange(self.height_px, dtype=np.float64))
        pts = np.stack([xs, ys, np.ones_like(xs)], axis=-1) @ self._bev_to_img.T
        w = pts[..., 2]
        in_front = w > 1e-9  # points beyond the horizon have w <= 0
        safe_w = np.where(in_front, w, 1.0)
        u, v = pts[..., 0] / safe_w, pts[..., 1] / safe_w
        if self.lens is not None:
            # the lens bends the picture: the floor point's raw pixel. Beyond the radius the
            # lens was measured to, its polynomial folds back: those pixels are not seen.
            K = self.lens.K
            r = np.hypot((u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1])
            in_front &= r <= self.lens.max_radius
            raw = self.lens.distort(np.stack([u[in_front], v[in_front]], axis=1))
            u, v = u.copy(), v.copy()
            u[in_front], v[in_front] = raw[:, 0], raw[:, 1]
        inside = (u >= 0) & (u <= FRAME_WIDTH - 1) & (v >= 0) & (v <= FRAME_HEIGHT - 1)
        self.valid = in_front & inside
        self._map_x = np.where(self.valid, u, -1).astype(np.float32)
        self._map_y = np.where(self.valid, v, -1).astype(np.float32)

    def warp(self, frame: np.ndarray):
        """640x360 BGR frame -> (bev_bgr, valid). valid is False where the BEV pixel
        has no matching frame pixel (outside the frame or beyond the horizon)."""
        if frame.shape[:2] != (FRAME_HEIGHT, FRAME_WIDTH):
            raise ValueError(f"warp expects a {FRAME_WIDTH}x{FRAME_HEIGHT} frame")
        bev = cv2.remap(frame, self._map_x, self._map_y, cv2.INTER_LINEAR,
                        borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        return bev, self.valid.copy()

    @staticmethod
    def _apply(matrix: np.ndarray, points: np.ndarray) -> np.ndarray:
        pts = np.asarray(points, dtype=np.float64).reshape(-1, 1, 2)
        return cv2.perspectiveTransform(pts, matrix).reshape(-1, 2)

    def bev_to_pinhole(self, points: np.ndarray) -> np.ndarray:
        """(N, 2) BEV pixels -> (N, 2) undistorted pixels in the 640x360 frame (as a pinhole
        camera would see them; the same as bev_to_image without a lens)."""
        return self._apply(self._bev_to_img, points)

    def pinhole_to_bev(self, points: np.ndarray) -> np.ndarray:
        """(N, 2) undistorted pixels in the 640x360 frame -> (N, 2) BEV pixels."""
        return self._apply(self._img_to_bev, points)

    def bev_to_image(self, points: np.ndarray) -> np.ndarray:
        """(N, 2) BEV pixels -> (N, 2) pixels in the 640x360 frame."""
        px = self.bev_to_pinhole(points)
        return px if self.lens is None else self.lens.distort(px)

    def image_to_bev(self, points: np.ndarray) -> np.ndarray:
        """(N, 2) pixels in the 640x360 frame -> (N, 2) BEV pixels."""
        px = np.asarray(points, dtype=np.float64).reshape(-1, 2)
        if self.lens is not None:
            px = self.lens.undistort(px)
        return self.pinhole_to_bev(px)

    def forward_cm_to_row(self, forward_cm: float) -> float:
        """Forward distance from the camera's ground point -> BEV row."""
        return self.height_px - (forward_cm - self.near_cm) * self.px_per_cm

    def row_to_forward_cm(self, row: float) -> float:
        """BEV row -> forward distance from the camera's ground point."""
        return self.near_cm + (self.height_px - row) / self.px_per_cm

    def lateral_px_to_cm(self, dx_px: float) -> float:
        return dx_px / self.px_per_cm
