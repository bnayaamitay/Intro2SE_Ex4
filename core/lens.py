"""
The car camera's lens: focal length, centre and distortion (OpenCV's 5-coefficient model).

Measured once with tools/lens_calibration.py (a chessboard on the laptop screen) and kept in
core/camera_lens.json: the magnet mount moves the camera, not the lens. Pixels here are of
the frame size the lens was measured at; scaled() gives the same lens for another size.

    distort:   undistorted pixels (a perfect pinhole with this K) -> raw camera pixels
    undistort: raw camera pixels -> undistorted pixels
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple, Union

import cv2
import numpy as np

LENS_PATH = Path(__file__).with_name("camera_lens.json")


@dataclass(frozen=True)
class Lens:
    size: Tuple[int, int]       # (width, height) the lens was measured at
    K: np.ndarray               # 3x3 camera matrix
    dist: np.ndarray            # (k1, k2, p1, p2, k3)
    rms_px: float               # reprojection error of the measurement

    def scaled(self, w: int, h: int) -> "Lens":
        """The same lens for frames of size (w, h): K scales, the distortion does not."""
        sx, sy = w / self.size[0], h / self.size[1]
        K = self.K.copy()
        K[0] *= sx
        K[1] *= sy
        return Lens((int(w), int(h)), K, self.dist.copy(), self.rms_px)

    def _normalized(self, px: np.ndarray) -> np.ndarray:
        px = np.asarray(px, float).reshape(-1, 2)
        return np.stack([(px[:, 0] - self.K[0, 2]) / self.K[0, 0],
                         (px[:, 1] - self.K[1, 2]) / self.K[1, 1]], axis=1)

    def distort(self, px: np.ndarray) -> np.ndarray:
        """(N, 2) undistorted pixels -> (N, 2) raw pixels."""
        n = self._normalized(px)
        if len(n) == 0:
            return np.zeros((0, 2))
        obj = np.concatenate([n, np.ones((len(n), 1))], axis=1).reshape(-1, 1, 3)
        raw, _ = cv2.projectPoints(obj, np.zeros(3), np.zeros(3), self.K, self.dist)
        return raw.reshape(-1, 2)

    def undistort(self, px: np.ndarray) -> np.ndarray:
        """(N, 2) raw pixels -> (N, 2) undistorted pixels."""
        px = np.asarray(px, float).reshape(-1, 1, 2)
        if len(px) == 0:
            return np.zeros((0, 2))
        # the plain undistortPoints stops after 5 iterations: not enough at the frame's edges
        criteria = (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 50, 1e-6)
        return cv2.undistortPoints(px, self.K, self.dist, R=None, P=self.K, criteria=criteria).reshape(-1, 2)

    @property
    def max_radius(self) -> float:
        """The largest normalized radius the frame's border reaches once undistorted: the
        distortion polynomial was measured inside it and is not trusted beyond."""
        w, h = self.size
        t = np.linspace(0.0, 1.0, 10, endpoint=False)
        border = np.concatenate([np.stack([t * w, 0 * t], 1), np.stack([w + 0 * t, t * h], 1),
                                 np.stack([w - t * w, h + 0 * t], 1), np.stack([0 * t, h - t * h], 1)])
        n = self._normalized(self.undistort(border))
        return float(np.hypot(n[:, 0], n[:, 1]).max())


def save_lens(lens: Lens, path: Union[str, Path] = LENS_PATH) -> None:
    data = {"size": list(lens.size), "K": lens.K.tolist(), "dist": lens.dist.ravel().tolist(),
            "rms_px": lens.rms_px}
    Path(path).write_text(json.dumps(data, indent=2), encoding="utf-8")


def load_lens(path: Union[str, Path] = LENS_PATH) -> Optional[Lens]:
    """The saved lens; None when there is no file. A damaged file raises ValueError naming it."""
    path = Path(path)
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        size = tuple(int(v) for v in data["size"])
        K = np.array(data["K"], float)
        dist = np.array(data["dist"], float).ravel()
        rms = float(data["rms_px"])
        if len(size) != 2 or K.shape != (3, 3) or len(dist) != 5 or not np.isfinite(K).all() \
                or not np.isfinite(dist).all() or not math.isfinite(rms):
            raise ValueError("wrong shapes")
    except (ValueError, KeyError, TypeError) as exc:
        raise ValueError(f"damaged lens file {path}: {exc}") from exc
    return Lens(size, K, dist, rms)
