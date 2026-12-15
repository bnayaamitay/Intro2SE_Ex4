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
from functools import cached_property
from pathlib import Path
from typing import Optional, Tuple, Union

import cv2
import numpy as np

LENS_PATH = Path(__file__).with_name("camera_lens.json")


@dataclass(frozen=True, eq=False)       # arrays inside: compare lenses by hand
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

    def _project(self, n: np.ndarray) -> np.ndarray:
        """Normalized undistorted points -> raw pixels, through OpenCV's model."""
        obj = np.concatenate([n, np.ones((len(n), 1))], axis=1).reshape(-1, 1, 3)
        raw, _ = cv2.projectPoints(obj, np.zeros(3), np.zeros(3), self.K, self.dist)
        return raw.reshape(-1, 2)

    def _radial_slope(self, r: np.ndarray) -> np.ndarray:
        """d(distorted radius)/d(radius) of the radial part: r (1 + k1 r^2 + k2 r^4 + k3 r^6)."""
        k1, k2, _, _, k3 = self.dist
        return 1 + 3 * k1 * r**2 + 5 * k2 * r**4 + 7 * k3 * r**6

    def distort(self, px: np.ndarray) -> np.ndarray:
        """(N, 2) undistorted pixels -> (N, 2) raw pixels. Beyond max_radius the polynomial
        is not trusted (it may turn back into the picture): there the distortion goes on
        straight out, with its slope at max_radius, so such points land beyond the frame."""
        n = self._normalized(px)
        if len(n) == 0:
            return np.zeros((0, 2))
        raw = self._project(n)
        r = np.hypot(n[:, 0], n[:, 1])
        out = r > self.max_radius
        if out.any():
            r_max = self.max_radius
            n_edge = n[out] * (r_max / r[out])[:, None]
            slope = max(float(self._radial_slope(np.array([r_max]))[0]), 0.1)
            f = np.array([self.K[0, 0], self.K[1, 1]])
            raw[out] = self._project(n_edge) + (n[out] - n_edge) * slope * f
        return raw

    def undistort(self, px: np.ndarray) -> np.ndarray:
        """(N, 2) raw pixels -> (N, 2) undistorted pixels."""
        px = np.asarray(px, float).reshape(-1, 1, 2)
        if len(px) == 0:
            return np.zeros((0, 2))
        # the plain undistortPoints stops after 5 iterations: not enough at the frame's edges
        criteria = (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 50, 1e-6)
        return cv2.undistortPoints(px, self.K, self.dist, R=None, P=self.K, criteria=criteria).reshape(-1, 2)

    def _border(self) -> np.ndarray:
        w, h = self.size
        t = np.linspace(0.0, 1.0, 10, endpoint=False)
        return np.concatenate([np.stack([t * w, 0 * t], 1), np.stack([w + 0 * t, t * h], 1),
                               np.stack([w - t * w, h + 0 * t], 1), np.stack([0 * t, h - t * h], 1)])

    @cached_property
    def fold_radius(self) -> float:
        """The normalized radius where the radial distortion turns back (inf when it never
        does up to 5): beyond it two floor points would share one pixel."""
        r = np.linspace(0.0, 5.0, 5001)
        back = np.flatnonzero(self._radial_slope(r) <= 0)
        return float(r[back[0]]) if len(back) else math.inf

    @cached_property
    def max_radius(self) -> float:
        """The largest normalized radius the frame's border reaches once undistorted, and
        never past the fold: the polynomial was measured inside it and is not trusted beyond."""
        n = self._normalized(self.undistort(self._border()))
        return float(min(np.hypot(n[:, 0], n[:, 1]).max(), self.fold_radius))

    def problem(self) -> Optional[str]:
        """Why this lens cannot be used (None when it can): its distortion turns back inside
        the frame, so the frame's border does not come back from undistort and distort.
        That is a fit whose corners were not seen."""
        border = self._border()
        n = self._normalized(self.undistort(border))
        if np.hypot(n[:, 0], n[:, 1]).max() >= self.fold_radius:
            return "its distortion turns back inside the picture (the corners were not measured)"
        back = self._project(n)
        miss = float(np.hypot(*(back - border).T).max())
        if miss > 1.0:
            return f"the picture's border does not come back through it ({miss:.0f} px off)"
        return None


def lens_to_dict(lens: Lens) -> dict:
    return {"size": list(lens.size), "K": lens.K.tolist(), "dist": lens.dist.ravel().tolist(),
            "rms_px": lens.rms_px}


def lens_from_dict(data, where: str) -> Lens:
    """The lens in data; ValueError naming where when it is damaged or not usable."""
    try:
        size = tuple(int(v) for v in data["size"])
        K = np.array(data["K"], float)
        dist = np.array(data["dist"], float).ravel()
        rms = float(data["rms_px"])
        if len(size) != 2 or K.shape != (3, 3) or len(dist) != 5 or not np.isfinite(K).all() \
                or not np.isfinite(dist).all() or not math.isfinite(rms):
            raise ValueError("wrong shapes")
        if min(size) <= 0 or K[0, 0] <= 0 or K[1, 1] <= 0:
            raise ValueError("no size or focal length")
    except (ValueError, KeyError, TypeError) as exc:
        raise ValueError(f"damaged lens in {where}: {exc}") from exc
    lens = Lens(size, K, dist, rms)
    problem = lens.problem()
    if problem:
        raise ValueError(f"lens in {where} not usable: {problem}")
    return lens


def save_lens(lens: Lens, path: Union[str, Path] = LENS_PATH) -> None:
    Path(path).write_text(json.dumps(lens_to_dict(lens), indent=2), encoding="utf-8")


def load_lens(path: Union[str, Path] = LENS_PATH) -> Optional[Lens]:
    """The saved lens; None when there is no file. A damaged or unreadable file raises
    ValueError naming it."""
    path = Path(path)
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (ValueError, OSError) as exc:
        raise ValueError(f"damaged lens file {path}: {exc}") from exc
    return lens_from_dict(data, str(path))
