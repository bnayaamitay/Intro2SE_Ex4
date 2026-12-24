"""
The car's yaw from its own camera: when the car turns, the room above the horizon (walls,
furniture, windows, far away) slides sideways in the view.

The band from BAND_DEG[0] to BAND_DEG[1] above the horizon, HALF_WIDTH_DEG either side of the
camera's axis, is remapped onto a cylinder around the vertical axis, the same number of degrees
a pixel at every azimuth, so a turn is one horizontal shift of the band; phase correlation
between two frames' bands finds that shift to a fraction of a pixel.

Checked on the car's recordings (2026-12-22/23, a scratch tool at the full 1280x720 frame and
0.1 deg a pixel): 0.0 deg while the car stands; over a full lap of run 161323, from one R81 full
lock to the next, +369.5 deg, 1451 frames with no weak one (the lane's heading at the lap's ends
puts the true lap at about 362 deg: the lens, 3.9 cm ahead of the rear axle, moves sideways as the
car turns, so near objects slide more); the full locks of 232852 read R81 73, R176 162, L95 82,
L90 89, R173 162 deg. See
docs/superpowers/specs/2026-12-23-turn-by-angle-design.md.
"""

from __future__ import annotations

import math
from typing import Optional, Tuple

import cv2
import numpy as np

from core.controls import FRAME_HEIGHT, FRAME_WIDTH
from driver.params import A4_WIDTH_CM, Calibration

BAND_DEG = (1.0, 21.0)      # elevation above the horizon: the room, not the floor
HALF_WIDTH_DEG = 35.0       # azimuth either side of the camera's axis (the frame shows ~93 deg)
BLUR_DEG = 0.8              # high-pass: the band minus a blur this wide, so edges count, not light
MIN_STEP_S = 1 / 30         # the camera's frame interval: a frame's time is when it arrived, and one that
                            # came 2 ms after the last still carries a whole frame's turn (the camera
                            # sends ~30 fps; measured from the turn per frame over 21,732 full-lock frames)


def camera_model(calibration: Calibration) -> Tuple[np.ndarray, np.ndarray, float]:
    """(K, dist, horizon_row) of the calibration's camera in the 640x360 frame. K and dist are the
    lens's when it is known; else a pinhole centred in the frame whose focal length the A4 sheet's
    near edge gives (u = cx + f X / Z). The horizon row is where the sheet's sides meet, the
    vanishing point straight ahead (the sheet's points are undistorted pixels)."""
    pts = np.asarray(calibration.image_points, dtype=float)   # near-left, near-right, far-right, far-left
    horizon = _meet(pts[0], pts[3], pts[1], pts[2])[1]
    if calibration.lens is not None:
        return calibration.lens.K.astype(float), calibration.lens.dist.astype(float), horizon
    f = (pts[1, 0] - pts[0, 0]) * calibration.a4_near_cm / A4_WIDTH_CM
    K = np.array([[f, 0.0, FRAME_WIDTH / 2], [0.0, f, FRAME_HEIGHT / 2], [0.0, 0.0, 1.0]])
    return K, np.zeros(5), horizon


def _meet(a0: np.ndarray, a1: np.ndarray, b0: np.ndarray, b1: np.ndarray) -> Tuple[float, float]:
    """Where the line a0-a1 meets the line b0-b1 (the frame's centre row if they do not)."""
    da, db = a1 - a0, b1 - b0
    den = da[0] * db[1] - da[1] * db[0]
    if abs(den) < 1e-9:
        return FRAME_WIDTH / 2, FRAME_HEIGHT / 2
    s = ((b0[0] - a0[0]) * db[1] - (b0[1] - a0[1]) * db[0]) / den
    return float(a0[0] + s * da[0]), float(a0[1] + s * da[1])


def band_maps(K: np.ndarray, dist: np.ndarray, horizon_row: float,
              deg_px: float) -> Tuple[np.ndarray, np.ndarray]:
    """cv2.remap maps from the frame to the band: columns are azimuth (-HALF_WIDTH_DEG first),
    rows elevation above the horizon (BAND_DEG[1] first), deg_px degrees a pixel."""
    az = np.radians(np.arange(-HALF_WIDTH_DEG, HALF_WIDTH_DEG, deg_px))
    el = np.radians(np.arange(BAND_DEG[1], BAND_DEG[0], -deg_px))
    A, E = np.meshgrid(az, el)
    xw, yw, zw = np.cos(E) * np.sin(A), -np.sin(E), np.cos(E) * np.cos(A)   # x right, y down, z ahead: level
    e = math.atan2(horizon_row - K[1, 2], K[1, 1])     # the camera's axis points this far above the horizon
    yc = yw * math.cos(e) + zw * math.sin(e)
    zc = -yw * math.sin(e) + zw * math.cos(e)
    pts = np.stack([xw, yc, zc], axis=-1).reshape(-1, 3)
    uv, _ = cv2.projectPoints(pts, np.zeros(3), np.zeros(3), K, dist)
    uv = uv.reshape(A.shape + (2,)).astype(np.float32)
    return np.ascontiguousarray(uv[..., 0]), np.ascontiguousarray(uv[..., 1])


class CameraYaw:
    """The yaw between consecutive 640x360 frames, + to the right, from the room above the horizon.

    update() gives None for the first frame, for a frame more than max_gap_s after the last (past
    2 s without video the car session ends Auto; across a shorter gap the car stands once its
    newest frame is 0.5 s old, so the band still reads the turn), for a match whose phase-correlation peak is
    below min_response (a plain or changing view, a hand on the car), and for a turn faster than
    max_deg_s over the frame's time (at least MIN_STEP_S).

    min_response 0.2 (2026-12-23, 640x360 at 0.2 deg a pixel; tied to this band's size: the peak
    of a match between unrelated views shrinks roughly as 1 / sqrt(band pixels), so a smaller band
    needs a higher gate): frames of run 161323 more than 90 deg apart peak at 0.146 at the 99th
    percentile and 0.20 at the 99.9th (3000 pairs); synthetic video noise alone at most 0.135; true
    matches at full lock over 33 runs: 0.153 at the 0.1th percentile, 0.54 at the 1st. Below 0.2 a
    lock's frames dropped 33 of 46,569 good matches (the controller fills them in); at 0.05, frames
    of the car being lifted by hand (run 202324, 38.0-38.6 s) added up to 39 deg to its lock.
    max_deg_s 250: real rates reach 100-120 deg/s at 15 % and 140-175 deg/s in reverse at full lock;
    the commands of a corner turn are at most ~25 deg/s."""

    def __init__(self, calibration: Calibration, deg_px: float = 0.2, min_response: float = 0.2,
                 max_deg_s: float = 250.0, max_gap_s: float = 2.0):
        K, dist, horizon = camera_model(calibration)
        self.deg_px, self.min_response, self.max_deg_s = deg_px, min_response, max_deg_s
        self.max_gap_s = max_gap_s
        self.map_x, self.map_y = band_maps(K, dist, horizon, deg_px)
        h, w = self.map_x.shape
        self._window = cv2.createHanningWindow((w, h), cv2.CV_32F)
        self._blur = BLUR_DEG / deg_px
        self._prev: Optional[np.ndarray] = None
        self.response = 0.0          # the last match's peak

    def reset(self) -> None:
        """Forget the last frame (the next one gives None)."""
        self._prev = None

    def update(self, frame: np.ndarray, dt: Optional[float] = None) -> Optional[float]:
        """The yaw in degrees since the previous frame (BGR or gray, 640x360), dt seconds ago."""
        gray = frame if frame.ndim == 2 else cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        band = cv2.remap(gray, self.map_x, self.map_y, cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_REPLICATE).astype(np.float32)
        band -= cv2.GaussianBlur(band, (0, 0), self._blur)
        prev, self._prev = self._prev, band
        if prev is None or (dt is not None and dt > self.max_gap_s):
            return None
        # a copy: phaseCorrelate windows its inputs in place when the band needs no padding
        # (0.28 deg a pixel), and this band is the next frame's match
        (dx, _), response = cv2.phaseCorrelate(prev, band.copy(), self._window)
        self.response = float(response)
        yaw = -dx * self.deg_px                  # the room slides left when the car turns right
        if not (response >= self.min_response and math.isfinite(yaw)):    # NaN fails too
            return None
        step = MIN_STEP_S if dt is None else max(dt, MIN_STEP_S)
        if abs(yaw) > self.max_deg_s * step:
            return None
        return float(yaw)
