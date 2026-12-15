"""
The car camera's model: where a floor point appears in the 640x360 frame.

A floor point x cm to the right and z cm ahead of the camera's ground point is turned by the
camera's yaw (+ = the camera looks to the right), then seen through a pinhole at height h:

    u = cx + f * X / Z,    v = horizon_row + f * h / Z

Pitch is kept as today's model has it, a shift of the horizon row (the row where the road's
lines meet); pitch_deg() only reports it as an angle. The pixels are undistorted ones: the lens
(core/lens.py), when known, gives f and cx and is kept in the calibration, where the
bird's-eye view adds its distortion. From the model, car_calibration() builds the A4 sheet's
four image points that driver/birdseye.py turns into its homography.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Tuple

from core import car_specs
from core.controls import FRAME_HEIGHT, FRAME_WIDTH
from core.lens import Lens
from driver.params import A4_LENGTH_CM, A4_WIDTH_CM, Calibration


@dataclass(frozen=True)
class Mount:
    horizon_row: float = car_specs.HORIZON_ROW     # 640x360 row of the vanishing point straight ahead
    yaw_deg: float = 0.0                           # + = the camera looks to the right of the car


def floor_to_pixel(x_cm: float, z_cm: float, mount: Mount, f_px: float, cx: float, h_cm: float,
                   fy_px: Optional[float] = None) -> Tuple[float, float]:
    """Undistorted 640x360 pixel of the floor point (x_cm right, z_cm ahead)."""
    a = math.radians(mount.yaw_deg)
    X = x_cm * math.cos(a) - z_cm * math.sin(a)
    Z = x_cm * math.sin(a) + z_cm * math.cos(a)
    return cx + f_px * X / Z, mount.horizon_row + (fy_px or f_px) * h_cm / Z


def pinhole(lens: Optional[Lens]) -> Tuple[float, float, float, float]:
    """(fx, fy, cx, cy) in the 640x360 frame: the lens's, or today's pinhole."""
    return _pinhole(lens)[:4]


def _pinhole(lens: Optional[Lens]) -> Tuple[float, float, float, float, Optional[Lens]]:
    """(fx, fy, cx, cy, lens scaled to the driver's frame) for a lens or today's pinhole."""
    if lens is None:
        return car_specs.FOCAL_PX, car_specs.FOCAL_PX, FRAME_WIDTH / 2, FRAME_HEIGHT / 2, None
    s = lens.scaled(FRAME_WIDTH, FRAME_HEIGHT)
    return float(s.K[0, 0]), float(s.K[1, 1]), float(s.K[0, 2]), float(s.K[1, 2]), s


def car_calibration(mount: Mount = Mount(), lens: Optional[Lens] = None,
                    h_cm: float = car_specs.CAMERA_HEIGHT_CM, near_cm: float = 20.0) -> Calibration:
    """The car camera's A4 calibration for this mount and lens (None = today's pinhole)."""
    fx, fy, cx, _, scaled = _pinhole(lens)
    half, far = A4_WIDTH_CM / 2, near_cm + A4_LENGTH_CM

    def at(x, z):
        u, v = floor_to_pixel(x, z, mount, fx, cx, h_cm, fy)
        return (round(u, 1), round(v, 1))      # as driver.params._estimated_calibration: the same maps

    return Calibration([at(-half, near_cm), at(half, near_cm), at(half, far), at(-half, far)], near_cm,
                       lens=scaled)


def pitch_deg(mount: Mount, lens: Optional[Lens] = None) -> float:
    """The mount's pitch as an angle (+ = looks down), for display: from the horizon row."""
    _, fy, _, cy, _ = _pinhole(lens)
    return math.degrees(math.atan((mount.horizon_row - cy) / fy))
