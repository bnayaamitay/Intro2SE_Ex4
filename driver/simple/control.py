"""
Stage 4: from the path to the wheel and the speed.

Steering: pure pursuit toward the point of the path lookahead_cm from the camera
(driver.controller.steer_to_wheel, with the measured full lock per side).
Speed: the highest that keeps the sideways acceleration on the path up to the far point
(far_cm along the road, drawn blue) below lateral_accel_cm_s2, and that takes at least
reach_s to reach the end of the path; between min_speed and max_speed. The pursuit arc to the target counts as path
ahead too: a short fit can be straight while the car still drives a tight arc.
"""

from __future__ import annotations

import math
from typing import Optional, Tuple

import numpy as np

from core import car_specs
from driver.params import Params
from driver.simple.params import SimpleParams
from driver.simple.path import Path

FLAT = 1e-6     # 1/cm: no curvature limit below this


def target_point(samples: np.ndarray, lookahead_cm: float) -> Optional[Tuple[float, float]]:
    """The first sample (near to far) ahead of the camera and at least lookahead_cm from
    it; else the farthest ahead; None when there are none. A path moved ahead by the camera
    delay reaches behind the camera, where points lookahead_cm away must not count."""
    if len(samples) == 0:
        return None
    dist = np.hypot(samples[:, 0], samples[:, 1])
    far = np.flatnonzero((dist >= lookahead_cm) & (samples[:, 1] > 0))
    k = int(far[0]) if len(far) else int(np.argmax(samples[:, 1]))
    return float(samples[k, 0]), float(samples[k, 1])


def pct_for_speed(v_cm_s: float) -> float:
    """The speed command (%) for a speed (cm/s): the speed table read backward, from its
    first moving point; 100 above its top."""
    table = car_specs.SPEED_TABLE
    first = max(i for i, (_, v) in enumerate(table) if v == 0.0)
    pcts = [p for p, _ in table[first:]]
    speeds = [v for _, v in table[first:]]
    return float(np.interp(v_cm_s, speeds, pcts))


def pursuit_curvature(target_cm: Tuple[float, float], params: Params) -> float:
    """|1/R| of the arc from the rear axle, tangent to the car, through target_cm
    (lateral, forward from the camera): the arc pure pursuit drives."""
    x, forward = target_cm
    y = forward + params.camera_to_rear_axle_cm
    d2 = x * x + y * y
    return 0.0 if d2 <= 0 else abs(2.0 * x) / d2


def far_s(path: Path, far_cm: float) -> float:
    """Distance along the path from its start to the far point: far_cm along the road from
    the camera, or the path's end."""
    return float(min(max(far_cm - np.hypot(*path.xy[0]), 0.0), path.length))


def far_point(path: Path, far_cm: float) -> np.ndarray:
    return path.point_at(far_s(path, far_cm))


def speed_pct(path: Path, sp: SimpleParams, arc_kappa: float = 0.0) -> float:
    kappa = max(path.max_abs_curvature(0.0, far_s(path, sp.far_cm)), arc_kappa)
    v = path.reach_cm / sp.reach_s
    if kappa > FLAT:
        v = min(v, math.sqrt(sp.lateral_accel_cm_s2 / kappa))
    return float(min(sp.max_speed, max(sp.min_speed, pct_for_speed(v))))
