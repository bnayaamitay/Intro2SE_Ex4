"""
Stage 3: one memory of the path, moved by the car's own motion.

The path is kept as samples in the car's frame (lateral cm, + right; forward cm from the
camera's ground point). Each frame they move by the motion worked out from the command in
force: the speed from the speed table, the turn from the wheel and the measured full-lock
angles (an arc around the rear axle). A sample weighs less the farther the car has driven
since it was seen, and is forgotten after memory_cm.
"""

from __future__ import annotations

import math
from typing import Optional, Tuple

import numpy as np

from core import car_specs
from core.controls import Command
from driver.controller import travel_cm_s
from driver.params import Params
from driver.simple.params import SimpleParams
from driver.simple.path import Path, walk_path

STRAIGHT_DEG = 0.1      # front wheels within this angle drive straight


def move_points(xy: np.ndarray, wheel: float, distance_cm: float, params: Params) -> np.ndarray:
    """The same floor points in the car's frame after it drives distance_cm (negative =
    reverse) with the wheel at wheel: an arc around the rear axle of radius
    wheelbase / tan(steer)."""
    xy = np.asarray(xy, float).reshape(-1, 2)
    back = params.camera_to_rear_axle_cm
    px, py = xy[:, 0], xy[:, 1] + back                  # the rear axle's frame
    steer = car_specs.steer_deg(wheel, params.max_steer_deg, params.max_steer_left_deg)
    if abs(steer) < STRAIGHT_DEG:
        return np.stack([px, py - distance_cm - back], axis=1)
    r = params.wheelbase_cm / math.tan(math.radians(steer))   # signed: + = the center is to the right
    theta = distance_cm / r                             # + = the car turned right
    dx, dy = r * (1 - math.cos(theta)), r * math.sin(theta)
    qx, qy = px - dx, py - dy
    c, s = math.cos(theta), math.sin(theta)             # the car turned right: the world turns left
    return np.stack([c * qx - s * qy, s * qx + c * qy - back], axis=1)


class PathMemory:
    def __init__(self, sp: SimpleParams, params: Params):
        self.sp, self.params = sp, params
        self.clear()

    def clear(self) -> None:
        self.xy = np.zeros((0, 2))
        self.age_cm = np.zeros(0)

    @property
    def lost(self) -> bool:
        return len(self.xy) == 0

    def advance(self, cmd: Command, dt: float) -> None:
        """Move the samples by the car's motion under cmd for dt seconds."""
        if self.lost or dt <= 0:
            return
        distance = travel_cm_s(cmd, self.params) * dt
        self.xy = move_points(self.xy, cmd.wheel, distance, self.params)
        self.age_cm = self.age_cm + abs(distance)
        keep = (self.age_cm < self.sp.memory_cm) & (self.xy[:, 1] >= -self.params.camera_to_rear_axle_cm)
        self.xy, self.age_cm = self.xy[keep], self.age_cm[keep]

    def carried(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(xy, weight, seen): the samples as fit input; seen is all False."""
        weight = self.sp.memory_weight * (1.0 - self.age_cm / self.sp.memory_cm)
        return self.xy.copy(), weight, np.zeros(len(self.xy), bool)

    def guide(self) -> Optional[Path]:
        """The carried path alone, walked from the car (None when there is too little of it)."""
        from driver.simple.points import Points             # points.py imports path.py, as we do
        xy, weight, _ = self.carried()
        return walk_path(Points.empty(), xy, weight, self.sp)

    def store(self, path: Optional[Path]) -> None:
        """Keep the path where this frame saw it (age 0), and the old samples elsewhere: a
        carried sample within half a road width of a newly seen point gives way to it. (Within
        1 cm only, copies of the path from past frames, 1-3 cm apart after the motion's error,
        piled up in the sim and led the walk off the mat, 2026-12-20.)"""
        if path is None or not path.seen_any:
            return
        new = path.xy[path.seen]
        if len(self.xy):
            d2 = (self.xy[:, None, 0] - new[None, :, 0]) ** 2 + (self.xy[:, None, 1] - new[None, :, 1]) ** 2
            outside = d2.min(axis=1) > (self.sp.road_width_cm / 2) ** 2
        else:
            outside = np.zeros(0, bool)
        self.xy = np.vstack([new, self.xy[outside]])
        self.age_cm = np.concatenate([np.zeros(len(new)), self.age_cm[outside]])
