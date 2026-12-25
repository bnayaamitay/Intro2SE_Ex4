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
from driver.turn_plan import lock_radius_cm

STRAIGHT_DEG = 0.1      # front wheels within this angle drive straight
FULL_LOCK = 0.98        # a wheel this near its end (as a share of the way) is at full lock
ARC_SHARE = (0.35, 2.0) # at full lock the measured turn counts when it makes the car's speed this many times
                        # the command's (0.76-1.22 in 15 locks at 5-6 %; at 8 %, never measured on the mat, the
                        # table may be twice too fast): less, and the wheels still turn; more, and it was a hand


def move_points(xy: np.ndarray, wheel: float, distance_cm: float, params: Params,
                yaw_deg: Optional[float] = None) -> np.ndarray:
    """The same floor points in the car's frame after it drives distance_cm (negative =
    reverse) with the wheel at wheel: an arc around the rear axle of radius
    wheelbase / tan(steer); with yaw_deg (+ = right, measured), an arc that turns that much."""
    xy = np.asarray(xy, float).reshape(-1, 2)
    back = params.camera_to_rear_axle_cm
    px, py = xy[:, 0], xy[:, 1] + back                  # the rear axle's frame
    if yaw_deg is not None:
        theta = math.radians(yaw_deg)
        half = math.sin(theta / 2) / (theta / 2) if abs(theta) > 1e-9 else 1.0   # the chord's share of the arc
        dx, dy = distance_cm * half * math.sin(theta / 2), distance_cm * half * math.cos(theta / 2)
    else:
        steer = car_specs.steer_deg(wheel, params.max_steer_deg, params.max_steer_left_deg)
        if abs(steer) < STRAIGHT_DEG:
            return np.stack([px, py - distance_cm - back], axis=1)
        r = params.wheelbase_cm / math.tan(math.radians(steer))   # signed: + = the center is to the right
        theta = distance_cm / r                         # + = the car turned right
        dx, dy = r * (1 - math.cos(theta)), r * math.sin(theta)
    qx, qy = px - dx, py - dy
    c, s = math.cos(theta), math.sin(theta)             # the car turned right: the world turns left
    return np.stack([c * qx - s * qy, s * qx + c * qy - back], axis=1)


def driven_cm(cmd: Command, dt: float, params: Params, yaw_deg: Optional[float] = None) -> float:
    """How far (cm, negative = back) the car drove under cmd in dt seconds, by the speed measured for
    the command; at full lock, by yaw_deg (+ = right, measured) along the car's own circle: one
    throttle turns it at 14-24 deg/s from run to run, on the same circle. In 15 locks filmed from
    above (2026-12-22/23) the circle was 3 % off on average, the command 12 % (-18 to +31 %)."""
    by_command = travel_cm_s(cmd, params) * dt
    share = (cmd.wheel - 50.0) / 50.0
    if yaw_deg is None or abs(share) < FULL_LOCK or by_command == 0:
        return by_command
    side = 1 if share > 0 else -1
    arc = side * math.radians(yaw_deg) * lock_radius_cm(side, params)     # negative = back, as by_command
    return arc if ARC_SHARE[0] <= arc / by_command <= ARC_SHARE[1] else by_command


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

    def advance(self, cmd: Command, dt: float, yaw_deg: Optional[float] = None,
                way_cm: Optional[float] = None) -> None:
        """Move the samples by the car's motion under cmd for dt seconds (yaw_deg: how far it turned, way_cm:
        how far it drove, when that was measured)."""
        if self.lost or dt <= 0:
            return
        distance = driven_cm(cmd, dt, self.params, yaw_deg) if way_cm is None else way_cm
        self.xy = move_points(self.xy, cmd.wheel, distance, self.params, yaw_deg)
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


# An island's tip (a U-turn ahead, #50). Run 204554: the tip was seen from 2.4 s before the right
# lock, and the car's own turn took it out of view 1.2 s before the lock.
TIP_SIGHTINGS = 2        # a tip counts once seen this many times...
TIP_SIGHT_FRAMES = 5     # ...each within this many frames of the last
TIP_MATCH_CM = 6.0       # a sighting this near the remembered apex, on its side, is the same tip
TIP_PASSED_CM = 3.0      # the tip is dropped once its apex is less than this far ahead (the car is
                         # beside it: the U-turn is under way)...
TIP_KEEP_CM = 50.0       # ...or after this much driving without a sighting (the motion's error grows)
TIP_FRAME_MAX_S = 0.15   # after a gap in the video a frame in view counts only the last part of the way


class TipMemory:
    """The last island's tip seen ahead, in the car's frame, moved by the car's own motion as
    the path memory is: it is kept after the tip leaves the view. A new tip counts once seen
    TIP_SIGHTINGS times; one stray sighting does not replace a tip that counts."""

    def __init__(self, params: Params):
        self.params = params
        self.clear()

    def clear(self) -> None:
        self._tip: Optional[list] = None        # [side, apex (2,), cm driven since last seen, cm driven in view]
        self._new: Optional[list] = None        # [side, apex (2,), sightings, frames since last seen, cm in view]
        self._frame_cm = 0.0

    def advance(self, cmd: Command, dt: float, yaw_deg: Optional[float] = None,
                way_cm: Optional[float] = None) -> None:
        """The car drove under cmd for dt seconds (and turned yaw_deg and drove way_cm, when that was
        measured): the remembered apexes move."""
        distance = (driven_cm(cmd, dt, self.params, yaw_deg) if way_cm is None else way_cm) if dt > 0 else 0.0
        self._frame_cm = abs(distance) * min(1.0, TIP_FRAME_MAX_S / dt) if dt > 0 else 0.0
        if self._new is not None:
            self._new[1] = move_points(self._new[1], cmd.wheel, distance, self.params, yaw_deg)[0]
            self._new[3] += 1
            if self._new[3] > TIP_SIGHT_FRAMES:
                self._new = None
        if self._tip is not None:
            self._tip[1] = move_points(self._tip[1], cmd.wheel, distance, self.params, yaw_deg)[0]
            self._tip[2] += abs(distance)
            if self._tip[1][1] < TIP_PASSED_CM or self._tip[2] > TIP_KEEP_CM:
                self._tip = None

    def see(self, tips) -> None:
        """This frame's tips (points.Tip): the nearest one is a sighting."""
        if not tips:
            return
        tip = min(tips, key=lambda t: t.apex[1])
        apex = np.asarray(tip.apex, float)
        def same(kept) -> bool:
            return kept is not None and kept[0] == tip.side and np.hypot(*(kept[1] - apex)) <= TIP_MATCH_CM
        if same(self._tip):
            self._tip[1:] = [apex, 0.0, self._tip[3] + self._frame_cm]
        elif same(self._new):
            self._new[1:] = [apex, self._new[2] + 1, 0, self._new[4] + self._frame_cm]
            if self._new[2] >= TIP_SIGHTINGS:
                self._tip, self._new = [tip.side, apex, 0.0, self._new[4]], None
        else:
            self._new = [tip.side, apex, 1, 0, 0.0]                  # the way in view begins here
            if TIP_SIGHTINGS <= 1:
                self._tip, self._new = [tip.side, apex, 0.0, 0.0], None

    def active(self):
        """The tip that counts (points.Tip, its apex where it is now), or None."""
        from driver.simple.points import Tip                # points.py imports path.py, as we do
        if self._tip is None:
            return None
        return Tip(int(self._tip[0]), (float(self._tip[1][0]), float(self._tip[1][1])), float(self._tip[3]))
