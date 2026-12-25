"""
The road seen as a path along it, in three stages (Params.along_path, #50).

1. typed points on the left edge, the right edge and the dashes (points.py), with the road
   color kept between frames;
2. the road width where both edges show (width.py);
3. the path walked along the road (path.py), carried between frames by the car's own commands
   (memory.py), also through frames with no line in view.

A road that runs across the view (deep in a turn) is no problem for a path walked along it,
unlike a center fitted row by row.
"""

from __future__ import annotations

import dataclasses
from typing import Optional

import numpy as np

from core.controls import Command
from driver.lines import surface_color
from driver.params import Params
from driver.simple.memory import PathMemory, TipMemory
from driver.simple.params import SimpleParams
from driver.simple.path import Path, walk_path
from driver.simple.points import Points, center_estimates, find_points
from driver.simple.width import RoadWidth, measure_width

SURFACE_RATE = 0.2      # how fast the kept road color follows the view's sample (about 5 frames)
SURFACE_SWITCH_FRAMES = 13   # a far sample this many frames in a row (about 1 s) is a new surface,
                             # not a glance at the floor past a corner (a few frames)


class PathFinder:
    def __init__(self, params: Params, sp: SimpleParams):
        self.params, self.sp = params, sp
        self.memory = PathMemory(sp, params)
        self.tips = TipMemory(params)                 # an island's tip ahead (with uturn_cue)
        self.width = RoadWidth(sp)
        self.last_points = Points.empty()
        self.last_estimates = (np.zeros((0, 2)), np.zeros(0))
        self.surface: Optional[np.ndarray] = None    # the road color, kept between frames
        self._surface_misses = 0                      # frames in a row whose sample was far from it

    def new_view(self) -> None:
        """The camera's view changed (a new calibration): the widths measured through the old
        one and the kept color are forgotten."""
        self.width.reset()
        self.surface, self._surface_misses = None, 0
        self.tips.clear()

    def forget(self) -> None:
        """Someone else drove the car: the memory is not its path any more, and it may stand on
        another surface."""
        self.memory.clear()
        self.tips.clear()
        self.surface, self._surface_misses = None, 0

    def sp_now(self) -> SimpleParams:
        """The parameters with the road width kept so far."""
        return dataclasses.replace(self.sp, road_width_cm=self.width.value)

    def find(self, bev: np.ndarray, valid: np.ndarray, birdseye, ran: Command, dt: float,
             turning: bool = False, yaw_deg: Optional[float] = None, lines=None,
             way_cm: Optional[float] = None) -> Optional[Path]:
        """This frame's path, after the memory moved by `ran` (the command that moved the car
        since the last frame) for dt seconds; yaw_deg and way_cm: how far the car turned and drove, when measured;
        lines: this view's lines, when they are known already (driver/mat.py)."""
        sp = self.sp_now()                      # this frame works with the width kept so far
        self.memory.advance(ran, dt, yaw_deg, way_cm)
        self.tips.advance(ran, dt, yaw_deg, way_cm)
        surface = self.road_color(bev, valid) if lines is None else None
        points = find_points(bev, valid, self.params, sp, birdseye, self.memory.guide(), surface, turning, lines)
        self.last_points = points
        self.tips.see(points.tips)
        self.width.update(measure_width(points, sp))                          # counts from the next frame
        self.last_estimates = center_estimates(points, sp)
        cxy, cweight, _ = self.memory.carried()
        path = walk_path(points, cxy, cweight, sp)
        self.memory.store(path)
        return path

    def road_color(self, bev: np.ndarray, valid: np.ndarray) -> np.ndarray:
        """The road color, kept between frames: this view's sample counts only when it is near
        the kept one (within half the line threshold), and then moves it a little. Past a
        corner at the mat's edge the sample patch shows the floor (sim real_mat, 2026-12-20):
        taken as the road, the whole mat looked like line and no line was found. A far sample
        that lasts SURFACE_SWITCH_FRAMES is a new surface and is taken."""
        seen = surface_color(bev, valid, self.params)
        kept = self.surface
        if kept is None or self._surface_misses >= SURFACE_SWITCH_FRAMES:
            kept, self._surface_misses = seen, 0
        elif np.abs(seen - kept).mean() <= self.params.line_diff_threshold / 2:
            kept, self._surface_misses = (1 - SURFACE_RATE) * kept + SURFACE_RATE * seen, 0
        else:
            self._surface_misses += 1
        self.surface = kept
        return kept
