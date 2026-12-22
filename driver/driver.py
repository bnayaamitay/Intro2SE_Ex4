"""
The driver: one camera frame in, one driving command (and the lane it used) out.

It knows nothing about files, the camera stream, the simulation or the car, so
all of them can call it the same way:  result = driver.step(frame, t)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import cv2
import numpy as np

from core.controls import FRAME_HEIGHT, FRAME_WIDTH, Command
from driver.birdseye import BirdsEye
from driver.controller import Controller
from driver.lane import Confidence, LaneEstimate, LaneFinder
from driver.params import Calibration, Params
from driver.road_view import RoadView


@dataclass
class DriveResult:
    command: Command
    center_image: np.ndarray        # (N, 2) lane center in the input frame's pixels
    center_offset: Optional[float]  # for the CSV; None when the lane is lost
    confidence: Confidence
    bev: np.ndarray                 # bird's-eye view (for the debug view)
    lane: LaneEstimate
    target_image: Optional[Tuple[float, float]] = None   # steering point in the frame's pixels
    road: Optional[RoadView] = None        # the road the driver believes in, the frame's pixels
    road_bev: Optional[RoadView] = None    # ... and in the bird's-eye view
    far_image: Optional[Tuple[float, float]] = None      # the far point (the blue dot): sets the simple
                                                         # driver's speed; the classic one's early outside line


class Driver:
    def __init__(self, params: Params, camera: Optional[str] = None):
        self.params = params
        self.birdseye = BirdsEye(params, params.calibration(camera))
        self.lane_finder = LaneFinder(params, self.birdseye.px_per_cm, self.birdseye.near_cm)
        self.controller = Controller(params)

    def set_calibration(self, calibration: Calibration) -> None:
        """A new camera calibration (the lens, the mount): the bird's-eye view is rebuilt."""
        self.birdseye = BirdsEye(self.params, calibration)
        self.lane_finder = LaneFinder(self.params, self.birdseye.px_per_cm, self.birdseye.near_cm)

    def forget_motion(self, running: Command) -> None:
        """The car was driven by someone else: see Controller.forget_motion."""
        self.controller.forget_motion(running)

    def step(self, frame: np.ndarray, t: float) -> DriveResult:
        """Process one BGR frame of any size, taken at time t (seconds)."""
        h, w = frame.shape[:2]
        small = cv2.resize(frame, (FRAME_WIDTH, FRAME_HEIGHT), interpolation=cv2.INTER_AREA)
        bev, valid = self.birdseye.warp(small)
        self.lane_finder.pursuit_cm = self.controller.pursuit_cm()
        lane = self.lane_finder.find(bev, valid)
        command = self.controller.step(lane, t)

        center = np.zeros((0, 2))
        if len(lane.center_bev):
            center = self._to_frame(lane.center_bev, w, h)
        target = self._cm_to_frame(lane.target_cm, w, h)
        far = self._cm_to_frame(lane.far_point_cm, w, h) if lane.confidence != Confidence.LOST else None
        road_bev = self._road_bev(lane)
        road = RoadView(self._project(road_bev.left, w, h), self._project(road_bev.right, w, h),
                        road_bev.seen, {}, road_bev.state)
        return DriveResult(command, center, lane.center_offset, lane.confidence, bev, lane, target,
                           road, road_bev, far)

    def _cm_to_frame(self, point_cm: Optional[Tuple[float, float]], w: int, h: int) -> Optional[Tuple[float, float]]:
        """A (lateral, forward) cm point -> its pixel in a w x h frame, or None when outside it."""
        if point_cm is None:
            return None
        lateral, forward = point_cm
        bev_px = np.array([[self.birdseye.width_px / 2 + lateral * self.birdseye.px_per_cm,
                            self.birdseye.forward_cm_to_row(forward)]])
        inside = self._to_frame(bev_px, w, h)
        return (float(inside[0, 0]), float(inside[0, 1])) if len(inside) else None

    def _road_bev(self, lane: LaneEstimate) -> RoadView:
        """The road this driver believes in, for the overlay only: its center line with half the
        road's width to each side (the width it measured, or the one it starts with). It has
        no memory of the road: all of it is this frame's (solid borders)."""
        c = np.asarray(lane.center_bev, float)
        if len(c) < 2:
            return RoadView.empty(lane.confidence.name)
        if lane.road_width_cm is not None:
            width_px = lane.road_width_cm * self.birdseye.px_per_cm
        else:
            width_px = self.params.startup_width_frac_of_bev * self.birdseye.width_px
        tangent = np.gradient(c, axis=0)
        tangent /= np.maximum(np.hypot(tangent[:, 0], tangent[:, 1]), 1e-9)[:, None]
        right = np.stack([-tangent[:, 1], tangent[:, 0]], axis=1)   # forward is up (y falls): turn it right
        half = right * width_px / 2
        # kept between the view's near and far rows: a center line running sideways along the
        # bottom (in a full-lock turn) puts one border behind the camera, and the projection
        # flips such points up into the sky (2026-12-22 run 120538)
        rows = (0.0, float(self.birdseye.height_px))
        left, right_border = c - half, c + half
        left[:, 1] = np.clip(left[:, 1], *rows)
        right_border[:, 1] = np.clip(right_border[:, 1], *rows)
        return RoadView(left, right_border, np.ones(len(c), bool), {}, lane.confidence.name)

    def _project(self, bev_px: np.ndarray, w: int, h: int) -> np.ndarray:
        """BEV pixels -> pixels of a w x h frame, all of them (the band may reach past the frame)."""
        if len(bev_px) == 0:
            return np.zeros((0, 2))
        return self.birdseye.bev_to_image(bev_px) * np.array([w / FRAME_WIDTH, h / FRAME_HEIGHT])

    def _to_frame(self, bev_px: np.ndarray, w: int, h: int) -> np.ndarray:
        """BEV pixels -> pixels of a w x h frame, keeping only those inside it."""
        pts = self.birdseye.bev_to_image(bev_px) * np.array([w / FRAME_WIDTH, h / FRAME_HEIGHT])
        keep = (pts[:, 0] >= 0) & (pts[:, 0] < w) & (pts[:, 1] >= 0) & (pts[:, 1] < h)
        return pts[keep]
