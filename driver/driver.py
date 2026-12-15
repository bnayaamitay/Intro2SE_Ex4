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
    road_bev: Optional[RoadView] = None    # ... and in the bird's-eye view (the simple driver only)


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
        target = None
        if lane.target_cm is not None:
            lateral, forward = lane.target_cm
            bev_px = np.array([[self.birdseye.width_px / 2 + lateral * self.birdseye.px_per_cm,
                                self.birdseye.forward_cm_to_row(forward)]])
            inside = self._to_frame(bev_px, w, h)
            target = (float(inside[0, 0]), float(inside[0, 1])) if len(inside) else None
        return DriveResult(command, center, lane.center_offset, lane.confidence, bev, lane, target)

    def _to_frame(self, bev_px: np.ndarray, w: int, h: int) -> np.ndarray:
        """BEV pixels -> pixels of a w x h frame, keeping only those inside it."""
        pts = self.birdseye.bev_to_image(bev_px) * np.array([w / FRAME_WIDTH, h / FRAME_HEIGHT])
        keep = (pts[:, 0] >= 0) & (pts[:, 0] < w) & (pts[:, 1] >= 0) & (pts[:, 1] < h)
        return pts[keep]
