"""
The driver: one camera frame in, one driving command (and the lane it used) out.

It knows nothing about files, the camera stream, the simulation or the car, so
all of them can call it the same way:  result = driver.step(frame, t)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np

from core.controls import FRAME_HEIGHT, FRAME_WIDTH, Command
from driver.birdseye import BirdsEye
from driver.controller import Controller
from driver.lane import Confidence, LaneEstimate, LaneFinder
from driver.params import Params


@dataclass
class DriveResult:
    command: Command
    center_image: np.ndarray        # (N, 2) lane center in the input frame's pixels
    center_offset: Optional[float]  # for the CSV; None when the lane is lost
    confidence: Confidence
    bev: np.ndarray                 # bird's-eye view (for the debug view)
    lane: LaneEstimate


class Driver:
    def __init__(self, params: Params, camera: Optional[str] = None):
        self.params = params
        self.birdseye = BirdsEye(params, params.calibration(camera))
        self.lane_finder = LaneFinder(params, self.birdseye.px_per_cm, self.birdseye.near_cm)
        self.controller = Controller(params)

    def forget_motion(self, running: Command) -> None:
        """The car was driven by someone else: see Controller.forget_motion."""
        self.controller.forget_motion(running)

    def step(self, frame: np.ndarray, t: float) -> DriveResult:
        """Process one BGR frame of any size, taken at time t (seconds)."""
        h, w = frame.shape[:2]
        small = cv2.resize(frame, (FRAME_WIDTH, FRAME_HEIGHT), interpolation=cv2.INTER_AREA)
        bev, valid = self.birdseye.warp(small)
        lane = self.lane_finder.find(bev, valid)
        command = self.controller.step(lane, t)

        center = np.zeros((0, 2))
        if len(lane.center_bev):
            pts = self.birdseye.bev_to_image(lane.center_bev)
            pts = pts * np.array([w / FRAME_WIDTH, h / FRAME_HEIGHT])
            keep = (pts[:, 0] >= 0) & (pts[:, 0] < w) & (pts[:, 1] >= 0) & (pts[:, 1] < h)
            center = pts[keep]
        return DriveResult(command, center, lane.center_offset, lane.confidence, bev, lane)
