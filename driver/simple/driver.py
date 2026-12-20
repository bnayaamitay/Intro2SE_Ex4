"""
The simple driver: one camera frame in, one command out, through four stages.

1. lines: typed points on the left edge, the right edge and the dashes (points.py);
2. one path: a chain of center points walked along the road from the car through each
   line's estimate of the center (path.py), with the road width measured where both edges
   show (width.py);
3. one memory: the path carried between frames, moved by our own commands (memory.py);
4. control: pure pursuit on the path (the red point), the speed from its curvature up to
   the far point (blue) (control.py).
When the path is lost and we drove here, the recovery ladder (driver/recovery.py) runs.

Same interface as driver.driver.Driver: step(frame, t) -> DriveResult and forget_motion(cmd).
"""

from __future__ import annotations

import dataclasses
from collections import deque
from typing import Deque, Optional, Tuple

import cv2
import numpy as np

from core.controls import FRAME_HEIGHT, FRAME_WIDTH, WHEEL_CENTER, Command
from driver.birdseye import BirdsEye
from driver.controller import steer_to_wheel, travel_cm_s
from driver.driver import DriveResult
from driver.lane import Confidence, LaneEstimate
from driver.lines import surface_color
from driver.params import Calibration, Params
from driver.recovery import RecoveryLadder
from driver.road_view import RoadView
from driver.simple.control import far_point, far_s, pursuit_curvature, speed_pct, target_point
from driver.simple.memory import PathMemory, move_points
from driver.simple.params import SimpleParams
from driver.simple.path import Path, cm_to_bev, walk_path
from driver.simple.points import DASH, LEFT, RIGHT, Points, center_estimates, find_points, oriented_estimates
from driver.simple.width import RoadWidth, measure_width

KIND_NAMES = ((LEFT, "left"), (RIGHT, "right"), (DASH, "dash"))
SURFACE_RATE = 0.2      # how fast the kept road color follows the view's sample (about 5 frames)
SURFACE_SWITCH_FRAMES = 13   # a far sample this many frames in a row (about 1 s) is a new surface,
                             # not a glance at the floor past a corner (a few frames)
SIDE_MIN_CM = 1.0       # the last path's far end this far to one side tells the road's side


class SimpleDriver:
    def __init__(self, params: Params, camera: Optional[str] = None, simple: Optional[SimpleParams] = None):
        self.params = params
        self.sp = simple or SimpleParams()
        self.birdseye = BirdsEye(params, params.calibration(camera))
        self.memory = PathMemory(self.sp, params)
        self.width = RoadWidth(self.sp)
        self.ladder = RecoveryLadder(params)
        self.last = Command.stop()
        self._last_t: Optional[float] = None
        self._dts: Deque[float] = deque(maxlen=9)
        self._last_path: Optional[Path] = None
        self._last_forward_wheel = float(WHEEL_CENTER)
        self.last_points = Points.empty()
        self._surface: Optional[np.ndarray] = None       # the road color, kept between frames
        self._surface_misses = 0                          # frames in a row whose sample was far from it

    def set_calibration(self, calibration: Calibration) -> None:
        """A new camera calibration (the lens, the mount): the bird's-eye view is rebuilt, and
        the widths measured through the old one are forgotten."""
        self.birdseye = BirdsEye(self.params, calibration)
        self.width.reset()
        self._surface, self._surface_misses = None, 0     # the view moved: take its color afresh

    def forget_motion(self, running: Command) -> None:
        """Someone else drove the car: the memory and the history are not its path any more."""
        self.memory.clear()
        self.ladder.clear_history()
        self.ladder.end()
        self._last_path, self._last_forward_wheel = None, float(WHEEL_CENTER)
        self._surface, self._surface_misses = None, 0     # it may stand on another surface now
        self.last = Command(wheel=running.wheel, speed=max(0.0, running.speed))

    def ran(self, cmd: Command) -> None:
        """The command that really moved the car since the last frame. A replay of a recorded
        drive calls this before each step, so the memory moves as the car did (the video
        does not follow our own commands)."""
        self.last = cmd

    # --- one frame ----------------------------------------------------------------------

    def step(self, frame: np.ndarray, t: float) -> DriveResult:
        h, w = frame.shape[:2]
        small = cv2.resize(frame, (FRAME_WIDTH, FRAME_HEIGHT), interpolation=cv2.INTER_AREA)
        bev, valid = self.birdseye.warp(small)
        dt = t - self._last_t if self._last_t is not None and t > self._last_t else 0.0
        if dt > 0:
            self._dts.append(dt)
        self._last_t = t

        sp = self._sp_now()                     # this frame works with the width kept so far
        self.memory.advance(self.last, dt)                                    # stage 3
        points = find_points(bev, valid, self.params, sp, self.birdseye, self.memory.guide(),   # 1
                             self._road_color(bev, valid))
        self.last_points = points                                             # for tests and tools
        self.width.update(measure_width(points, sp))                          # counts from the next frame
        est, weight = center_estimates(points, sp)                            # stage 2
        cxy, cweight, _ = self.memory.carried()
        path = walk_path(points, cxy, cweight, sp)
        self.memory.store(path)
        seen = path is not None and path.seen_any

        cmd, state, target = self._command(path, seen, t)                     # stage 4 / ladder
        self.last = cmd
        if path is not None:
            self._last_path = path
        return self._result(cmd, state, path, points, est, target, bev, w, h, sp)

    def _road_color(self, bev: np.ndarray, valid: np.ndarray) -> np.ndarray:
        """The road color, kept between frames: this view's sample counts only when it is near
        the kept one (within half the line threshold), and then moves it a little. Past a
        corner at the mat's edge the sample patch shows the floor (sim real_mat, 2026-12-20):
        taken as the road, the whole mat looked like line and no line was found. A far sample
        that lasts SURFACE_SWITCH_FRAMES is a new surface and is taken."""
        seen = surface_color(bev, valid, self.params)
        kept = self._surface
        if kept is None or self._surface_misses >= SURFACE_SWITCH_FRAMES:
            kept, self._surface_misses = seen, 0
        elif np.abs(seen - kept).mean() <= self.params.line_diff_threshold / 2:
            kept, self._surface_misses = (1 - SURFACE_RATE) * kept + SURFACE_RATE * seen, 0
        else:
            self._surface_misses += 1
        self._surface = kept
        return kept

    def _sp_now(self) -> SimpleParams:
        return dataclasses.replace(self.sp, road_width_cm=self.width.value)

    def _frame_dt(self) -> float:
        return float(np.median(self._dts)) if self._dts else 1.0 / 25

    def _road_side(self) -> int:
        if self._last_path is not None:
            far = float(self._last_path.xy[-1, 0])
            if abs(far) >= SIDE_MIN_CM:
                return 1 if far > 0 else -1
        if abs(self._last_forward_wheel - WHEEL_CENTER) >= 0.5:
            return 1 if self._last_forward_wheel > WHEEL_CENTER else -1
        return 1

    def _command(self, path: Optional[Path], seen: bool, t: float):
        """(command, state, target index on the path's samples or None)."""
        if self.ladder.active:
            if self.ladder.step == "wait" and seen:
                self.ladder.end()                                # any road ends the wait
            else:
                step = self.ladder.step
                cmd = self.ladder.frame(seen, t)
                return cmd, (self.ladder.step or step).upper(), None
        if path is None:
            if self.ladder.has_history:                          # we drove here: find the road again
                self.memory.clear()
                cmd = self.ladder.start(t, self._road_side(), back_first=False)
                return cmd, self.ladder.step.upper(), None
            return Command.stop(), "LOST", None
        samples = path.samples()
        ahead = move_points(samples, self.last.wheel, travel_cm_s(self.last, self.params) * self.sp.delay_s,
                            self.params)
        target = target_point(ahead, self.sp.lookahead_cm)
        k = int(np.argmin(np.hypot(*(ahead - np.array(target)).T)))
        cmd = Command(wheel=steer_to_wheel(target, self.params), speed=speed_pct(path, self.sp, pursuit_curvature(target, self.params)))
        self.ladder.remember(cmd, self._frame_dt())
        if cmd.speed > 0:
            self._last_forward_wheel = cmd.wheel
        return cmd, "SEEN" if seen else "MEMORY", (k, target)

    # --- what the result shows ---------------------------------------------------------------

    def _to_frame(self, xy_cm: np.ndarray, w: int, h: int) -> np.ndarray:
        if len(xy_cm) == 0:
            return np.zeros((0, 2))
        px = self.birdseye.bev_to_image(cm_to_bev(self.birdseye, xy_cm))
        return px * np.array([w / FRAME_WIDTH, h / FRAME_HEIGHT])

    def _views(self, path: Optional[Path], points: Points, state: str, w: int, h: int,
               sp: SimpleParams) -> Tuple[RoadView, RoadView]:
        none = np.zeros((0, 2))
        left = right = none
        seen = np.zeros(0, bool)
        if path is not None:
            s = path.samples()
            tangent = np.gradient(s, axis=0) if len(s) > 1 else np.array([[0.0, 1.0]])
            tangent /= np.maximum(np.linalg.norm(tangent, axis=1, keepdims=True), 1e-9)
            normal = np.stack([tangent[:, 1], -tangent[:, 0]], axis=1)    # to the right
            half = normal * sp.road_width_cm / 2
            show = s[:, 1] >= self.birdseye.near_cm                       # in the bird's-eye view
            left, right, seen = (s - half)[show], (s + half)[show], path.seen[show]
        pts = {name: points.xy[points.kind == kind] for kind, name in KIND_NAMES}
        bev = RoadView(cm_to_bev(self.birdseye, left) if len(left) else none,
                       cm_to_bev(self.birdseye, right) if len(right) else none, seen,
                       {k: cm_to_bev(self.birdseye, v) if len(v) else none for k, v in pts.items()}, state)
        image = RoadView(self._to_frame(left, w, h), self._to_frame(right, w, h), seen,
                         {k: self._to_frame(v, w, h) for k, v in pts.items()}, state)
        return image, bev

    def _confidence(self, path: Optional[Path], points: Points, est: np.ndarray, sp: SimpleParams) -> Confidence:
        """From this frame's points that agree with the path (the old drivers' names)."""
        if path is None or not path.seen_any or len(est) == 0:
            return Confidence.LOST
        fwd, back, _ = oriented_estimates(points, sp)                   # either inner side
        used = np.minimum(np.abs(path.offset(fwd)), np.abs(path.offset(back))) <= sp.outlier_cm
        kinds = set(points.kind[used].tolist())
        if {LEFT, RIGHT} <= kinds:
            return Confidence.BOTH_EDGES
        if DASH in kinds:
            return Confidence.DASHES
        return Confidence.ONE_EDGE if kinds else Confidence.LOST

    def _result(self, cmd: Command, state: str, path: Optional[Path], points: Points, est: np.ndarray,
                target, bev: np.ndarray, w: int, h: int, sp: SimpleParams) -> DriveResult:
        image, bev_view = self._views(path, points, state, w, h, sp)
        confidence = self._confidence(path, points, est, sp)
        center_image = center_bev = np.zeros((0, 2))
        target_image = target_cm = offset = far_image = None
        curvature = 0.0
        if path is not None:
            s = path.samples()
            s = s[s[:, 1] >= self.birdseye.near_cm]
            center_bev = cm_to_bev(self.birdseye, s) if len(s) else center_bev
            center_image = self._inside(self._to_frame(s, w, h), w, h)
            curvature = path.max_abs_curvature(0.0, far_s(path, self.sp.far_cm))
            far = self._inside(self._to_frame(far_point(path, self.sp.far_cm)[None], w, h), w, h)
            far_image = (float(far[0, 0]), float(far[0, 1])) if len(far) else None
        if target is not None:
            k, target_cm = target
            drawn = path.samples()[k:k + 1]                      # the same point, not moved ahead
            inside = self._inside(self._to_frame(drawn, w, h), w, h)
            target_image = (float(inside[0, 0]), float(inside[0, 1])) if len(inside) else None
            offset = target_cm[0] / (self.params.bev_width_cm / 2)
        lane = LaneEstimate(center_bev, confidence, offset, target_cm, curvature, sp.road_width_cm)
        return DriveResult(cmd, center_image, offset, confidence, bev, lane, target_image, image, bev_view,
                           far_image)

    @staticmethod
    def _inside(px: np.ndarray, w: int, h: int) -> np.ndarray:
        if len(px) == 0:
            return px
        keep = (px[:, 0] >= 0) & (px[:, 0] < w) & (px[:, 1] >= 0) & (px[:, 1] < h)
        return px[keep]
