"""
The driver: one camera frame in, one driving command (and the lane it used) out.

It knows nothing about files, the camera stream, the simulation or the car, so
all of them can call it the same way:  result = driver.step(frame, t)
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Optional, Tuple

import cv2
import numpy as np

from core.controls import FRAME_HEIGHT, FRAME_WIDTH, Command
from driver.birdseye import BirdsEye
from driver.controller import Controller
from driver.floor_speed import FloorSpeed
from driver.lane import Confidence, LaneEstimate, LaneFinder, extend_to, far_point
from driver.mat import MatColor
from driver.params import Calibration, Params
from driver.road_view import RoadView
from driver.simple.params import SimpleParams
from driver.simple.path import cm_to_bev
from driver.simple.perception import PathFinder
from driver.speed import CarSpeed, SpeedHold
from driver.turn_plan import RIGHT_TURN_DEG, STEER_LAG_S, lock_end, onto_middle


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
    far_image: Optional[Tuple[float, float]] = None      # the far point (the blue dot): a turn ahead shows
                                                         # there first, for the outside line taken early
    uturn_image: Optional[Tuple[float, float]] = None    # an island's tip ahead (a U-turn coming, uturn_cue)
    turned_deg: Optional[float] = None    # the corner turn's angle so far (turn_by_angle), None out of a turn
    yaw_deg: Optional[float] = None       # how far the car turned (+ = right) since the last frame, by its camera,
    way_cm: Optional[float] = None        # ...and how far it drove (speed_hold); None = not measured


class Driver:
    def __init__(self, params: Params, camera: Optional[str] = None):
        self.params = params
        calibration = params.calibration(camera)
        self.birdseye = BirdsEye(params, calibration)
        self.yaw = self._camera_yaw(calibration)   # with turn_by_angle: the car's yaw from its camera
        self.lane_finder = LaneFinder(params, self.birdseye.px_per_cm, self.birdseye.near_cm)
        self.controller = Controller(params)
        self.mat = MatColor(params) if params.mat_color else None   # which lines are on the mat
        self.path_finder = None                  # with along_path: the path along the road (#50)
        if params.along_path:
            self.path_finder = PathFinder(params, SimpleParams(max_turn_deg=params.path_max_turn_deg))
        self.car_speed = CarSpeed(params) if params.speed_hold else None     # the speed it really has...
        self.speed_hold = SpeedHold(params) if params.speed_hold else None   # ...and the throttle that keeps it
        self.floor = self._floor_speed()
        self._sent: Optional[Command] = None     # the last command this driver gave
        self._ran: Optional[Command] = None      # the command that really moved the car (a replay)
        self._last_t: Optional[float] = None

    def set_calibration(self, calibration: Calibration) -> None:
        """A new camera calibration (the lens, the mount): the bird's-eye view is rebuilt."""
        self.birdseye = BirdsEye(self.params, calibration)
        self.yaw = self._camera_yaw(calibration)
        self.lane_finder = LaneFinder(self.params, self.birdseye.px_per_cm, self.birdseye.near_cm)
        self.floor = self._floor_speed()
        if self.path_finder is not None:
            self.path_finder.new_view()

    def _camera_yaw(self, calibration: Calibration):
        """The camera's yaw measurement (driver/yaw.py) for this calibration, or None (turn_by_angle off)."""
        p = self.params
        if not p.turn_by_angle:
            return None
        from driver.yaw import CameraYaw
        return CameraYaw(calibration, p.yaw_deg_px, p.yaw_min_response, p.yaw_max_deg_s, p.yaw_max_gap_s)

    def _floor_speed(self) -> Optional[FloorSpeed]:
        """How far the floor comes nearer in this view (driver/floor_speed.py), or None (speed_hold off)."""
        if not self.params.speed_hold:
            return None
        return FloorSpeed(self.params, self.birdseye.px_per_cm, self.birdseye.near_cm)

    def _measure_speed(self, bev: np.ndarray, valid: np.ndarray, t: float, ran: Command,
                       yaw: Optional[float]) -> Optional[float]:
        """With speed_hold: how far the car drove since the last frame, under the command `ran`. The
        controller hears it, and the throttle learns from it while the car drives by this driver's own commands."""
        if self.car_speed is None:
            return None
        dt = t - self._last_t if self._last_t is not None and t > self._last_t else 0.0
        floor_cm = self.floor.update(bev, valid, dt if dt > 0 else None, yaw, ran.wheel, self.car_speed.cm_s * dt)
        way = self.car_speed.update(ran, dt, yaw, floor_cm) if dt > 0 else 0.0
        if self._ran is not None and self._ran != self._sent:
            self.speed_hold.forget()
        elif dt > 0:
            self.speed_hold.learn(t, dt, self.car_speed)
        self.controller.take_speed(self.car_speed.cm_s, way, self.speed_hold.soon_cm_s(t, dt, self.car_speed))
        return way

    def forget_motion(self, running: Command) -> None:
        """The car was driven by someone else: see Controller.forget_motion."""
        self.controller.forget_motion(running)
        if self.path_finder is not None:
            self.path_finder.forget()
        if self.yaw is not None:
            self.yaw.reset()
        if self.car_speed is not None:
            self.car_speed.reset()
            self.speed_hold.restart()
            self.floor.reset()
        if self.mat is not None:
            self.mat.forget()

    def ran(self, cmd: Command) -> None:
        """The command that really moved the car since the last frame. A replay of a recorded
        drive calls this before each step, so the path memory moves as the car did."""
        self._ran = cmd

    def step(self, frame: np.ndarray, t: float) -> DriveResult:
        """Process one BGR frame of any size, taken at time t (seconds)."""
        h, w = frame.shape[:2]
        small = cv2.resize(frame, (FRAME_WIDTH, FRAME_HEIGHT), interpolation=cv2.INTER_AREA)
        yaw = None
        if self.yaw is not None:
            yaw_dt = t - self._last_t if self._last_t is not None and t > self._last_t else None
            yaw = self.yaw.update(small, yaw_dt)
            self.controller.take_yaw(yaw)
        bev, valid = self.birdseye.warp(small)
        self.lane_finder.pursuit_cm = self.controller.pursuit_cm()
        lines = self.mat.lines(bev, valid) if self.mat is not None else None   # for both finders
        ran = self._ran if self._ran is not None else self.controller.last
        way = self._measure_speed(bev, valid, t, ran, yaw)
        path = None
        if self.path_finder is not None:
            dt = t - self._last_t if self._last_t is not None and t > self._last_t else 0.0
            turning = self.params.turn_dashes_any_angle and (
                self.controller.in_corner or self.controller.in_turn_memory)
            path = self.path_finder.find(bev, valid, self.birdseye, ran, dt, turning,
                                         yaw if self.params.memory_camera_yaw else None, lines, way)
        self._ran = None
        self._last_t = t
        lane = self.lane_finder.find(bev, valid, lines)
        if self.mat is not None:
            self.mat.learn(lane.confidence)
        if path is not None:
            lane = self._with_path(lane, path, t)
            if self.params.path_lock and not self.controller.in_corner:
                lane = self._with_lock_ends(lane, path)
        tip = (self.path_finder.tips.active()
               if self.params.uturn_cue and self.path_finder is not None else None)
        if tip is not None:
            lane = replace(lane, uturn_side=tip.side, uturn_cm=tip.apex[1], uturn_lateral_cm=tip.apex[0],
                           uturn_seen_cm=tip.seen_cm)
        command = self.controller.step(lane, t)
        if self.speed_hold is not None:
            command = self.speed_hold.command(t, command)
        self._sent = command
        if tip is not None and self.controller.in_corner and self.controller.corner_side == tip.side:
            self.path_finder.tips.clear()                # the U-turn's own full lock: the tip did its work

        center = np.zeros((0, 2))
        if len(lane.center_bev):
            center = self._to_frame(lane.center_bev, w, h)
        target = self._cm_to_frame(lane.target_cm, w, h)
        far = self._cm_to_frame(lane.far_point_cm, w, h) if lane.confidence != Confidence.LOST else None
        road_bev = self._road_bev(lane)
        road = RoadView(self._project(road_bev.left, w, h), self._project(road_bev.right, w, h))
        return DriveResult(command, center, lane.center_offset, lane.confidence, bev, lane, target,
                           road, road_bev, far, self._cm_to_frame(tip.apex, w, h) if tip is not None else None,
                           self.controller.turned_deg, yaw, way)

    def _with_lock_ends(self, lane: LaneEstimate, path) -> LaneEstimate:
        """The lane with where a full lock begun now would end, by the path along the road. With path_wait
        by the path moved onto the road's middle as the frame shows it, to the right only by that; and nothing
        when the path runs beside the road that the lane sees well: simulated on real_board2, it followed the
        floor's joints beside the board for 4 frames, and the car locked left on a straight. Beside the road of
        one edge there is no left lock either: simulated on real_board, in a wide right bend with only its outer
        line in view, the path left the road to the left across that line, and the car locked left and left the
        board. At the 27 left locks begun by the path in 11 drives (2026-12-24/25) the lane's steering point lay
        within 1.4 cm of the path."""
        p = self.params
        lag_cm = STEER_LAG_S * max(0.0, self.controller.soon_cm_s())
        if not p.path_wait:
            return replace(lane, left_lock_end_cm=lock_end(path, -1, lag_cm, p))
        width = lane.road_width_cm or self.path_finder.width.value
        beside = (lane.confidence != Confidence.LOST and lane.target_cm is not None
                  and abs(path.offset(np.array([lane.target_cm]))[0]) > width / 2)
        if beside and lane.confidence >= Confidence.DASHES:
            return lane
        middle = onto_middle(path, self.path_finder.last_points, width)
        left = None if beside else lock_end(path if middle is None else middle, -1, lag_cm, p)
        return replace(lane, left_lock_end_cm=left,
                       right_lock_end_cm=lock_end(middle, 1, lag_cm, p, RIGHT_TURN_DEG))

    def _with_path(self, lane: LaneEstimate, path, t: float = 0.0) -> LaneEstimate:
        """The lane with what the path along the road knows better. Always the far point: the
        path follows a turn that leaves the view sideways, which the row-by-row center cannot.
        In a corner turn or the turn memory (the state at this frame's start), with lines seen
        on the path, also the center line, the steering point and the heading: the car looks at
        the road from the side, and the road runs across the view (run 132636: 58% of the time
        at full lock). Where the rows found nothing there, the lane counts as one edge."""
        p = self.params
        ahead = path.xy[path.xy[:, 1] > 0]
        if len(ahead) < 2:
            return lane
        changes = {}
        target = lane.target_cm
        turning = self.controller.in_corner or self.controller.turn_since is not None
        just_out = not (turning and path.seen_any) and self._just_out(lane, extend_to(ahead, p.steer_lookahead_cm), t)
        if (turning and path.seen_any) or just_out:
            if lane.confidence == Confidence.LOST:          # the rows found nothing in a road across the view
                changes.update(confidence=Confidence.ONE_EDGE,
                               road_width_cm=lane.road_width_cm or self.path_finder.width.value)
            target = extend_to(ahead, p.steer_lookahead_cm)
            s_t = float(path.nearest_s(np.array([target]))[0])
            seen = ahead[ahead[:, 1] >= self.birdseye.near_cm]
            changes.update(target_cm=target, heading_deg=math.degrees(float(path.heading_at(s_t))),
                           center_offset=target[0] / (p.bev_width_cm / 2),
                           center_bev=cm_to_bev(self.birdseye, seen) if len(seen) else np.zeros((0, 2)))
            if just_out and p.path_seeds_lane:
                self.lane_finder.seed(cm_to_bev(self.birdseye, seen))   # or it stays on the wrong side
        if target is not None:
            on_path = float(path.nearest_s(np.array([target]))[0])
            far, side = far_point(path.xy, p.far_point_cm, p.far_dir_cm, on_path + p.far_min_gap_cm)
            changes.update(far_point_cm=far, far_side_cm=side)
        return replace(lane, **changes) if changes else lane

    def _just_out(self, lane: LaneEstimate, path_target: Tuple[float, float], t: float) -> bool:
        """Within path_after_corner_s after a corner turn, one edge (or none) putting the road
        more than half a road width to that turn's outer side, where the path does not: the
        path steers. The car comes out of a turn on its outer side, so the road cannot lie
        there: the edge was read as the other side's. Run 162323, 31.5 s, out of a left corner:
        one edge put the road 16.9 cm to the right and the car followed it off the mat, while
        the path had it 6-11 cm to the left. (Using the path for every one-edge frame then
        changed the good runs' commands too much.)"""
        c = self.controller
        if (self.params.path_after_corner_s <= 0 or c._corner_end_t is None
                or not 0 <= t - c._corner_end_t <= self.params.path_after_corner_s
                or lane.confidence > Confidence.ONE_EDGE):
            return False
        half = (lane.road_width_cm or self.path_finder.width.value or 12.0) / 2
        side = c._corner_end_side
        lane_out = lane.target_cm is None or side * lane.target_cm[0] < -half
        return lane_out and side * path_target[0] >= -half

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
        road's width to each side (the width it measured, or the one it starts with)."""
        c = np.asarray(lane.center_bev, float)
        if len(c) < 2:
            return RoadView.empty()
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
        return RoadView(left, right_border)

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
