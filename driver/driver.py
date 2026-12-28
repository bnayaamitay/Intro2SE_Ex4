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
from driver.road_view import RoadOnLines, RoadView
from driver.simple.params import SimpleParams
from driver.simple.path import cm_to_bev
from driver.simple.perception import PathFinder
from driver.speed import CarSpeed, SpeedHold, lock_side
from driver.turn_plan import RIGHT_TURN_DEG, STEER_LAG_S, lock_end, onto_middle, runs_straight, turn_end
from driver.yaw import MIN_STEP_S


LOCK_ANSWER_S = 0.25        # this long after a full-lock command the car turns (half of the turn by then, over 56 locks)...
STILL_DEG_S = 15.0          # ...and slower than this it hardly does: at full lock the car turns at 60 to 130 deg/s
ROAD_AHEAD_CM = 26.0        # the overlay draws the road up to this far along it (the lane's center line ends about there)


@dataclass
class DriveResult:
    """What one frame gave: the command, the lane behind it, and what the overlay and the recording show of it."""

    command: Command
    center_image: np.ndarray        # (N, 2) lane center in the input frame's pixels, as drawn: on the dashes seen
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
    """The whole driver for one camera: the lane finder and the controller, and what its Params switch on besides them:
    the path along the road (along_path), the car's yaw from its camera (turn_by_angle), its measured speed and the
    throttle that keeps it (speed_hold), and the mat's own color (mat_color)."""

    def __init__(self, params: Params, camera: Optional[str] = None):
        """camera names one of the calibrations in params (None: the default one)."""
        self.params = params
        calibration = params.calibration(camera)
        self.birdseye = BirdsEye(params, calibration)
        self.yaw = self._camera_yaw(calibration)   # with turn_by_angle: the car's yaw from its camera
        self.lane_finder = LaneFinder(params, self.birdseye.px_per_cm, self.birdseye.near_cm)
        self.road_on_lines = RoadOnLines(params, self.birdseye)     # the road as the overlay draws it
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
        self._lock: Tuple[int, float] = (0, 0.0)     # the wheel has been at full lock to this side for so long (s)

    def set_calibration(self, calibration: Calibration) -> None:
        """A new camera calibration (the lens, the mount): the bird's-eye view is rebuilt."""
        self.birdseye = BirdsEye(self.params, calibration)
        self.yaw = self._camera_yaw(calibration)
        self.lane_finder = LaneFinder(self.params, self.birdseye.px_per_cm, self.birdseye.near_cm)
        self.road_on_lines = RoadOnLines(self.params, self.birdseye)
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

    def _not_seen_turning(self, yaw: Optional[float], dt: Optional[float]) -> bool:
        """With yaw_zero_match: this yaw of nearly nothing is no measurement. The wheel has been at full lock long enough
        for the car to turn, and the match is weak: a plain wall ahead, not a car that stands."""
        ran = self._ran if self._ran is not None else self.controller.last
        side = lock_side(ran.wheel) if ran.speed > 0 else 0
        self._lock = side, (self._lock[1] + (dt or 0.0) if side == self._lock[0] else 0.0)
        return (yaw is not None and side != 0 and self._lock[1] >= LOCK_ANSWER_S and self.yaw.response < self.params.yaw_zero_match
                and abs(yaw) < STILL_DEG_S * max(dt or 0.0, MIN_STEP_S))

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
        self._lock = (0, 0.0)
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

    def step(self, frame: np.ndarray, t: float, draw: bool = True) -> DriveResult:
        """Process one BGR frame of any size, taken at time t (seconds). draw=False leaves out where the overlay
        draws the road: the real car's window adds that (drawn) after the command went out.

            how far the car turned since the last frame, by its camera (turn_by_angle)
            the bird's-eye view, and the lines in it, only those on the mat (mat_color)
            how far the car drove since the last frame, under the command that really ran (speed_hold)
            the path along the road, its memory moved by that turn and that way (along_path)
            the lane, row by row, and into it:
                what the path knows better (_with_path), and whether the road goes straight on far enough (straight_speed)
                where a full lock begun now would end (_with_lock_ends); early in a left lock, where this one ends
                an island's tip ahead (uturn_cue)
            the controller's command for that lane
            its throttle, moved so that the car drives as fast as the command means (speed_hold)
            the full lock to the tip's side has begun: the tip is forgotten
        """
        h, w = frame.shape[:2]
        small = cv2.resize(frame, (FRAME_WIDTH, FRAME_HEIGHT), interpolation=cv2.INTER_AREA)
        yaw = None
        if self.yaw is not None:
            yaw_dt = t - self._last_t if self._last_t is not None and t > self._last_t else None
            yaw = self.yaw.update(small, yaw_dt)
            if self._not_seen_turning(yaw, yaw_dt):
                yaw = None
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
            if self.params.straight_speed > 0:
                lane = replace(lane, straight_ahead=runs_straight(path, self.params.straight_from_cm))
            if self.params.path_lock and not self.controller.in_corner:
                lane = self._with_lock_ends(lane, path)
            elif self.controller.may_open:
                # early in a left lock: where it ends if it goes on (Controller._opened may straighten the wheels)
                width = lane.road_width_cm or self.path_finder.width.value
                middle = onto_middle(path, self.path_finder.last_points, width)
                lane = replace(lane, left_lock_end_cm=turn_end(path if middle is None else middle, -1,
                                                               self.controller.turned_deg, self.params))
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

        result = DriveResult(command, np.zeros((0, 2)), lane.center_offset, lane.confidence, bev, lane,
                             turned_deg=self.controller.turned_deg, yaw_deg=yaw, way_cm=way)
        self._to_draw = (path, tip, small, (w, h))
        return self.drawn(result) if draw else result

    def drawn(self, result: DriveResult) -> DriveResult:
        """The last step's result with what the overlay draws: about 2 ms that no command has to wait for."""
        path, tip, small, (w, h) = self._to_draw
        lane = result.lane
        road_bev = self._road_bev(lane, path, small)
        road = RoadView(*(self._project(line, w, h) for line in (road_bev.left, road_bev.right, road_bev.center)))
        center = road_bev.center if len(road_bev.center) else lane.center_bev
        far = self._cm_to_frame(lane.far_point_cm, w, h, on_center=True) if lane.confidence != Confidence.LOST else None
        return replace(result, center_image=self._to_frame(center, w, h) if len(center) else result.center_image,
                       target_image=self._cm_to_frame(lane.target_cm, w, h, on_center=True), road=road, road_bev=road_bev,
                       far_image=far, uturn_image=self._cm_to_frame(tip.apex, w, h) if tip is not None else None)

    def _with_lock_ends(self, lane: LaneEstimate, path) -> LaneEstimate:
        """The lane with where a full lock begun now would end, by the path along the road. With path_wait
        by the path moved onto the road's middle as the frame shows it, to the right only by that; and nothing
        when the path runs beside the road that the lane sees well: simulated on real_board2, it followed the
        floor's joints beside the board for 4 frames, and the car locked left on a straight. Beside the road of
        one edge there is no left lock either: simulated on real_board, in a wide right bend with only its outer
        line in view, the path left the road to the left across that line, and the car locked left and left the
        board. At the 27 left locks begun by the path in 11 drives (2026-12-24/25) the lane's steering point lay
        within 1.4 cm of the path.

            without path_wait: the left lock's end by the path as it is, and nothing to the right
            beside: the lane's steering point lies more than half a road from the path
            beside, and the lane is seen well (the dashes at least): no answer to either side
            middle: the path moved onto the road's middle, None when the frame does not show it
            to the left: by the middle, else by the path as it is; no answer when beside
            to the right: by the middle alone
        """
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
        at full lock). Where the rows found nothing there, the lane counts as one edge.

            fewer than two points of the path lie ahead of the camera: the lane as it is
            turning with lines seen on the path, or just out of a turn with the road read on the wrong side (_just_out):
                no lane: it is one edge from here on
                the steering point, the heading there and the center line are the path's
                just out, with path_seeds_lane: the lane finder starts its next frame from the path
            there is a steering point (the lane's or the path's): the far point is the path's, some way beyond it
        """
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

    def _cm_to_frame(self, point_cm: Optional[Tuple[float, float]], w: int, h: int,
                     on_center: bool = False) -> Optional[Tuple[float, float]]:
        """A (lateral, forward) cm point -> its pixel in a w x h frame, or None when outside it.
        on_center: a point of the center line, drawn where the overlay draws that line."""
        if point_cm is None:
            return None
        lateral, forward = point_cm
        bev_px = np.array([[self.birdseye.width_px / 2 + lateral * self.birdseye.px_per_cm,
                            self.birdseye.forward_cm_to_row(forward)]])
        if on_center:
            bev_px = self.road_on_lines.with_center(bev_px)
        inside = self._to_frame(bev_px, w, h)
        return (float(inside[0, 0]), float(inside[0, 1])) if len(inside) else None

    def _road_bev(self, lane: LaneEstimate, path, small: np.ndarray) -> RoadView:
        """The road this driver believes in, for the overlay only: the way it goes and the width it measured (or the one
        it starts with), on the lines seen there (driver/road_view.py)."""
        if lane.road_width_cm is not None:
            width_px = lane.road_width_cm * self.birdseye.px_per_cm
        else:
            width_px = self.params.startup_width_frac_of_bev * self.birdseye.width_px
        return self.road_on_lines.view((lane.center_bev, self._along_the_path(lane, path)), width_px, self.lane_finder.ink,
                                       small)

    def _along_the_path(self, lane: LaneEstimate, path) -> np.ndarray:
        """The path along the road, which goes around the corners ahead, in pixels of the bird's-eye view; empty when there
        is none, or the lane is lost."""
        if path is None or len(lane.center_bev) == 0:
            return np.zeros((0, 2))
        ahead = np.flatnonzero(path.xy[:, 1] >= self.birdseye.near_cm)
        if len(ahead) == 0:
            return np.zeros((0, 2))
        back = np.flatnonzero(path.xy[ahead[0]:, 1] < self.birdseye.near_cm)     # where it comes back (a U-turn)
        end = len(path.xy) if len(back) == 0 else ahead[0] + back[0]
        end = min(end, int(np.searchsorted(path.s, path.s[ahead[0]] + ROAD_AHEAD_CM)))
        return cm_to_bev(self.birdseye, path.xy[ahead[0]:end])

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
