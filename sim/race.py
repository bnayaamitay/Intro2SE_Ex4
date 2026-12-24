"""
One race: the simulated camera feeds the real driver, the driver's command
moves the simulated car, and the race keeps score.

Each step is one video frame (1/25 s):
  1. the camera takes a picture of where the car is now;
  2. the driver gets the picture from a few frames ago (video delay);
  3. its command reaches the car a frame later (command delay);
  4. the car moves; the race updates progress, laps and off-track.

Leaving the road is an exit: it costs off_track_penalty_laps from the score, and
the race goes on, so the driver may find the road again by itself. An exit ends
after back_on_road_s back on the road (touching the line again before that is the
same exit). Progress only counts on the road. After return_limit_s of an exit,
"headless" ends the race (the car is stuck) and "marshal" puts the car back on
the road where it left, for watching and manual driving.
"""

from __future__ import annotations

import math
from collections import Counter, deque
from dataclasses import dataclass, replace
from typing import Callable, Dict, List, Optional, Union

import numpy as np

from core.controls import Command
from core.lens import load_lens
from driver.camera import Mount, car_calibration
from driver.driver import Driver, DriveResult
from driver.lane import Confidence
from driver.params import Params
from driver.recording import Recorder
from sim.camera import Camera
from sim.car import Car, CarState, ManualCommand
from sim.draw import render_texture
from sim.params import SimParams, sim_for
from sim.track import Track

DRIVER_CAMERA = "car"           # the simulated camera is our car's camera
LOCATE_WINDOW_CM = 40.0


@dataclass
class StepInfo:
    index: int
    t: float
    frame: np.ndarray           # what the driver received (delayed)
    result: DriveResult
    command: Command            # what reached the car this step
    state: CarState
    progress_cm: float
    laps: int
    off_track: bool             # off the road this frame
    exits: int = 0
    off_since: Optional[float] = None   # start of the current exit (None: no exit)
    put_back: bool = False      # the marshal put the car back on the road this frame


@dataclass
class RaceResult:
    laps: int
    progress_laps: float
    lap_times: List[float]
    best_lap: Optional[float]
    exits: int                       # times the car left the road
    stuck: bool                      # headless: not back on the road in time, the race ended
    first_exit_time: Optional[float]
    score: float                     # progress_laps minus the penalty for each exit
    off_track_count: int             # frames off the road
    frames: int
    confidence_shares: Dict[str, float]
    mean_abs_offset: Optional[float]


class Race:
    def __init__(self, track: Track, sim: Optional[SimParams] = None, params: Optional[Params] = None,
                 seed: int = 0, mode: str = "headless",
                 control: Optional[Callable[[DriveResult], Union[Command, ManualCommand]]] = None):
        if mode not in ("headless", "marshal"):
            raise ValueError(f"mode must be 'headless' or 'marshal', got {mode!r}")
        self.track = track
        self.sim = sim_for(track, sim)
        self.params = params or Params()
        self.mode = mode
        self.control = control
        rng = np.random.default_rng(seed)
        self.camera = Camera(self.sim, render_texture(track, self.sim.texture_px_per_cm, seed), rng)
        x, y, h = track.pose_at(track.start_cm)
        self.car = Car(self.sim, CarState(x, y, h), rng, track.surface)
        self.driver = Driver(self.params, DRIVER_CAMERA)
        if self.sim.lens or self.sim.cam_yaw_deg or self.sim.cam_roll_deg:      # as the car window does after key C
            mount = Mount(self.sim.horizon_row, self.sim.cam_yaw_deg, self.sim.cam_roll_deg)
            self.driver.set_calibration(car_calibration(mount, load_lens() if self.sim.lens else None,
                                                        self.sim.cam_height_cm))

        self.index = 0
        self._frames: deque = deque()
        self._commands: deque = deque([Command.stop()] * self.sim.command_delay_frames)
        self._hint, self._last_s, _ = self._locate(np.array([x, y]), None)
        self._progress = 0.0
        self._stop_after: Optional[int] = None
        self.laps = 0
        self.lap_times: List[float] = []
        self._lap_started = 0.0
        self.exits = 0
        self.off_since: Optional[float] = None
        self.stuck = False
        self.first_exit_time: Optional[float] = None
        self.off_track_count = 0
        self._was_off = False
        self._back_frames = 0
        self._exit_s = 0.0
        self._exit_progress = 0.0
        self._confidence: Counter = Counter()
        self._offsets: List[float] = []

    # --- helpers ----------------------------------------------------------------

    def _locate(self, point, hint):
        """(index, s, lateral) within LOCATE_WINDOW_CM of the hint. Beyond the searched
        part of the track the lateral is the distance to its nearest end, so a point
        further along the road than the window is never "on the road"."""
        i, s, lat = self.track.locate(point, hint=hint, window_cm=LOCATE_WINDOW_CM)
        x, y, _ = self.track.pose_at(s)
        dist = math.hypot(point[0] - x, point[1] - y)
        return i, s, math.copysign(max(abs(lat), dist), lat)

    def _follow_off_road(self) -> None:
        """While off the road but still beside it (riding the edge line, a wide turn),
        keep locating the car near where it is, so it can come back there. A car
        further from the road (crossing the floor) leaves the hint where it was."""
        st = self.car.state
        i, _, lat = self._locate(np.array([st.x, st.y]), self._hint)
        if abs(lat) <= self.track.edge_cm(i, lat) + self.track.line_cm / 2 + self.sim.car_length_cm:
            self._hint = i

    def place(self, x: float, y: float, heading: float, progress_cm: Optional[float] = None) -> None:
        """Put the car at a pose, stopped and with straight wheels. With progress_cm,
        also set how far it has driven (used by tests)."""
        self.car.state = CarState(x, y, heading)
        self._hint = None
        if progress_cm is not None:
            self._progress = progress_cm
            self._hint, self._last_s, _ = self._locate(np.array([x, y]), None)

    def _update_progress(self, t: float, came_back: bool = False) -> None:
        """Progress along the track, on the road only: coming back after being off the
        road, a gain is not counted (a shortcut), a loss is."""
        s_state = self.car.state
        self._hint, s, _ = self._locate(np.array([s_state.x, s_state.y]), self._hint)
        length = self.track.length
        delta = (s - self._last_s + length / 2) % length - length / 2
        if came_back:
            delta = min(delta, 0.0)
        self._last_s = s
        self._progress += delta
        done = int(math.floor(self._progress / length))
        if done > self.laps:
            self.lap_times.append(t - self._lap_started)
            self._lap_started = t
            self.laps = done

    def _is_off_track(self) -> bool:
        for corner in self.car.footprint():
            i, _, lat = self._locate(corner, self._hint)
            if abs(lat) > self.track.edge_cm(i, lat) + self.track.line_cm / 2:
                return True
        return False

    def _marshal(self) -> None:
        """Put the car back on the center line where it left the road, stopped."""
        x, y, h = self.track.pose_at(self._exit_s)
        self.place(x, y, h)
        self._hint, self._last_s, _ = self._locate(np.array([x, y]), None)
        self._progress = min(self._progress, self._exit_progress)   # that road is driven again
        self.driver.forget_motion(Command.stop())

    def _judge(self, off: bool, now: float) -> bool:
        """Count exits and apply the time limit; True if the car was put back."""
        sim = self.sim
        if off:
            self.off_track_count += 1
            self._back_frames = 0
            if self.off_since is None:
                self.exits += 1
                self.off_since = now
                self._exit_s = self._last_s
                self._exit_progress = self._progress
                if self.first_exit_time is None:
                    self.first_exit_time = now
        elif self.off_since is not None:
            self._back_frames += 1
            if self._back_frames >= round(sim.back_on_road_s * sim.fps):
                self.off_since = None
        if self.off_since is not None and now - self.off_since >= sim.return_limit_s - 1e-9:
            if self.mode == "headless":
                self.stuck = True
            else:
                self._marshal()
                self.off_since = None
                return True
        return False

    # --- the race ---------------------------------------------------------------

    @property
    def finished(self) -> bool:
        if self.index >= round(self.sim.race_seconds * self.sim.fps):
            return True
        if self.stuck:
            return True
        return self._stop_after is not None and self.laps >= self._stop_after

    def push(self, angle_deg: float) -> None:
        """Turn the car by angle_deg (+ = right), as a bump or a hand would: its place
        and speed stay, and the driver is not told."""
        self.car.state.heading += math.radians(angle_deg)

    def step(self) -> StepInfo:
        """One frame of the race."""
        dt = 1.0 / self.sim.fps
        t = self.index / self.sim.fps
        self._frames.append(self.camera.render(self.car.state, t))
        if len(self._frames) > self.sim.video_delay_frames + 1:
            self._frames.popleft()
        seen = self._frames[0]

        result = self.driver.step(seen, t)
        self._confidence[result.confidence] += 1
        if result.center_offset is not None:
            self._offsets.append(abs(result.center_offset))
        wanted = self.control(result) if self.control is not None else result.command
        if self.control is not None:                 # the driver's memory of the path moves by it
            self.driver.ran(Command(wanted.wheel, wanted.speed))
        self._commands.append(wanted)
        applied = self._commands.popleft()

        self.car.step(applied, dt)
        off = self._is_off_track()
        if not off:
            self._update_progress(t + dt, came_back=self._was_off)
        else:
            self._follow_off_road()
        self._was_off = off
        put_back = self._judge(off, t + dt)
        if put_back:
            self._was_off = False
        info = StepInfo(self.index, t, seen, result, applied, replace(self.car.state),
                        self._progress, self.laps, off, self.exits, self.off_since, put_back)
        self.index += 1
        return info

    def run(self, recorder: Optional[Recorder] = None, stop_after_laps: Optional[int] = None) -> RaceResult:
        """Drive until the race is over; optionally record every frame."""
        self._stop_after = stop_after_laps
        while not self.finished:
            info = self.step()
            if recorder is not None:
                recorder.write(info.frame, info.result, info.t, info.index)
        return self.result()

    def result(self) -> RaceResult:
        frames = max(self.index, 1)
        shares = {c.name: self._confidence[c] / frames for c in Confidence}
        return RaceResult(
            laps=self.laps,
            progress_laps=max(self._progress, 0.0) / self.track.length,
            lap_times=list(self.lap_times),
            best_lap=min(self.lap_times) if self.lap_times else None,
            exits=self.exits,
            stuck=self.stuck,
            first_exit_time=self.first_exit_time,
            score=max(self._progress, 0.0) / self.track.length - self.sim.off_track_penalty_laps * self.exits,
            off_track_count=self.off_track_count,
            frames=self.index,
            confidence_shares=shares,
            mean_abs_offset=float(np.mean(self._offsets)) if self._offsets else None,
        )
