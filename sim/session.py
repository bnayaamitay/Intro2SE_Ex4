"""
Everything the broadcast window does, without drawing it: which track and mode,
manual driving from held keys, the menu, pause, restart and recording.

The window (sim/broadcast.py) only turns keys and clicks into actions for this
session and draws what it holds, so all of this can be tested without a screen.
"""

from __future__ import annotations

import re
import time
from collections import deque
from dataclasses import dataclass, replace
from enum import Enum, auto
from pathlib import Path
from typing import Deque, Optional, Tuple, Union

import numpy as np

from core.controls import FRAME_HEIGHT, FRAME_WIDTH, WHEEL_CENTER, WHEEL_MAX, WHEEL_MIN, Command
from driver.driver import DriveResult
from driver.params import Params
from driver.recording import Recorder
from sim.car import ManualCommand
from sim.params import SimParams, read_sim_params, sim_for
from sim.race import Race, StepInfo
from sim.track import load_track

SPEED_STEP = 2.0        # % per frame while W / S is held
WHEEL_STEP = 4.0        # wheel units per frame while A / D is held, and back to straight
FIRST_TRACK = "dark_mat"
MENU_ITEMS = ("Resume", "Restart", "Tracks", "Quit")
TRAIL_FRAMES = 75


@dataclass
class Held:
    """The driving keys held down this frame."""
    faster: bool = False
    slower: bool = False
    left: bool = False
    right: bool = False


class ManualControl:
    """Manual driving: W / S move a speed setting that stays when released (like a
    throttle; below 0 the car reverses), A / D turn the wheel, which goes back to
    straight when released."""

    def __init__(self, sim: SimParams):
        self.sim = sim
        self.wheel = float(WHEEL_CENTER)
        self.speed = 0.0

    def start_from(self, cmd: Command) -> None:
        """Take over from the driver's last command, so the car does not jerk."""
        self.wheel = float(cmd.wheel)
        self.speed = max(-self.sim.reverse_max_pct, min(100.0, float(cmd.speed)))

    def stop(self) -> None:
        """Throttle to 0 (the car was put back on the road, stopped)."""
        self.speed = 0.0

    def update(self, held: Held) -> ManualCommand:
        """One frame: move the settings by the held keys and return the command."""
        if held.faster != held.slower:
            step = SPEED_STEP if held.faster else -SPEED_STEP
            self.speed = max(-self.sim.reverse_max_pct, min(100.0, self.speed + step))
        if held.left != held.right:
            step = WHEEL_STEP if held.right else -WHEEL_STEP
            self.wheel = max(float(WHEEL_MIN), min(float(WHEEL_MAX), self.wheel + step))
        else:
            back = WHEEL_CENTER - self.wheel
            self.wheel += max(-WHEEL_STEP, min(WHEEL_STEP, back))
        return ManualCommand(self.wheel, self.speed)


def _file_safe(name: str) -> str:
    """The name with only ASCII letters, digits, _ and - (OpenCV cannot write to other
    file names on Windows); "track" if nothing is left."""
    return re.sub(r"[^A-Za-z0-9_-]+", "_", name).strip("_") or "track"


def track_after(name: str) -> str:
    """The next track for the T key: dark mat, white board, then long:1, long:2, ...
    (random:<n> goes on to random:<n+1>)."""
    if name == "dark_mat":
        return "white_board"
    for prefix in ("random:", "long:"):
        if name.startswith(prefix) and name[len(prefix):].isdigit():
            return f"{prefix}{int(name[len(prefix):]) + 1}"
    return "long:1"


class Action(Enum):
    TOGGLE_MODE = auto()
    RESTART = auto()
    NEXT_TRACK = auto()
    TOGGLE_RECORD = auto()
    TOGGLE_PAUSE = auto()
    TOGGLE_MENU = auto()
    MENU_UP = auto()
    MENU_DOWN = auto()
    MENU_SELECT = auto()
    QUIT = auto()
    EMERGENCY_STOP = auto()
    TRACKS = auto()             # back to the track screen
    PUSH = auto()               # bump the car: turn it by 40-120 degrees, either way
    CALIBRATE = auto()          # the real car: measure the camera's mount (driver/mount.py)
    TOGGLE_VIEW = auto()        # the inset with what the driver sees from above


# what still works while the menu is open
_MENU_ACTIONS = {Action.TOGGLE_MENU, Action.MENU_UP, Action.MENU_DOWN, Action.MENU_SELECT, Action.QUIT}


class Session:
    """One window's worth of racing: the current race (marshal mode, so leaving the
    road puts the car back), Auto or Manual, the menu, pause and recording."""

    has_track = True            # the window draws the map and the lap chips

    def __init__(self, track: str = FIRST_TRACK, sim: Optional[Union[SimParams, str, dict]] = None,
                 params: Optional[Params] = None, seed: int = 0, out_dir: str = "output",
                 record: bool = False):
        # None: every track's own; a settings file goes on top of it (sim.params.sim_for), as it is now
        self._sim_given = read_sim_params(sim) if isinstance(sim, (str, Path)) else sim
        self.params = params or Params()
        self.seed = seed
        self._rng = np.random.default_rng(seed)     # the bumps
        self.out_dir = out_dir
        self.mode = "auto"
        self.paused = False
        self.menu_open = False
        self.menu_index = 0
        self.quit = False
        self.want_tracks = False    # the window shows the track screen while this is set
        self.show_view = False      # the window draws the driver's bird's-eye inset
        self.menu_items = MENU_ITEMS
        self._recorder: Optional[Recorder] = None
        self._new_race(track)
        if record:
            self._start_recording()

    # --- state read by the window ---------------------------------------------

    @property
    def recording(self) -> bool:
        return self._recorder is not None

    @property
    def fps(self) -> float:
        """Frames per second the window runs at."""
        return self.sim.fps

    @property
    def race_over(self) -> bool:
        return self.race.finished

    @property
    def driver_drives(self) -> bool:
        """The car runs the driver's own commands now."""
        return self.mode == "auto" and not (self.paused or self.menu_open)

    @property
    def clock(self) -> float:
        """Race time in seconds."""
        return self.race.index / self.sim.fps

    @property
    def best_lap(self) -> Optional[float]:
        return min(self.race.lap_times) if self.race.lap_times else None

    @property
    def exits(self) -> int:
        """Times the car has left the road this race."""
        return self.race.exits

    @property
    def score(self) -> float:
        """Laps so far minus the exit penalties."""
        return self.race.result().score

    @property
    def seconds_to_put_back(self) -> Optional[float]:
        """While the car is off the road: seconds until the marshal puts it back."""
        if self.race.off_since is None:
            return None
        return max(0.0, self.sim.return_limit_s - (self.clock - self.race.off_since))

    # --- the race -----------------------------------------------------------------

    def _new_race(self, track: str) -> None:
        self._stop_recording()
        # a restart reuses the loaded track: a saved file may have changed or gone since
        same = getattr(self, "race", None) is not None and track == self.track_name
        loaded = self.race.track if same else load_track(track)
        self.track_name = track
        self.sim = sim_for(loaded, self._sim_given)
        self.race = Race(loaded, self.sim, self.params, seed=self.seed,
                         mode="marshal", control=self._control)
        self.manual = ManualControl(self.sim)
        self.last: Optional[StepInfo] = None
        self.wanted: Union[Command, ManualCommand] = Command.stop()
        self.trail: Deque[Tuple[float, float]] = deque(maxlen=TRAIL_FRAMES)
        self.paused = self.menu_open = False
        self._held = Held()

    def _control(self, result: DriveResult) -> Union[Command, ManualCommand]:
        self.wanted = self.manual.update(self._held) if self.mode == "manual" else result.command
        return self.wanted

    def tick(self, held: Held) -> Optional[StepInfo]:
        """One race frame, unless paused, in the menu, on the track screen or the race is over."""
        if self.paused or self.menu_open or self.want_tracks or self.race_over:
            return None
        self._held = held
        info = self.race.step()
        self.last = info
        self.trail.append((info.state.x, info.state.y))
        if info.put_back and self.mode == "manual":
            self.manual.stop()                  # the marshal put the car back, stopped
        if self._recorder is not None:
            self._recorder.write(info.frame, replace(info.result, command=self.wanted), info.t, info.index)
        return info

    # --- recording ------------------------------------------------------------------

    def _start_recording(self) -> None:
        base = f"{_file_safe(self.race.track.name)}_{self.seed}_{time.strftime('%Y%m%d_%H%M%S')}"
        stem, n = base, 1
        while (Path(self.out_dir) / f"{stem}.csv").exists():   # never overwrite a recording
            n += 1
            stem = f"{base}_{n}"
        self._recorder = Recorder(self.out_dir, stem, self.sim.fps, (FRAME_WIDTH, FRAME_HEIGHT), original=True)

    def _stop_recording(self) -> None:
        if self._recorder is not None:
            self._recorder.close()
            self._recorder = None

    def close(self) -> None:
        """Before the window goes away: finish a running recording."""
        self._stop_recording()

    # --- actions ---------------------------------------------------------------------

    def handle(self, action: Action) -> None:
        if self.menu_open and action not in _MENU_ACTIONS:
            return
        if not self.menu_open and action in (Action.MENU_UP, Action.MENU_DOWN, Action.MENU_SELECT):
            return                                  # the menu keys only work in the menu
        if action == Action.TOGGLE_MODE:
            if self.mode == "auto":
                self.manual.start_from(self.last.result.command if self.last else Command.stop())
                self.mode = "manual"
            else:
                self.race.driver.forget_motion(Command(self.wanted.wheel, self.wanted.speed))
                self.mode = "auto"
        elif action == Action.RESTART:
            self._new_race(self.track_name)
        elif action == Action.NEXT_TRACK:
            self._new_race(track_after(self.track_name))
        elif action == Action.TOGGLE_RECORD:
            if self.recording:
                self._stop_recording()
            else:
                self._start_recording()
        elif action == Action.TOGGLE_VIEW:
            self.show_view = not self.show_view
        elif action == Action.TOGGLE_PAUSE:
            if not self.race_over:
                self.paused = not self.paused
        elif action == Action.TOGGLE_MENU:
            self.menu_open = not self.menu_open
            self.menu_index = 0
        elif action == Action.MENU_UP:
            self.menu_index = (self.menu_index - 1) % len(MENU_ITEMS)
        elif action == Action.MENU_DOWN:
            self.menu_index = (self.menu_index + 1) % len(MENU_ITEMS)
        elif action == Action.MENU_SELECT:
            item = MENU_ITEMS[self.menu_index]
            self.menu_open = False
            if item == "Resume":
                self.paused = False
            elif item == "Restart":
                self.handle(Action.RESTART)
            elif item == "Tracks":
                self.handle(Action.TRACKS)
            elif item == "Quit":
                self.handle(Action.QUIT)
        elif action == Action.QUIT:
            self.quit = True
            self._stop_recording()
        elif action == Action.TRACKS:
            self.want_tracks = True
            self._stop_recording()
        elif action == Action.PUSH:
            if not (self.paused or self.race_over):
                side = 1.0 if self._rng.random() < 0.5 else -1.0
                self.race.push(side * self._rng.uniform(40.0, 120.0))
        elif action == Action.EMERGENCY_STOP:
            self.mode = "manual"
            self.manual.speed, self.manual.wheel = 0.0, float(WHEEL_CENTER)
