"""
The broadcast window's session on the real car: the car's camera instead of the
simulated one, and the commands go to the car instead of to the car model.

It has the attribute names the window reads from a simulator Session (mode,
last, wanted, menu, pause, recording), without a track: no map. Its laps are
counted by the car's own camera (sim/laps.py). The car only moves after a key
press, and stops whenever the program is not looking (pause, menu, old video,
quit).

    session = CarSession(CarCamera().start(), CarLink().start(), count_laps=LapWatch)
"""

from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Callable, Optional, Tuple, Union

import cv2
import numpy as np

from core import car_specs
from core.controls import WHEEL_CENTER, Command
from core.lens import LENS_PATH, Lens, load_lens
from driver.camera import Mount, car_calibration, save_camera
from driver.mount import MountCalibration, road_points
from driver.driver import Driver, DriveResult
from driver.params import Params
from driver.recording import BackgroundRecorder, Recorder
from sim.params import SimParams
from sim.session import Action, Held, ManualControl

CAR_MENU_ITEMS = ("Resume", "Restart", "Quit")
WINDOW_FPS = 30.0       # with no new frame the window's loop waits 1/30 s between two ticks (17-21 a second
                        # with the drawing, 2026-12-23); a new frame wakes it at once (wait_frame)
LONG_OUTAGE_S = 2.0     # no video for this long ends Auto: someone may be walking to the car
_MENU_ACTIONS = {Action.TOGGLE_MENU, Action.MENU_UP, Action.MENU_DOWN, Action.MENU_SELECT, Action.QUIT}
NOTICE_S = 4.0          # how long a notice stays on the window
RATE_S = 2.0            # the frames the driver gets are counted over this long
BATTERY_MEAN_S = 10.0   # the battery shown is about the mean of this long: what the driver learns of it goes up and down
                        # with the turns, and in 12 recorded drives (2026-12-24/25) the icon changed up to 9 times in one
                        # of a minute; steadied so, at most three times, and in all but one drive only downward
SLOW_FPS = 15.0         # fewer a second and the window says so: the simulator drives at 15, slower was never tried


def lens_for_car(path: Union[str, Path] = LENS_PATH) -> Tuple[Optional[Lens], Optional[str]]:
    """The measured lens and, when there is none to use, a line saying why."""
    try:
        lens = load_lens(path)
    except ValueError as exc:
        return None, f"Lens file not used ({exc}): the picture is not corrected"
    if lens is None:
        return None, "No lens file: the picture is not corrected (python -m tools.lens_calibration)"
    return lens, None


@dataclass
class CarStep:
    index: int              # frames driven on since the start (or restart)
    t: float                # when the frame was taken, seconds since the start
    frame: np.ndarray
    result: DriveResult


UNMEASURED = Mount(horizon_row=car_specs.CAMERA_HORIZON_ROW, roll_deg=car_specs.CAMERA_ROLL_DEG)     # the car's camera before key C


class CarSession:
    has_track = False
    fps = WINDOW_FPS
    menu_items = CAR_MENU_ITEMS

    def __init__(self, camera, link, params: Optional[Params] = None, out_dir: str = "output",
                 record: bool = False, clock: Callable[[], float] = time.monotonic,
                 lens: Optional[Lens] = None, count_laps: Optional[Callable] = None):
        """count_laps: makes the lap counter from the driver's Params and Calibration (sim.laps.LapWatch)."""
        self.camera, self.link = camera, link
        self.lens = lens                    # the measured lens (None: a pinhole, as before)
        self.mount = UNMEASURED             # the camera's pitch and yaw (C measures them) and its lean
        self._notice: Optional[str] = None
        self._notice_until = 0.0
        self.params = params or Params()
        self.out_dir = out_dir
        self._clock = clock
        self.mode = "manual"
        self.paused = self.menu_open = self.quit = False
        self.menu_index = 0
        self.show_view = False          # the window draws the driver's bird's-eye inset
        self._want_record = record
        self._recorder: Optional[BackgroundRecorder] = None
        self._rec_size = None
        self.battery: Optional[float] = None    # what the battery is worth (SpeedHold.battery), a mean of the last seconds
        self._battery_t = 0.0
        self.lap_watch = None
        if count_laps is not None:
            try:
                self.lap_watch = count_laps(self.params, car_calibration(self.mount, self.lens))
            except Exception as exc:            # noqa: BLE001  the car drives without its laps counted
                print(f"No lap count: {exc}")
        self._reset()

    def _reset(self) -> None:
        self.driver = Driver(self.params, "car")
        self.driver.set_calibration(car_calibration(self.mount, self.lens))
        self.manual = ManualControl(SimParams())
        self.last: Optional[CarStep] = None
        self._driven: deque = deque()   # (time, camera's index) of the frames of the last RATE_S in Auto
        self._slow_said = False
        self.wanted = Command.stop()
        self._w_blocked = False         # after SPACE, W counts only once it was released
        self._start = self._clock()
        self._seen: Optional[int] = None
        self._count = 0
        self._calibration: Optional[MountCalibration] = None    # C: a second of frames
        self.speed_lock: Optional[float] = None    # digit keys: Auto drives at this speed (%)
        if self.lap_watch is not None:
            self.lap_watch.reset()

    # --- state read by the window ---------------------------------------------

    @property
    def notice(self) -> Optional[str]:
        """A line for the window (a calibration's result), for a few seconds."""
        return self._notice if self._clock() < self._notice_until else None

    def show(self, text: str, seconds: float = NOTICE_S) -> None:
        self._notice, self._notice_until = text, self._clock() + seconds

    @property
    def recording(self) -> bool:
        return self._want_record or self._recorder is not None

    @property
    def laps(self):
        """The laps of this drive (sim.laps.LapState), None when nothing counts them."""
        return self.lap_watch.state if self.lap_watch is not None and self.lap_watch.error is None else None

    @property
    def clock(self) -> float:
        """Seconds since the start (or the last restart)."""
        return self._clock() - self._start

    @property
    def video_age(self) -> Optional[float]:
        """Seconds since the newest frame was taken; None before the first frame."""
        frame = self.camera.latest()
        return None if frame is None else self._clock() - frame.t

    @property
    def no_video(self) -> bool:
        age = self.video_age
        return age is None or age > self.params.memory_timeout_s

    @property
    def driver_drives(self) -> bool:
        """The car runs the driver's own commands now."""
        return self.mode == "auto" and not self._held_still

    @property
    def _held_still(self) -> bool:
        return self.paused or self.menu_open or self.no_video or self._calibration is not None

    @property
    def frame_waiting(self) -> bool:
        """The camera has a newer frame than the last one the driver saw."""
        frame = self.camera.latest()
        return frame is not None and frame.index != self._seen

    # --- one window frame -----------------------------------------------------------

    def wait_frame(self, seconds: float) -> bool:
        """Wait for a frame the driver has not seen, at most this long."""
        return self.camera.wait_newer(self._seen, seconds)

    def tick(self, held: Held) -> Optional[CarStep]:
        """Drive on the newest frame if it is new, and send the command. Returns the
        new frame's step, or None when there was no new frame."""
        frame = self.camera.latest()
        step = None
        if frame is not None and frame.index != self._seen:
            self._seen = frame.index
            t = frame.t - self._start
            step = CarStep(self._count, t, frame.image, self.driver.step(frame.image, t))
            self._count += 1
            self.last = step
        age = self.video_age
        if self.mode == "auto" and age is not None and age > LONG_OUTAGE_S:
            self._to_manual_at_rest()
        if self._w_blocked:
            self._w_blocked = held.faster
            held = replace(held, faster=False)
        if self._calibration is not None:
            self._calibrate_step(step)
        if self._held_still:
            self.wanted = Command.stop()
        elif self.mode == "manual":
            if self.speed_lock is not None and (held.faster or held.slower):
                # a locked speed in Manual: W drives at it at once (and keeps it), S stops,
                # to measure the speeds on a bare floor where Auto finds no road
                self.manual.speed = self.speed_lock if held.faster else 0.0
                held = replace(held, faster=False, slower=False)
            m = self.manual.update(held)
            self.wanted = Command(m.wheel, m.speed)
        else:
            self.wanted = self.last.result.command if self.last is not None else Command.stop()
            if self.speed_lock is not None and self.wanted.speed > 0:
                self.wanted = Command(self.wanted.wheel, self.speed_lock)
        self.link.send(self.wanted)
        self.driver.ran(self.wanted)                 # its memory of the path moves by what really ran
        if step is not None:
            self._watch_rate(frame.t, frame.index)
            if self.recording:
                self._record(step)
            self._count_laps(step)
            if self.driver.speed_hold is not None and self.driver.speed_hold.battery is not None:
                self._feel_battery(frame.t, self.driver.speed_hold.battery)
        return step

    def _feel_battery(self, t: float, worth: float) -> None:
        part = 1.0 if self.battery is None else min(1.0, max(0.0, t - self._battery_t) / BATTERY_MEAN_S)
        self.battery = worth if self.battery is None else self.battery + part * (worth - self.battery)
        self._battery_t = t

    def _count_laps(self, step: CarStep) -> None:
        """Give the lap counter this frame, and print each lap it counted."""
        if self.lap_watch is None:
            return
        before, result = self.lap_watch.state, step.result
        self.lap_watch.offer(step.t, result.bev, result.yaw_deg, result.way_cm, self.driver_drives or self.wanted.speed != 0)
        now = self.lap_watch.state
        if now.laps > before.laps:
            print(f"[{time.strftime('%H:%M:%S')}] lap {now.laps}: {now.last_s:.1f} s (best {now.best_s:.1f} s)")

    def _watch_rate(self, t: float, index: int) -> None:
        """Say once in a drive that the driver gets too few frames, and whether the computer or the
        video is the slow one. On battery its step takes twice as long, and nothing showed it."""
        seen = self._driven
        if seen and t - seen[-1][0] > self.params.memory_timeout_s:
            seen.clear()                                 # the video was gone (no_video): not a slow one
        if not self.driver_drives:
            seen.clear()
            return
        seen.append((t, index))
        while len(seen) > 1 and t - seen[1][0] >= RATE_S:
            seen.popleft()
        span = t - seen[0][0]
        if self._slow_said or self.notice is not None or span < RATE_S or (len(seen) - 1) / span >= SLOW_FPS:
            return
        self._slow_said = True
        driven, sent = (len(seen) - 1) / span, (index - seen[0][1]) / span
        if sent >= SLOW_FPS:
            self.show(f"Slow computer: {driven:.0f} of the camera's {sent:.0f} frames a second. Plug it in, close programs")
        else:
            self.show(f"Slow video: {sent:.0f} frames a second. Bring the computer closer to the car")
        print(f"[{time.strftime('%H:%M:%S')}] {self.notice}")

    # --- a locked speed (to measure the car's speeds) --------------------------------------

    def lock_speed(self, pct: float) -> None:
        """Auto drives at pct % (the driver still steers, and may still stop or back up), so
        a measuring drive holds each speed for whole laps (tools/speed_from_video.py). Lock it
        before M, in Manual, so Auto never starts at the driver's own speed. In Manual, W then
        drives at pct % at once and S stops (tools/tile_odometry.py, on a bare floor). The same value
        again unlocks, and so does restart; SPACE stops the car but keeps the lock."""
        if self.menu_open:
            return
        if self.speed_lock == pct:
            self.speed_lock = None
            self.show("Speed lock off: the driver sets the speed")
        else:
            self.speed_lock = float(pct)
            self.show(f"Speed locked at {pct:.0f} % (same key again: off)")

    # --- [ and ]: the steering byte for straight ------------------------------------------

    def trim_straight(self, step: int) -> None:
        """Move the byte sent for wheel 50 (core.controls.STEERING_BYTE_CENTER) by step, while
        driving, to find where the car really goes straight (2026-12-16: at 0x80, and still at
        0x76, it turned right). Kept inside the locks; lasts until the window closes, so the
        value found goes into core/controls.py by hand."""
        from core import controls
        byte = controls.STEERING_BYTE_CENTER + int(step)
        byte = max(controls.STEERING_BYTE_LEFT + 1, min(controls.STEERING_BYTE_RIGHT - 1, byte))
        controls.STEERING_BYTE_CENTER = byte
        self.show(f"Straight byte 0x{byte:02X} ([ left, ] right)")
        print(f"[{time.strftime('%H:%M:%S')}] straight byte 0x{byte:02X}")

    # --- C: the camera's mount ---------------------------------------------------------

    def _start_calibration(self) -> None:
        if self.no_video:
            self.show("Not calibrated: no video from the car")
        elif self.mode != "manual" or self.wanted.speed != 0:
            self.show("Not calibrated: stop the car first (Manual, standing still)")
        elif self._calibration is None:
            # frames arriving within the camera's delay were taken before the key
            self._calibration = MountCalibration(self.driver.birdseye, self.params, self.lens, self.mount,
                                                 start=self.clock + car_specs.CAMERA_DELAY_S,
                                                 usual_row=car_specs.CAMERA_HORIZON_ROW)
            self.show("Calibrating: keep the car still", seconds=1.5)

    def _calibrate_step(self, step: Optional[CarStep]) -> None:
        cal = self._calibration
        if self.no_video:
            self._calibration = None
            self.show("Not calibrated: the video stopped")
            print(f"[{time.strftime('%H:%M:%S')}] {self.notice}")
            return
        if step is None:
            return
        cal.add(road_points(step.frame, self.driver.birdseye, self.params), step.t)
        if not cal.done(step.t):
            return
        self._calibration = None
        result = cal.result()
        if result.ok:
            self.mount = result.mount
            calibration = car_calibration(self.mount, self.lens)
            self.driver.set_calibration(calibration)
            self.driver.forget_motion(Command.stop())        # its memory was seen through the old view
            if self.lap_watch is not None:
                self.lap_watch.set_calibration(calibration)
            self._save_camera()
            self.show(result.reason)
        else:
            self.show(f"Not calibrated: {result.reason}")
        print(f"[{time.strftime('%H:%M:%S')}] {self.notice} (horizon row {self.mount.horizon_row:.1f}, "
              f"yaw {self.mount.yaw_deg:+.2f} deg)")

    def _save_camera(self) -> None:
        """The camera next to the recording (car_X_camera.json), for its replays."""
        if self._recorder is not None:
            save_camera(Path(self.out_dir) / f"{self._rec_stem}_camera.json", self.mount, self.lens)

    def _to_manual_at_rest(self) -> None:
        self.mode = "manual"
        self.manual.speed, self.manual.wheel = 0.0, float(WHEEL_CENTER)

    # --- recording ------------------------------------------------------------------

    def _record(self, step: CarStep) -> None:
        if self._recorder is not None and self._recorder.error is not None:
            self._end_recording()           # REC off: nothing is being saved
            return
        h, w = step.frame.shape[:2]
        if self._recorder is None:
            base = f"car_{time.strftime('%Y%m%d_%H%M%S')}"
            stem, n = base, 1
            while (Path(self.out_dir) / f"{stem}.csv").exists():   # never overwrite a recording
                n += 1
                stem = f"{base}_{n}"
            self._recorder = BackgroundRecorder(
                Recorder(self.out_dir, stem, car_specs.VIDEO_FPS, (w, h), original=True))
            self._rec_size = (w, h)
            self._rec_stem = stem
            self._save_camera()
        result = replace(step.result, command=self.wanted)
        image = step.frame
        if (w, h) != self._rec_size:                 # the stream changed size: keep the recording's
            rw, rh = self._rec_size
            image = cv2.resize(image, (rw, rh), interpolation=cv2.INTER_AREA)
            k = np.array([rw / w, rh / h])
            target = None if result.target_image is None else tuple(float(v) for v in np.array(result.target_image) * k)
            result = replace(result, center_image=result.center_image * k, target_image=target)
        self._recorder.write(image, result, step.t, step.index)

    def _stop_recording(self) -> None:
        self._want_record = False
        recorder, self._recorder = self._recorder, None
        if recorder is not None:
            recorder.close()

    def _end_recording(self) -> None:
        """Stop the recording during a drive: one that failed is said on the window, and the
        drive goes on."""
        try:
            self._stop_recording()
        except Exception as exc:            # noqa: BLE001  the files, not the car
            self.show(f"Recording failed: {exc}")

    def close(self) -> None:
        """Before the window goes away: stop the car (first), and finish the recording."""
        try:
            self.link.close()
        finally:
            try:
                self._stop_recording()
            finally:
                if self.lap_watch is not None:
                    self.lap_watch.close()

    # --- actions ---------------------------------------------------------------------

    def handle(self, action: Action) -> None:
        if self.menu_open and action not in _MENU_ACTIONS:
            return
        if not self.menu_open and action in (Action.MENU_UP, Action.MENU_DOWN, Action.MENU_SELECT):
            return
        if action == Action.TOGGLE_MODE:
            if self.mode == "auto":
                self.manual.start_from(self.last.result.command if self.last else Command.stop())
                self.mode = "manual"
            else:
                self.driver.forget_motion(self.wanted)
                self.mode = "auto"
                self._driven.clear()
                self._slow_said = False
                if self.mount == UNMEASURED:    # C never measured it (it drives all the same)
                    self.show("Camera angle not measured: stop and press C")
        elif action == Action.EMERGENCY_STOP:
            # the speed lock stays: after SPACE, M again goes on at the locked speed, not at
            # the driver's own (up to 100 %: on the track on 2026-12-16 it started there)
            self._to_manual_at_rest()
            self._w_blocked = True
            self.link.stop()
        elif action == Action.RESTART:
            self._end_recording()
            self.paused = self.menu_open = False
            self._reset()
            self.mode = "manual"
            self.link.stop()
        elif action == Action.TOGGLE_RECORD:
            if self.recording:
                self._end_recording()
            else:
                self._want_record = True
        elif action == Action.TOGGLE_VIEW:
            self.show_view = not self.show_view
        elif action == Action.CALIBRATE:
            self._start_calibration()
        elif action == Action.TOGGLE_PAUSE:
            self.paused = not self.paused
            if not self.paused:
                self._to_manual_at_rest()
        elif action == Action.TOGGLE_MENU:
            self.menu_open = not self.menu_open
            self.menu_index = 0
            if not self.menu_open:
                self._to_manual_at_rest()
        elif action == Action.MENU_UP:
            self.menu_index = (self.menu_index - 1) % len(CAR_MENU_ITEMS)
        elif action == Action.MENU_DOWN:
            self.menu_index = (self.menu_index + 1) % len(CAR_MENU_ITEMS)
        elif action == Action.MENU_SELECT:
            item = CAR_MENU_ITEMS[self.menu_index]
            self.menu_open = False
            self._to_manual_at_rest()
            if item == "Resume":
                self.paused = False
            elif item == "Restart":
                self.handle(Action.RESTART)
            elif item == "Quit":
                self.handle(Action.QUIT)
        elif action == Action.QUIT:
            self.quit = True
            self.close()
        # NEXT_TRACK, TRACKS: there is one real track and no track screen
