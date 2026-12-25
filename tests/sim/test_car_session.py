import csv
import time

import numpy as np
import pytest

from core.car_link import Frame
from core.controls import Command
from driver.driver import Driver
from driver.params import Params
from driver.recording import BackgroundRecorder
from sim.car_session import CarSession
from sim.laps import LapState
from sim.session import Action, Held


class FakeCamera:
    def __init__(self):
        self.frame = None

    def latest(self):
        return self.frame

    def wait_newer(self, index, timeout_s):
        return self.frame is not None and self.frame.index != index

    def close(self):
        pass


class FakeLink:
    def __init__(self):
        self.sent, self.stops, self.closed = [], 0, False

    def send(self, cmd):
        self.sent.append(cmd)

    def stop(self):
        self.stops += 1

    def close(self):
        self.closed = True


def setup(record=False, tmp=None):
    now = [0.0]
    cam, link = FakeCamera(), FakeLink()
    s = CarSession(cam, link, out_dir=str(tmp or "output"), record=record, clock=lambda: now[0])
    return s, cam, link, now


def feed(cam, now, i, image=None):
    rng = np.random.default_rng(i)          # any 1280x720 picture: only "same as a Driver" is checked
    cam.frame = Frame(i, now[0], image if image is not None else rng.integers(0, 255, (720, 1280, 3), np.uint8))


def test_starts_in_manual_at_rest_and_sends_stop():
    s, cam, link, now = setup()
    feed(cam, now, 0)
    s.tick(Held())
    assert s.mode == "manual" and link.sent[-1] == Command.stop()


def test_auto_sends_the_drivers_command():
    s, cam, link, now = setup()
    s.handle(Action.TOGGLE_MODE)
    ref = Driver(Params(), "car")
    for i in range(5):
        now[0] = i * 0.05
        feed(cam, now, i)
        s.tick(Held())
        expected = ref.step(cam.frame.image, cam.frame.t).command
    assert link.sent[-1] == expected


def test_manual_reverses_below_zero():
    s, cam, link, now = setup()
    feed(cam, now, 0)
    for _ in range(60):
        s.tick(Held(slower=True))
    assert -30.0 <= link.sent[-1].speed < 0


def test_old_frame_stops_and_shows_no_video_then_driving_goes_on():
    s, cam, link, now = setup()
    s.handle(Action.TOGGLE_MODE)
    feed(cam, now, 0)
    s.tick(Held())
    now[0] = 0.6
    s.tick(Held())
    assert s.no_video and link.sent[-1] == Command.stop()
    feed(cam, now, 1)
    assert s.tick(Held()) is not None and not s.no_video and s.mode == "auto"


def test_space_pause_and_menu_stop_and_resume_in_manual_at_rest():
    for open_, close_ in ((Action.TOGGLE_PAUSE, Action.TOGGLE_PAUSE), (Action.TOGGLE_MENU, Action.TOGGLE_MENU)):
        s, cam, link, now = setup()
        s.handle(Action.TOGGLE_MODE)
        feed(cam, now, 0)
        s.handle(open_)
        s.tick(Held())
        assert link.sent[-1] == Command.stop()
        s.handle(close_)
        assert s.mode == "manual" and s.manual.speed == 0
    s, cam, link, now = setup()
    s.handle(Action.TOGGLE_MODE)
    s.handle(Action.EMERGENCY_STOP)
    assert s.mode == "manual" and link.stops == 1


def test_quit_closes_the_link():
    s, cam, link, now = setup()
    s.handle(Action.QUIT)
    assert s.quit and link.closed


def test_recording_has_one_row_per_new_frame_with_the_sent_command(tmp_path):
    s, cam, link, now = setup(record=True, tmp=tmp_path)
    for i in range(4):
        now[0] = i * 0.05
        feed(cam, now, i, None if i != 2 else np.zeros((360, 640, 3), np.uint8))   # one smaller frame
        s.tick(Held())
        s.tick(Held())                                                             # second tick: same frame
    s.close()
    with open(next(tmp_path.glob("car_*.csv")), newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 4 and all(float(r["speed"]) == 0 for r in rows)


def test_close_stops_the_car_even_if_the_recording_fails_to_close():
    import pytest

    class Broken:
        def close(self):
            raise OSError("disk full")

    s, cam, link, now = setup()
    s._recorder = Broken()
    with pytest.raises(OSError):
        s.close()
    assert link.closed


def test_emergency_stop_holds_while_w_is_still_held():
    s, cam, link, now = setup()
    feed(cam, now, 0)
    for _ in range(10):
        s.tick(Held(faster=True))
    s.handle(Action.EMERGENCY_STOP)
    for _ in range(10):
        s.tick(Held(faster=True))
    assert link.sent[-1].speed == 0
    s.tick(Held())                       # W released once
    for _ in range(5):
        s.tick(Held(faster=True))
    assert link.sent[-1].speed > 0


def test_a_long_video_outage_ends_auto():
    s, cam, link, now = setup()
    s.handle(Action.TOGGLE_MODE)
    feed(cam, now, 0)
    s.tick(Held())
    now[0] = 2.1
    s.tick(Held())
    feed(cam, now, 1)
    s.tick(Held())
    assert s.mode == "manual" and link.sent[-1] == Command.stop()


def test_recording_keeps_the_steering_dot_on_its_spot_when_the_stream_changes_size(tmp_path, monkeypatch):
    import sim.car_session as cs
    from dataclasses import replace
    written = []

    class Spy:
        def __init__(self, *a, **k):
            pass

        def write(self, image, result, t, index):
            written.append((image.shape[:2], result))

        def close(self):
            pass

    monkeypatch.setattr(cs, "Recorder", Spy)
    s, cam, link, now = setup(record=True, tmp=tmp_path)
    real = s.driver.step

    def step(image, t):                       # the dot in the middle of whatever frame comes
        h, w = image.shape[:2]
        r = real(image, t)
        return replace(r, center_image=np.array([[w / 2, h / 2]]), target_image=(w / 2, h / 2))

    s.driver.step = step
    for i, size in enumerate(((360, 640), (720, 1280))):       # the stream grows after the first frame
        now[0] = i * 0.05
        feed(cam, now, i, np.zeros((*size, 3), np.uint8))
        s.tick(Held())
    s.close()
    (shape, last) = written[-1]
    assert shape == (360, 640)
    assert np.allclose(last.center_image, [[320, 180]]) and np.allclose(last.target_image, (320, 180))


# --- reverse: only when the link allows it ------------------------------------------

def road_image(params):
    from driver.birdseye import BirdsEye
    from tests.synth import make_bev, render_frame
    return render_frame(make_bev(params), BirdsEye(params, params.calibration("car")))


def drive_then_lose(link, seconds_lost=6.0):
    now = [0.0]
    cam = FakeCamera()
    s = CarSession(cam, link, clock=lambda: now[0])
    s.handle(Action.TOGGLE_MODE)
    road, black = road_image(s.params), np.zeros((720, 1280, 3), np.uint8)
    i = 0
    for image, n in ((road, 20), (black, int(seconds_lost / 0.05))):
        for _ in range(n):
            now[0] = i * 0.05
            feed(cam, now, i, image)
            s.tick(Held())
            i += 1
    return s


def test_car_session_driver_backs_up_when_lost():
    link = FakeLink()
    s = drive_then_lose(link)
    assert any(c.speed > 0 for c in link.sent[:25])                      # it drove on the road
    assert any(c.speed == -s.params.rewind_speed for c in link.sent)      # then backed up


def test_the_driver_is_told_the_command_that_really_ran():
    """In manual (or at rest) the car does not move as the driver wanted: its path memory
    must move by the command that was sent, or a standing car's road slides away."""
    s, cam, link, now = setup()
    told = []
    s.driver.ran = told.append
    feed(cam, now, 0)
    s.tick(Held())
    assert s.mode == "manual" and told[-1] == link.sent[-1] == Command.stop()


# --- the lens and the camera's mount (driver/camera.py) -------------------------------------

def _lens():
    from core.lens import Lens
    K = np.array([[610.0, 0, 640.0], [0, 610.0, 360.0], [0, 0, 1]])
    return Lens((1280, 720), K, np.array([-0.3, 0.1, 0, 0, 0]), 0.4)


def test_the_car_session_builds_the_car_calibration_with_the_lens():
    s = CarSession(FakeCamera(), FakeLink(), lens=_lens())
    assert s.driver.birdseye.lens is not None and s.driver.birdseye.lens.size == (640, 360)
    s.handle(Action.RESTART)
    assert s.driver.birdseye.lens is not None


def test_without_a_lens_the_session_drives_as_today():
    from core import car_specs
    from driver.camera import Mount, car_calibration
    s, cam, link, now = setup()
    ref = Driver(Params(), "car")
    ref.set_calibration(car_calibration(Mount(horizon_row=car_specs.CAMERA_HORIZON_ROW, roll_deg=car_specs.CAMERA_ROLL_DEG)))
    np.testing.assert_allclose(s.driver.birdseye._map_x, ref.birdseye._map_x)


def test_lens_for_car_says_when_there_is_no_lens_file(tmp_path):
    from sim.car_session import lens_for_car
    lens, note = lens_for_car(tmp_path / "camera_lens.json")
    assert lens is None and "No lens file" in note and "lens_calibration" in note


def test_lens_for_car_reports_a_damaged_file(tmp_path):
    from sim.car_session import lens_for_car
    path = tmp_path / "camera_lens.json"
    path.write_text("{oops")
    lens, note = lens_for_car(path)
    assert lens is None and "camera_lens" in note


def test_lens_for_car_reads_a_good_file(tmp_path):
    from core.lens import save_lens
    from sim.car_session import lens_for_car
    path = tmp_path / "camera_lens.json"
    save_lens(_lens(), path)
    lens, note = lens_for_car(path)
    assert lens is not None and note is None


def test_a_notice_shows_for_a_few_seconds():
    s, cam, link, now = setup()
    s.show("hello")
    assert s.notice == "hello"
    now[0] += 5.0
    assert s.notice is None


# --- C: the mount from a straight road --------------------------------------------------------

def _calibrate(s, cam, now, image, seconds=1.5, dt=0.05):
    feed(cam, now, 99, image)                          # the video is on before the key
    s.tick(Held())
    s.handle(Action.CALIBRATE)
    for i in range(int(seconds / dt)):
        now[0] += dt
        feed(cam, now, 100 + i, image)
        s.tick(Held())


def test_c_calibrates_and_rebuilds_the_drivers_view():
    from driver.camera import Mount
    from tests.test_mount import road_frame
    now = [0.0]
    cam, link = FakeCamera(), FakeLink()
    s = CarSession(cam, link, clock=lambda: now[0])
    before = s.driver.birdseye
    _calibrate(s, cam, now, road_frame(Mount(horizon_row=196.0)))
    assert s.notice.startswith("Calibrated: pitch ")
    assert abs(s.mount.horizon_row - 196.0) < 1.0
    assert s.driver.birdseye is not before
    assert all(c == Command.stop() for c in link.sent)
    s.handle(Action.RESTART)
    assert abs(s.mount.horizon_row - 196.0) < 1.0          # a restart keeps the mount


def test_the_window_knows_the_cameras_lean():
    """The camera leans sideways in its housing, the same in 59 drives; C keeps it (it cannot measure it)."""
    from core import car_specs
    from driver.camera import Mount
    from tests.test_mount import road_frame
    now = [0.0]
    cam, link = FakeCamera(), FakeLink()
    s = CarSession(cam, link, clock=lambda: now[0])
    assert s.mount == Mount(horizon_row=car_specs.CAMERA_HORIZON_ROW, roll_deg=car_specs.CAMERA_ROLL_DEG)
    _calibrate(s, cam, now, road_frame(Mount(horizon_row=196.0, roll_deg=car_specs.CAMERA_ROLL_DEG)))
    assert s.notice.startswith("Calibrated") and s.mount.roll_deg == car_specs.CAMERA_ROLL_DEG


def test_c_while_driving_is_refused_and_does_not_move_the_car():
    from tests.test_mount import road_frame
    now = [0.0]
    cam, link = FakeCamera(), FakeLink()
    s = CarSession(cam, link, clock=lambda: now[0])
    feed(cam, now, 0, road_frame())
    s.handle(Action.TOGGLE_MODE)                       # auto
    s.tick(Held())
    sent = len(link.sent)
    s.handle(Action.CALIBRATE)
    assert "still" in s.notice and s.mode == "auto"
    assert len(link.sent) == sent                      # nothing sent by the key itself


def test_auto_says_when_the_cameras_angle_was_not_measured():
    # run 20261223_230502 was driven without C: the camera looked 4.7 rows and 1.6 degrees off
    # what the driver took it to be, and nothing on the window said so
    from driver.camera import Mount
    from tests.test_mount import road_frame
    s, cam, link, now = setup()
    s.handle(Action.TOGGLE_MODE)
    assert s.mode == "auto" and s.notice.endswith("press C")
    s.handle(Action.EMERGENCY_STOP)
    _calibrate(s, cam, now, road_frame(Mount(horizon_row=196.0)))
    now[0] += 10.0
    s.handle(Action.TOGGLE_MODE)
    assert s.mode == "auto" and s.notice is None


def test_the_car_stays_stopped_while_calibrating():
    from tests.test_mount import road_frame
    now = [0.0]
    cam, link = FakeCamera(), FakeLink()
    s = CarSession(cam, link, clock=lambda: now[0])
    feed(cam, now, 0, road_frame())
    s.handle(Action.CALIBRATE)
    now[0] += 0.05
    feed(cam, now, 1, road_frame())
    s.tick(Held(faster=True))
    assert link.sent[-1] == Command.stop()


def test_a_recording_keeps_its_camera_next_to_it(tmp_path):
    from driver.camera import load_camera
    from tests.test_mount import road_frame
    now = [0.0]
    cam, link = FakeCamera(), FakeLink()
    s = CarSession(cam, link, out_dir=str(tmp_path), record=True, clock=lambda: now[0],
                   lens=_lens())
    feed(cam, now, 0, road_frame())
    s.tick(Held())
    path = next(tmp_path.glob("car_*_camera.json"))
    mount, lens = load_camera(path)
    from core import car_specs
    assert mount.horizon_row == car_specs.CAMERA_HORIZON_ROW and lens is not None
    s2 = CarSession(cam, link, out_dir=str(tmp_path / "b"), record=True, clock=lambda: now[0])
    (tmp_path / "b").mkdir()
    feed(cam, now, 1, road_frame())
    s2.tick(Held())
    from driver.camera import Mount
    _calibrate(s2, cam, now, road_frame(Mount(horizon_row=196.0)))
    s2._stop_recording()
    mount, lens = load_camera(next((tmp_path / "b").glob("car_*_camera.json")))
    assert abs(mount.horizon_row - 196.0) < 1.0 and lens is None


def _still_road(s, cam, now, until, start_index=100, dt=0.05):
    from tests.test_mount import road_frame
    from driver.camera import Mount
    image, i = road_frame(Mount(horizon_row=196.0)), start_index
    while now[0] < until - 1e-9:
        now[0] += dt
        feed(cam, now, i, image)
        s.tick(Held())
        i += 1
    return i


def test_c_measures_a_full_second_of_frames_taken_after_the_key():
    from core.car_specs import CAMERA_DELAY_S
    now = [0.0]
    cam, link = FakeCamera(), FakeLink()
    s = CarSession(cam, link, clock=lambda: now[0])
    _still_road(s, cam, now, 0.2, start_index=0)
    s.handle(Action.CALIBRATE)
    pressed = now[0]
    # frames arriving in the camera's delay were taken before the key
    i = _still_road(s, cam, now, pressed + CAMERA_DELAY_S + 0.95)
    assert s.notice.startswith("Calibrating")
    _still_road(s, cam, now, pressed + CAMERA_DELAY_S + 1.1, start_index=i)
    assert s.notice.startswith("Calibrated")


def test_c_without_video_is_refused():
    now = [0.0]
    cam, link = FakeCamera(), FakeLink()
    s = CarSession(cam, link, clock=lambda: now[0])
    s.handle(Action.CALIBRATE)
    assert "video" in s.notice
    _still_road(s, cam, now, 2.0)
    assert not (s.notice or "").startswith("Calibrated")


def test_c_ends_when_the_video_stops():
    now = [0.0]
    cam, link = FakeCamera(), FakeLink()
    s = CarSession(cam, link, clock=lambda: now[0])
    _still_road(s, cam, now, 0.2, start_index=0)
    s.handle(Action.CALIBRATE)
    _still_road(s, cam, now, 0.5)
    for _ in range(20):                                # no new frames for a second
        now[0] += 0.05
        s.tick(Held())
    assert "video" in s.notice and s.notice.startswith("Not calibrated")
    assert link.sent[-1] == Command.stop()


# --- a locked speed, to measure the car's speeds (tools/speed_from_video.py) ---------------

class _StubDriver:
    """Drives at the command it is given; records what it was told ran."""
    speed_hold = None

    def __init__(self, cmd):
        self.cmd, self.told = cmd, []

    def step(self, frame, t):
        from driver.lane import Confidence, LaneEstimate
        from driver.driver import DriveResult
        lane = LaneEstimate(np.zeros((0, 2)), Confidence.BOTH_EDGES, 0.0, None, 0.0, 12.0)
        return DriveResult(self.cmd, np.zeros((0, 2)), 0.0, Confidence.BOTH_EDGES, np.zeros((4, 4, 3), np.uint8), lane)

    def ran(self, cmd):
        self.told.append(cmd)

    def forget_motion(self, cmd):
        pass


def _auto_with(cmd):
    s, cam, link, now = setup()
    s.driver = _StubDriver(cmd)
    s.handle(Action.TOGGLE_MODE)
    return s, cam, link, now


def _tick(s, cam, now, i):
    now[0] = i * 0.05
    feed(cam, now, i)
    s.tick(Held())


def test_a_locked_speed_replaces_the_drivers_speed_and_keeps_its_steering():
    s, cam, link, now = _auto_with(Command(62, 25))
    s.lock_speed(40)
    _tick(s, cam, now, 0)
    assert link.sent[-1] == Command(62, 40)
    assert s.driver.told[-1] == Command(62, 40)          # the driver knows the speed that ran
    assert "40" in s.notice


def test_the_driver_may_still_stop_or_back_up_with_a_locked_speed():
    for speed in (0.0, -20.0):
        s, cam, link, now = _auto_with(Command(50, speed))
        s.lock_speed(60)
        _tick(s, cam, now, 0)
        assert link.sent[-1].speed == speed


def test_the_same_key_again_unlocks_the_speed():
    s, cam, link, now = _auto_with(Command(50, 25))
    s.lock_speed(40)
    s.lock_speed(40)
    _tick(s, cam, now, 0)
    assert link.sent[-1].speed == 25 and s.speed_lock is None
    assert "off" in s.notice


def test_restart_clears_the_locked_speed():
    s, cam, link, now = _auto_with(Command(50, 25))
    s.lock_speed(70)
    s.handle(Action.RESTART)
    assert s.speed_lock is None


def test_space_stops_the_car_but_keeps_the_locked_speed_for_the_next_auto():
    # SPACE, then M again: Auto must start at the locked speed, never at the driver's own
    # (up to 100 %), which is what happened on the track on 2026-12-16
    s, cam, link, now = _auto_with(Command(50, 95))
    s.lock_speed(30)
    s.handle(Action.EMERGENCY_STOP)
    assert s.speed_lock == 30 and s.mode == "manual"
    s.handle(Action.TOGGLE_MODE)
    _tick(s, cam, now, 0)
    assert link.sent[-1].speed == 30


def test_a_speed_locked_in_manual_holds_from_autos_first_frame():
    s, cam, link, now = setup()
    s.driver = _StubDriver(Command(50, 95))
    s.lock_speed(30)
    s.handle(Action.TOGGLE_MODE)
    _tick(s, cam, now, 0)
    assert link.sent[-1].speed == 30


def test_a_locked_speed_does_not_move_the_car_in_manual():
    s, cam, link, now = setup()
    s.lock_speed(50)
    feed(cam, now, 0)
    s.tick(Held())
    assert s.mode == "manual" and link.sent[-1] == Command.stop()


def test_w_in_manual_drives_at_the_locked_speed_and_s_stops():
    # measuring on a bare floor (tools/tile_odometry.py), where Auto finds no road: the
    # user steers, W starts at the locked speed at once and keeps it, S stops
    s, cam, link, now = setup()
    s.lock_speed(30)
    for i, held in enumerate([Held(faster=True), Held(), Held(right=True), Held(slower=True), Held()]):
        now[0] = i * 0.05
        feed(cam, now, i)
        s.tick(held)
        if i < 3:
            assert link.sent[-1].speed == 30
    assert link.sent[-3].wheel > 50
    assert link.sent[-2].speed == 0 and link.sent[-1].speed == 0


def test_the_speed_cannot_be_locked_while_the_menu_is_open():
    s, cam, link, now = setup()
    s.handle(Action.TOGGLE_MENU)
    s.lock_speed(50)
    assert s.speed_lock is None


def test_digit_keys_lock_10_to_100_percent():
    import pygame
    from sim.broadcast import SPEED_KEYS
    assert SPEED_KEYS[pygame.K_1] == 10 and SPEED_KEYS[pygame.K_9] == 90 and SPEED_KEYS[pygame.K_0] == 100


def test_the_straight_byte_is_trimmed_one_byte_at_a_time(monkeypatch):
    from core import controls
    monkeypatch.setattr(controls, "STEERING_BYTE_CENTER", 0x76)
    s, cam, link, now = setup()
    s.trim_straight(-1)
    s.trim_straight(-1)
    assert controls.wheel_to_byte(50) == 0x74          # what the car gets for straight
    assert "0x74" in s.notice
    s.trim_straight(+1)
    assert controls.wheel_to_byte(50) == 0x75


def test_the_straight_byte_stays_inside_the_locks(monkeypatch):
    from core import controls
    monkeypatch.setattr(controls, "STEERING_BYTE_CENTER", controls.STEERING_BYTE_LEFT + 1)
    s, cam, link, now = setup()
    s.trim_straight(-1)
    assert controls.STEERING_BYTE_CENTER == controls.STEERING_BYTE_LEFT + 1


def test_bracket_keys_trim_the_straight():
    import pygame
    from sim.broadcast import TRIM_KEYS
    assert TRIM_KEYS == {pygame.K_LEFTBRACKET: -1, pygame.K_RIGHTBRACKET: +1}


def test_the_period_key_locks_5_percent():
    # since 0xFF the car already moves at 10 % (~15 cm/s, 2026-12-16): 5 % is the slow end
    import pygame
    from sim.broadcast import SPEED_KEYS
    assert SPEED_KEYS[pygame.K_PERIOD] == 5 and SPEED_KEYS[pygame.K_KP_PERIOD] == 5
    assert len(SPEED_KEYS) == 12


# --- the window's loop wakes on a new frame -----------------------------------------------

def test_the_session_waits_for_a_frame_newer_than_the_one_it_drove_on():
    s, cam, link, now = setup()
    asked = []
    cam.wait_newer = lambda index, seconds: asked.append((index, seconds)) or True
    assert s.wait_frame(0.03)
    feed(cam, now, 7)
    s.tick(Held())
    s.wait_frame(0.02)
    assert asked == [(None, 0.03), (7, 0.02)]


def test_the_recording_is_written_in_the_background(tmp_path):
    s, cam, link, now = setup(record=True, tmp=tmp_path)
    feed(cam, now, 0)
    s.tick(Held())
    assert isinstance(s._recorder, BackgroundRecorder)
    s.close()


def _failing_recording(tmp_path, monkeypatch):
    """A session in Auto whose recording fails on its second frame (a full disk)."""
    import sim.car_session as cs

    class Full(cs.Recorder):
        def write(self, frame, result, t, index):
            if index == 1:
                raise OSError("disk full")
            return super().write(frame, result, t, index)

    monkeypatch.setattr(cs, "Recorder", Full)
    s, cam, link, now = setup(record=True, tmp=tmp_path)
    s.handle(Action.TOGGLE_MODE)
    for i in range(2):
        now[0] = i * 0.05
        feed(cam, now, i, np.zeros((360, 640, 3), np.uint8))
        s.tick(Held())
    until = time.monotonic() + 5.0
    while s._recorder.error is None and time.monotonic() < until:
        time.sleep(0.01)
    assert s._recorder.error is not None
    return s, cam, link, now


def test_a_failed_recording_turns_rec_off_and_says_so_while_the_car_drives_on(tmp_path, monkeypatch):
    s, cam, link, now = _failing_recording(tmp_path, monkeypatch)
    now[0] = 0.1
    feed(cam, now, 2, np.zeros((360, 640, 3), np.uint8))
    assert s.tick(Held()) is not None
    assert not s.recording and "disk full" in s.notice
    assert s.mode == "auto" and not s.quit
    s.close()


def test_the_record_and_restart_keys_do_not_end_the_drive_on_a_failed_recording(tmp_path, monkeypatch):
    for action in (Action.TOGGLE_RECORD, Action.RESTART):
        s, cam, link, now = _failing_recording(tmp_path, monkeypatch)
        s.handle(action)                         # before the next frame saw the failure
        assert not s.recording and "disk full" in s.notice
        s.close()


def _drive_auto(s, cam, now, seconds, every, camera_fps):
    """Auto on a frame every `every` seconds of a camera that sends camera_fps; the notices shown."""
    said, end = [], now[0] + seconds
    image = np.zeros((360, 640, 3), np.uint8)
    while now[0] < end:
        now[0] += every
        cam.frame = Frame(int(now[0] * camera_fps + 1e-6), now[0], image)
        s.tick(Held())
        if s.notice and s.notice not in said[-1:]:
            said.append(s.notice)
    return said


def _measured_session():
    from driver.camera import Mount
    s, cam, link, now = setup()
    s.mount = Mount(horizon_row=100.0)              # as after C: no notice about the angle
    return s, cam, now


def test_auto_says_once_when_the_computer_is_too_slow():
    # on battery the driver's step took 35-48 ms instead of 21-25: the drives of 2026-12-23 got a
    # frame every 0.042-0.073 s, and nothing on the window said so
    s, cam, now = _measured_session()
    s.handle(Action.TOGGLE_MODE)
    said = _drive_auto(s, cam, now, 12.0, 0.1, camera_fps=25)
    assert len(said) == 1 and "10 of the camera's 25 frames" in said[0] and "Plug" in said[0]
    s.handle(Action.TOGGLE_MODE)
    s.handle(Action.TOGGLE_MODE)                    # a new drive: said again
    assert len(_drive_auto(s, cam, now, 4.0, 0.1, camera_fps=25)) == 1


def test_auto_says_when_the_video_itself_is_slow():
    s, cam, now = _measured_session()
    s.handle(Action.TOGGLE_MODE)
    said = _drive_auto(s, cam, now, 6.0, 0.1, camera_fps=10)
    assert len(said) == 1 and "video" in said[0] and "10 frames" in said[0]


def test_a_video_that_was_gone_for_a_second_is_not_a_slow_computer():
    # the frames held back come all at once: the camera's count jumps, the driver gets the newest
    s, cam, now = _measured_session()
    s.handle(Action.TOGGLE_MODE)
    assert _drive_auto(s, cam, now, 4.0, 0.04, camera_fps=25) == []
    now[0] += 1.0
    assert _drive_auto(s, cam, now, 4.0, 0.04, camera_fps=25) == [] and s.mode == "auto"
    assert len(_drive_auto(s, cam, now, 4.0, 0.1, camera_fps=25)) == 1    # and a slow one is still told


def test_nothing_is_said_at_the_usual_frame_rate_nor_in_manual():
    s, cam, now = _measured_session()
    assert _drive_auto(s, cam, now, 4.0, 0.1, camera_fps=25) == []      # Manual
    s.handle(Action.TOGGLE_MODE)
    assert _drive_auto(s, cam, now, 6.0, 0.06, camera_fps=25) == []


# --- the laps and the battery --------------------------------------------------------------

class FakeLaps:
    """What the session needs of sim.laps.LapWatch."""

    def __init__(self, params, calibration):
        self.calibrations, self.offers, self.resets, self.closed = [calibration], [], 0, 0
        self.state, self.error = LapState(), None

    def offer(self, t, bev, yaw_deg, way_cm, driving):
        self.offers.append((t, bev, driving))

    def set_calibration(self, calibration):
        self.calibrations.append(calibration)

    def reset(self):
        self.resets += 1
        self.state = LapState()

    def close(self):
        self.closed += 1


def with_laps(count_laps=FakeLaps):
    now = [0.0]
    cam, link = FakeCamera(), FakeLink()
    return CarSession(cam, link, clock=lambda: now[0], count_laps=count_laps), cam, link, now


def test_the_lap_counter_gets_every_frame_and_whether_the_car_drives():
    s, cam, link, now = with_laps()
    for i in range(3):
        now[0] = 0.1 * i
        feed(cam, now, i)
        s.tick(Held())
    s.tick(Held())                                                  # no new frame
    assert [driving for _, _, driving in s.lap_watch.offers] == [False] * 3
    assert s.lap_watch.offers[-1][1] is s.last.result.bev
    s.handle(Action.TOGGLE_MODE)
    feed(cam, now, 3)
    s.tick(Held())
    assert s.lap_watch.offers[-1][2] is True
    s.handle(Action.EMERGENCY_STOP)
    feed(cam, now, 4)
    s.tick(Held())
    assert s.lap_watch.offers[-1][2] is False
    feed(cam, now, 5)
    s.tick(Held(faster=True))                                       # driven by hand
    assert s.lap_watch.offers[-1][2] is True


def test_the_lap_counter_gets_the_cameras_new_calibration():
    from driver.camera import Mount, car_calibration
    from tests.test_mount import road_frame

    s, cam, link, now = with_laps()
    _calibrate(s, cam, now, road_frame(Mount(horizon_row=196.0)))
    assert s.mount.horizon_row == pytest.approx(196.0, abs=1.5)
    assert len(s.lap_watch.calibrations) == 2
    assert s.lap_watch.calibrations[-1] == car_calibration(s.mount, s.lens)


def test_each_lap_is_printed_once(capsys):
    s, cam, link, now = with_laps()
    assert s.laps == LapState()
    s.lap_watch.offer = lambda *a: setattr(s.lap_watch, "state", LapState(1, 21.13, 20.92, "real_mat"))
    for i in range(3):
        feed(cam, now, i)
        s.tick(Held())
    assert capsys.readouterr().out.count("lap 1: 21.1 s (best 20.9 s)") == 1
    assert s.laps.laps == 1


def test_restart_and_quit_reach_the_lap_counter():
    s, cam, link, now = with_laps()
    resets = s.lap_watch.resets
    s.handle(Action.RESTART)
    assert s.lap_watch.resets == resets + 1
    s.handle(Action.QUIT)
    assert s.lap_watch.closed == 1 and link.closed


def test_a_failed_recording_still_ends_the_lap_counter(monkeypatch):
    s, cam, link, now = with_laps()
    monkeypatch.setattr(s, "_stop_recording", lambda: (_ for _ in ()).throw(OSError("disk full")))
    with pytest.raises(OSError):
        s.close()
    assert link.closed and s.lap_watch.closed == 1


def test_without_a_lap_counter_the_car_drives_all_the_same(capsys):
    def broken(params, calibration):
        raise OSError("no memory")

    s, cam, link, now = with_laps(broken)
    assert "No lap count: no memory" in capsys.readouterr().out
    assert s.laps is None
    feed(cam, now, 0)
    assert s.tick(Held()) is not None
    s.handle(Action.RESTART)
    s.close()
    ended, cam, link, now = with_laps()
    ended.lap_watch.error = "the lap counter ended"
    assert ended.laps is None


def test_the_battery_shown_is_a_mean_over_some_seconds():
    """What the driver learns of it goes up and down from turn to turn; a battery does not."""
    s, seen = setup()[0], []
    for i in range(1000):                       # up and down every 2 s, and after 20 s a weaker battery
        s._feel_battery(0.04 * i, (0.5 if i < 500 else -0.5) + (0.2 if i // 50 % 2 else -0.2))
        seen.append(s.battery)
    assert max(seen[300:500]) - min(seen[300:500]) < 0.1
    assert seen[-1] < -0.25


def test_the_battery_is_what_the_driver_last_learned_of_it():
    now = [0.0]
    cam, link = FakeCamera(), FakeLink()
    s = CarSession(cam, link, Params(speed_hold=True), clock=lambda: now[0])
    feed(cam, now, 0)
    s.tick(Held())
    assert s.battery is None
    s.driver.speed_hold.shared, s.driver.speed_hold._learned_s = 0.4, 2.0
    feed(cam, now, 1)
    s.tick(Held())
    assert s.battery == 0.4
    s.handle(Action.RESTART)                    # a new driver knows nothing yet, but it is the same battery
    feed(cam, now, 2)
    s.tick(Held())
    assert s.battery == 0.4
