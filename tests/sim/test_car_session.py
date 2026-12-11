import csv

import numpy as np

from core.car_link import Frame
from core.controls import Command
from driver.driver import Driver
from driver.params import Params
from sim.car_session import CarSession
from sim.session import Action, Held


class FakeCamera:
    def __init__(self):
        self.frame = None

    def latest(self):
        return self.frame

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


def test_manual_never_reverses():
    s, cam, link, now = setup()
    feed(cam, now, 0)
    for _ in range(30):
        s.tick(Held(slower=True))
    assert link.sent[-1].speed == 0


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


class NoReverseLink(FakeLink):
    allow_reverse = False


class ReverseLink(FakeLink):
    allow_reverse = True


def test_car_session_without_reverse_never_reverses():
    link = NoReverseLink()
    s = drive_then_lose(link)
    assert any(c.speed > 0 for c in link.sent[:25])                      # it drove on the road
    assert all(c.speed >= 0 for c in link.sent)
    assert any(c == Command(wheel=c.wheel, speed=s.params.search_speed) and c.wheel in (0, 100)
               for c in link.sent)


def test_car_session_with_reverse_lets_the_driver_reverse():
    s = CarSession(FakeCamera(), ReverseLink())
    assert s.driver.controller.can_reverse is True
    assert CarSession(FakeCamera(), FakeLink()).driver.controller.can_reverse is False
