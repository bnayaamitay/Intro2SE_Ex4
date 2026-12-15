"""The simple driver: the four stages and the ladder, frame by frame."""

import math

import numpy as np
import pytest

from core.controls import Command
from driver.birdseye import BirdsEye
from driver.lane import Confidence
from driver.params import Params
from driver.simple.driver import SimpleDriver
from driver.simple.params import SimpleParams
from tests.synth import STYLES, make_bev, render_frame

P = Params()
SP = SimpleParams()
BE = BirdsEye(P, P.calibration("car"))
DT = 0.05


def frame(**kw):
    """A camera frame of a synthetic road. Beyond the drawn scene render_frame shows a gray
    room, whose border would look like a line across the far end of the view: on the real
    floor the mat goes on, so the room takes the floor's color here."""
    kw.setdefault("width_cm", 12.0)
    kw.setdefault("line_cm", 0.6)
    kw.setdefault("outside", "surface")
    img = render_frame(make_bev(P, **kw), BE)
    img[(img == 150).all(axis=2)] = STYLES["dark"][0]
    return img


BLANK = frame(edges=(), dashes=False)


def drive(d, img, n=10, t0=0.0):
    r = None
    for i in range(n):
        r = d.step(img, t0 + i * DT)
    return r


def test_straight_road_drives_straight_and_fast():
    r = drive(SimpleDriver(P, "car"), frame())
    assert r.command.wheel == pytest.approx(50, abs=3)
    assert r.command.speed == SP.max_speed
    assert r.road.state == "SEEN" and r.confidence == Confidence.BOTH_EDGES
    assert r.center_offset == pytest.approx(0.0, abs=0.05)


def test_curve_steers_toward_it():
    R = 30.0
    r = drive(SimpleDriver(P, "car"), frame(center_cm=lambda f: R - math.sqrt(max(R * R - f * f, 0.0))))
    assert r.command.wheel > 55


def test_memory_carries_a_blank_frame():
    d = SimpleDriver(P, "car")
    before = drive(d, frame(), 5)
    r = d.step(BLANK, 5 * DT)
    assert r.road.state == "MEMORY" and r.confidence == Confidence.LOST
    assert r.command.speed > 0 and r.command.wheel == pytest.approx(before.command.wheel, abs=5)
    assert len(r.road.left) > 0 and not r.road.seen.any()


def test_lost_long_enough_starts_the_ladder():
    d = SimpleDriver(P, "car")
    drive(d, frame(), 10)
    for i in range(200):
        r = d.step(BLANK, (10 + i) * DT)
        if r.command.speed < 0:
            break
    assert r.command.speed < 0 and r.road.state == "REWIND"


def test_black_frame_stops_and_draws_nothing():
    r = SimpleDriver(P, "car").step(np.zeros((360, 640, 3), np.uint8), 0.0)
    assert r.command == Command.stop() and r.road.state == "LOST"
    assert len(r.road.left) == 0 and r.target_image is None and r.center_offset is None


def test_road_view_borders_are_a_road_width_apart():
    r = drive(SimpleDriver(P, "car"), frame())
    gap = np.hypot(*(r.road_bev.right - r.road_bev.left).T)
    assert len(gap) > 10
    assert np.allclose(gap, SP.road_width_cm * P.bev_px_per_cm, atol=2)
    assert r.road_bev.seen.mean() > 0.9          # the nearest sliver may come from the memory
    assert {"left", "right", "dash"} <= set(r.road.points)
    assert len(r.road.points["dash"]) > 0


def test_forget_motion_clears_the_memory():
    d = SimpleDriver(P, "car")
    drive(d, frame(), 5)
    d.forget_motion(Command.stop())
    r = d.step(BLANK, 1.0)
    assert r.road.state == "LOST" and r.command == Command.stop()


def test_any_input_size():
    big = np.ascontiguousarray(np.kron(frame(), np.ones((3, 3, 1), np.uint8)))   # 1920 x 1080
    r = drive(SimpleDriver(P, "car"), big)
    xs, ys = r.road.left[:, 0], r.road.left[:, 1]
    assert r.road.state == "SEEN" and xs.max() > 640
    x, y = r.target_image
    assert 0 <= x < 1920 and 0 <= y < 1080
