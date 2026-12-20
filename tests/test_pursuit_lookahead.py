import dataclasses
import math

import numpy as np
import pytest

from core.car_specs import speed_cm_s
from core.controls import Command
from driver.birdseye import BirdsEye
from driver.controller import Controller
from driver.driver import Driver
from driver.lane import LaneFinder
from tests.synth import make_bev, render_frame
from tests.traced_world import traced_params

P = traced_params()
BASE = P.steer_lookahead_cm


def controller(k, speed, cap=25.0):
    c = Controller(dataclasses.replace(P, steer_lookahead_per_speed_s=k, steer_lookahead_max_cm=cap))
    c.last = Command(wheel=50.0, speed=speed)
    return c


def test_lookahead_is_the_base_when_off_or_stopped():
    assert controller(0.0, 70.0).pursuit_cm() == BASE
    assert controller(0.2, 0.0).pursuit_cm() == BASE


def test_lookahead_grows_with_speed_and_is_capped():
    assert controller(0.2, 70.0, cap=40.0).pursuit_cm() == pytest.approx(BASE + 0.2 * speed_cm_s(70.0))
    assert controller(1.0, 70.0, cap=40.0).pursuit_cm() == 40.0


def test_look_ahead_uses_the_measured_speed():
    # at 8 % the real car does 20 cm/s (core/car_specs.py), not 8 % of its top speed (7.3)
    assert controller(0.2, 8.0, cap=40.0).pursuit_cm() == pytest.approx(BASE + 0.2 * 20.0)


def test_cap_below_the_base_keeps_the_base():
    assert controller(0.2, 70.0, cap=5.0).pursuit_cm() == BASE


def test_reverse_does_not_grow_it():
    assert controller(0.2, -25.0).pursuit_cm() == BASE


@pytest.mark.parametrize("given,expected", [(30.0, 30.0), (None, BASE)])
def test_finder_target_uses_the_given_distance(given, expected):
    lf = LaneFinder(P, 4.0, P.bev_near_cm)
    lf.pursuit_cm = given
    img = make_bev(P, style="white")
    valid = np.ones(img.shape[:2], bool)
    for _ in range(3):
        est = lf.find(img, valid)
    assert math.hypot(*est.target_cm) == pytest.approx(expected, abs=1.0)


def test_driver_hands_it_over():
    p = dataclasses.replace(P, steer_lookahead_per_speed_s=0.2, steer_lookahead_max_cm=40.0)
    d = Driver(p)
    frame = render_frame(make_bev(p, style="white"), BirdsEye(p, p.calibration()))
    d.controller.last = Command(wheel=50.0, speed=70.0)
    wanted = d.controller.pursuit_cm()
    result = d.step(frame, 0.0)
    assert d.lane_finder.pursuit_cm == pytest.approx(wanted)
    assert math.hypot(*result.lane.target_cm) == pytest.approx(wanted, abs=1.5)


@pytest.mark.parametrize("key,value", [("steer_lookahead_per_speed_s", -0.1), ("steer_lookahead_max_cm", 0)])
def test_lookahead_params_are_checked(tmp_path, key, value):
    import json
    from driver.params import load_params
    path = tmp_path / "p.json"
    path.write_text(json.dumps({key: value}), encoding="utf-8")
    with pytest.raises(ValueError):
        load_params(path)
