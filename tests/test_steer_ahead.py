"""The wheel is chosen for where the car will be when it answers (steer_ahead_s, driver/controller.py)."""
import dataclasses
import math
from collections import deque

import numpy as np
import pytest

from core import car_specs
from core.controls import Command
from driver.controller import Controller, seen_after, steer_to_wheel
from driver.lane import Confidence, LaneEstimate
from driver.params import Params

OFF = dataclasses.replace(Params(), on_mat=True, speed_max=9.2, cap_dashes=9.2, speed_rise_per_frame=20.0)
ON = dataclasses.replace(OFF, steer_ahead_s=0.25)
DT = 0.05
AXLE = OFF.camera_to_rear_axle_cm


def lane(x, y=9.0, heading=0.0, far=False):
    seen = dict(far_point_cm=(x, y + 10.0), far_side_cm=0.0) if far else {}
    return LaneEstimate(np.zeros((5, 2)), Confidence.BOTH_EDGES, x / 40, (x, y), 0.0, 12.0, heading_deg=heading, **seen)


# --- the point as the camera will see it ------------------------------------------------------

def test_a_car_that_drives_on_has_the_point_nearer():
    assert seen_after((2.0, 9.0), (0.0, 3.0, 0.0), OFF) == pytest.approx((2.0, 6.0))
    assert seen_after((2.0, 9.0), (0.0, 0.0, 0.0), OFF) == pytest.approx((2.0, 9.0))


def test_a_car_that_turns_right_has_the_point_farther_to_the_left():
    turn = math.radians(10.0)
    x, y = seen_after((0.0, 9.0), (0.0, 0.0, turn), OFF)             # about its rear axle
    assert (x, y + AXLE) == pytest.approx((-(9.0 + AXLE) * math.sin(turn), (9.0 + AXLE) * math.cos(turn)))


def test_a_point_on_the_cars_own_circle_stays_on_it():
    r, wheel = 40.0, None
    on_circle = lambda a: (r - r * math.cos(a), r * math.sin(a) - AXLE)
    moved = 0.1                                                     # rad along the circle, to the right
    move = (r - r * math.cos(moved), r * math.sin(moved), moved)
    before, after = steer_to_wheel(on_circle(0.32), OFF), steer_to_wheel(seen_after(on_circle(0.32), move, OFF), OFF)
    assert after == pytest.approx(before, abs=0.05)


# --- the controller -----------------------------------------------------------------------------

def test_without_it_nothing_changes_and_a_standing_car_steers_as_ever():
    a, b = Controller(OFF), Controller(ON)
    for i in range(20):
        b.take_speed(0.0, 0.0)
        assert a.step(lane(1.5), i * DT).wheel == pytest.approx(b.step(lane(1.5), i * DT).wheel)


@pytest.mark.parametrize("far", [False, True])       # with the far point the wheel is chosen on another line of the code
def test_the_turn_the_car_already_has_is_allowed_for(far):
    a, b = (Controller(dataclasses.replace(p, far_point=far)) for p in (OFF, ON))
    for c in (a, b):
        for i in range(20):
            c.take_speed(18.0, 18.0 * DT)
            c.step(lane(3.0 if i < 19 else 0.0, 13.5, far=far), i * DT)
    assert a.last.wheel == pytest.approx(50.0)
    assert b.last.wheel < 45.0                                      # it still turns right: back to the left


def test_the_steering_point_moves_ahead_with_the_measured_speed():
    c = Controller(ON)
    assert c.pursuit_cm() == ON.steer_lookahead_cm
    c.take_speed(20.0, 1.0)
    assert c.pursuit_cm() == pytest.approx(ON.steer_lookahead_cm + 0.25 * 20.0)
    c.take_speed(200.0, 10.0)
    assert c.pursuit_cm() == ON.steer_lookahead_max_cm


def test_someone_elses_drive_is_not_in_it():
    c = Controller(ON)
    for i in range(10):
        c.take_speed(18.0, 18.0 * DT)
        c.step(lane(3.0), i * DT)
    c.forget_motion(Command(50.0, 8.0))
    c.take_speed(18.0, 18.0 * DT)
    c.step(lane(0.0), 10 * DT)
    assert c.last.wheel == pytest.approx(50.0)


def drive_back_to_the_line(params, cm_s, off_cm=2.0, late_s=0.25, seconds=6.0):
    """A car beside a straight line whose wheels answer late_s after the picture: its distance from the line."""
    c, x, heading, late, out = Controller(params), off_cm, 0.0, deque([50.0] * round(late_s / DT)), []
    for i in range(int(seconds / DT)):
        c.take_speed(cm_s, cm_s * DT)
        ahead = c.pursuit_cm()
        # the point of the line that lies `ahead` from the camera, as the camera sees it
        dx, dy = -(x + AXLE * math.sin(heading)), ahead
        lateral = dx * math.cos(heading) - dy * math.sin(heading)
        forward = dx * math.sin(heading) + dy * math.cos(heading)
        late.append(c.step(lane(lateral, forward, -math.degrees(heading)), i * DT).wheel)
        steer = math.radians(car_specs.steer_deg(late.popleft(), params.max_steer_deg, params.max_steer_left_deg))
        heading += cm_s * DT / params.wheelbase_cm * math.tan(steer)
        x += cm_s * DT * math.sin(heading)
        out.append(x)
    return np.array(out)


@pytest.mark.parametrize("cm_s", [10.0, 20.0, 25.0])
def test_a_fast_car_comes_back_to_the_line_without_weaving(cm_s):
    way = drive_back_to_the_line(ON, cm_s)
    assert way.min() > -0.5                                         # not over it by more than 5 mm
    assert np.abs(way[-20:]).max() < 0.1


def test_without_it_the_same_car_weaves():
    assert drive_back_to_the_line(OFF, 25.0).min() < -1.0
