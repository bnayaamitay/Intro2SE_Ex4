"""The driver knows the measured car: a wider left lock and a slower car in a turn."""
from dataclasses import replace

import pytest

from core import car_specs
from core.controls import Command
from driver.controller import Controller, steer_to_wheel, travel_cm_s
from driver.params import Params
from sim.params import SimParams, old_car_driver, old_speed_params


def test_driver_knows_the_left_lock():
    assert Params().max_steer_left_deg == car_specs.MAX_STEER_LEFT_DEG
    assert Params().turn_slowdown is True


def test_sim_and_driver_agree_on_the_left_lock():
    assert SimParams().max_steer_left_deg == Params().max_steer_left_deg


def test_old_car_driver_params_match_the_old_sim_car():
    sim, drv = old_speed_params(), old_car_driver()
    assert (drv.max_steer_deg, drv.max_steer_left_deg) == (sim.max_steer_deg, sim.max_steer_left_deg)
    assert drv.turn_slowdown is sim.turn_slowdown is False


def test_old_car_driver_keeps_the_other_settings():
    p = replace(Params(), steer_gain=2.5)
    assert old_car_driver(p).steer_gain == 2.5


@pytest.mark.parametrize("x", [-6.0, 6.0])
def test_wheel_asks_for_the_pursuit_angle_on_each_side(x):
    """Not past the lock: the wheel gives the car the angle pure pursuit wants, on
    either side, although the left lock is smaller."""
    import math
    p = Params()
    y = 40.0 + p.camera_to_rear_axle_cm
    want = math.degrees(math.atan(2 * p.wheelbase_cm * x / (x * x + y * y)))
    wheel = steer_to_wheel((x, 40.0), p)
    assert car_specs.steer_deg(wheel, p.max_steer_deg, p.max_steer_left_deg) == pytest.approx(want)


def test_left_wheel_goes_further_for_the_same_angle():
    p = Params()
    right = steer_to_wheel((6.0, 40.0), p) - 50.0
    left = 50.0 - steer_to_wheel((-6.0, 40.0), p)
    assert left == pytest.approx(right * p.max_steer_deg / p.max_steer_left_deg)


@pytest.mark.parametrize("wheel, sign", [(0.0, -1.0), (100.0, 1.0)])
@pytest.mark.parametrize("pct, rate", [(30.0, 10.0), (40.0, 21.0), (50.0, 45.0)])
def test_own_yaw_at_full_lock_is_the_measured_rate(wheel, sign, pct, rate):
    c = Controller(Params())
    c.last = Command(wheel=wheel, speed=pct)
    assert c._own_yaw(1.0) == pytest.approx(sign * rate, rel=0.01)


def test_travel_straight_is_the_straight_speed():
    assert travel_cm_s(Command(wheel=50.0, speed=40.0), Params()) == car_specs.speed_cm_s(40.0)


@pytest.mark.parametrize("wheel", [0.0, 100.0])
def test_travel_in_a_turn_is_slower(wheel):
    p = Params()
    got = travel_cm_s(Command(wheel=wheel, speed=40.0), p)
    lock = p.max_steer_deg if wheel > 50 else -p.max_steer_left_deg
    assert got == pytest.approx(car_specs.turn_speed_cm_s(40.0, lock))
    assert got < car_specs.speed_cm_s(40.0)


def test_travel_without_slowdown_is_the_straight_speed():
    p = replace(Params(), turn_slowdown=False)
    assert travel_cm_s(Command(wheel=0.0, speed=40.0), p) == car_specs.speed_cm_s(40.0)
