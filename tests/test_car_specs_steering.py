"""The measured steering (2026-12-15 full-lock circles): wider to the left, slower in turns."""
import math

import pytest

from core import car_specs
from core.car_specs import (MAX_STEER_DEG, MAX_STEER_LEFT_DEG, WHEELBASE_CM, speed_cm_s, steer_deg,
                            turn_speed_cm_s)
from core.controls import byte_to_speed, speed_to_byte


def radius(lock_deg):
    return WHEELBASE_CM / math.tan(math.radians(lock_deg))


def test_full_lock_radius_each_way():
    # rear axle: 15.4 cm to the left, about 11 cm to the right (the circles were 15.5 / 11 at the body)
    assert radius(MAX_STEER_LEFT_DEG) == pytest.approx(15.4, abs=0.3)
    assert radius(MAX_STEER_DEG) == pytest.approx(11.0, abs=0.3)


def test_wheel_to_angle_each_side():
    assert steer_deg(50) == 0.0
    assert steer_deg(100) == pytest.approx(MAX_STEER_DEG)
    assert steer_deg(0) == pytest.approx(-MAX_STEER_LEFT_DEG)
    assert steer_deg(25) == pytest.approx(-MAX_STEER_LEFT_DEG / 2)
    assert steer_deg(75) == pytest.approx(MAX_STEER_DEG / 2)
    assert steer_deg(0, max_right=19.0, max_left=19.0) == pytest.approx(-19.0)


def turn_rate_deg_s(pct, wheel):
    s = steer_deg(wheel)
    return math.degrees(turn_speed_cm_s(pct, s) * math.tan(math.radians(abs(s))) / WHEELBASE_CM)


@pytest.mark.parametrize("wheel", [0, 100])
def test_full_lock_turn_rate_is_the_measured_one(wheel):
    for pct, rate in car_specs.FULL_LOCK_RATE_DEG_S:
        assert turn_rate_deg_s(pct, wheel) == pytest.approx(rate, rel=0.01), (pct, wheel)


def test_straight_speed_unchanged_and_never_faster_in_a_turn():
    for pct in (0, 22, 30, 35, 40, 45, 50, 70, 100):
        assert turn_speed_cm_s(pct, 0.0) == speed_cm_s(pct)
        for s in (-MAX_STEER_LEFT_DEG, -5.0, 5.0, MAX_STEER_DEG):
            assert 0.0 <= turn_speed_cm_s(pct, s) <= speed_cm_s(pct)


def test_half_lock_is_halfway():
    full, straight = turn_speed_cm_s(40, MAX_STEER_DEG), speed_cm_s(40)
    assert turn_speed_cm_s(40, MAX_STEER_DEG / 2) == pytest.approx((full + straight) / 2)


def test_beyond_the_measured_speeds_the_ends_count():
    # above 50 % the share of the straight speed at 50 %; below 30 % the share at 30 %
    share = turn_speed_cm_s(50, MAX_STEER_DEG) / speed_cm_s(50)
    assert turn_speed_cm_s(70, MAX_STEER_DEG) == pytest.approx(share * speed_cm_s(70))
    share30 = turn_speed_cm_s(30, -MAX_STEER_LEFT_DEG) / speed_cm_s(30)
    assert turn_speed_cm_s(25, -MAX_STEER_LEFT_DEG) == pytest.approx(share30 * speed_cm_s(25))


def test_reverse_is_slowed_the_same_way():
    assert turn_speed_cm_s(-40, MAX_STEER_DEG) == pytest.approx(-turn_speed_cm_s(40, MAX_STEER_DEG))


@pytest.mark.parametrize("pct, steer, low, high", [
    (8.0, MAX_STEER_DEG, 22, 26), (8.0, -MAX_STEER_LEFT_DEG, 31, 35),
    (10.0, MAX_STEER_DEG, 59, 65), (10.0, -MAX_STEER_LEFT_DEG, 57, 63)])
def test_the_full_lock_on_the_mat_turns_as_measured(pct, steer, low, high):
    v = turn_speed_cm_s(byte_to_speed(speed_to_byte(pct)), steer, surface="mat")      # as the car gets it
    grip = math.radians(abs(steer) * car_specs.MAT_STEER_SHARE)
    assert low <= math.degrees(v * math.tan(grip) / WHEELBASE_CM) <= high


def test_the_mat_is_as_fast_as_the_tiles_once_the_motor_is_free():
    assert speed_cm_s(10.0, "mat") == pytest.approx(22.0, abs=0.5)      # the phone's video from above


def test_a_throttle_byte_and_the_middle_of_its_speeds():
    for byte in range(0x88, 0x100):
        assert speed_to_byte(byte_to_speed(byte)) == byte if byte > 0x88 else byte_to_speed(byte) == 0.0
    assert byte_to_speed(0x80) == 0.0
    assert byte_to_speed(0x80 - 0x20) == -byte_to_speed(0x80 + 0x20)
    assert speed_to_byte(8.0) == speed_to_byte(8.7) == 0x92


@pytest.mark.parametrize("steer", [0.0, MAX_STEER_DEG, -MAX_STEER_LEFT_DEG])
def test_more_throttle_is_never_slower_on_the_mat(steer):
    speeds = [turn_speed_cm_s(pct / 100, steer, surface="mat") for pct in range(0, 2001)]
    assert all(b >= a - 1e-9 for a, b in zip(speeds, speeds[1:]))
