"""The measured speed table: command % -> cm/s on the real car, at full throttle 0xFF."""

import pytest

from core import car_specs
from core.car_specs import MAX_SPEED_CM_S, speed_cm_s


def test_the_tile_measurements_of_2026_12_20_are_kept():
    assert speed_cm_s(8) == 20.0 and speed_cm_s(20) == 42.0 and speed_cm_s(50) == 74.0


def test_the_motor_breaks_free_between_7_and_8_percent():
    assert speed_cm_s(7) == 7.0 and speed_cm_s(8) == 20.0


def test_the_table_only_grows():
    speeds = [v for _, v in car_specs.SPEED_TABLE]
    assert speeds == sorted(speeds) and len(set(speeds)) == len(speeds)


def test_straight_lines_between_points():
    assert speed_cm_s(25) == pytest.approx((42.0 + 53.0) / 2)


def test_reverse_keeps_the_sign():
    assert speed_cm_s(-10) == -21.0


def test_the_top_is_100_percent():
    assert car_specs.SPEED_TABLE[-1] == (100.0, 91.0)
    assert speed_cm_s(150) == speed_cm_s(100) == MAX_SPEED_CM_S == 91.0
