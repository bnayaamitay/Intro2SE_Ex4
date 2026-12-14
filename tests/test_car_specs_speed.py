"""The measured speed table: command % -> cm/s on the real car."""

import pytest

from core.car_specs import MAX_SPEED_CM_S, speed_cm_s


def test_table_points_are_kept():
    assert speed_cm_s(30) == 3.0 and speed_cm_s(50) == 20.0


def test_dead_zone():
    assert speed_cm_s(10) == 0.0 and speed_cm_s(18) == 0.0


def test_straight_lines_between_points():
    assert speed_cm_s(35) == pytest.approx(7.5)


def test_reverse_keeps_the_sign():
    assert speed_cm_s(-30) == -3.0


def test_above_100_is_100():
    assert speed_cm_s(150) == speed_cm_s(100) == MAX_SPEED_CM_S == 50.0
