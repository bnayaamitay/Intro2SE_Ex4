"""The measured speed table: command % -> cm/s on the real car, at full throttle 0xFF."""

import pytest

from core import car_specs
from core.car_specs import MAX_SPEED_CM_S, speed_cm_s
from core.controls import speed_to_byte


def test_the_measuring_drives_of_2026_12_16_are_kept():
    assert speed_cm_s(5) == 2.6 and speed_cm_s(10) == 15.5


def test_the_old_table_counts_at_the_same_throttle_byte():
    # the 0xA0 table's 40 % and 60 % sent the bytes that 8.1 % and 12.1 % send now
    assert speed_to_byte(8.07) == 0x88 + round(40 * 24 / 100)
    assert speed_cm_s(8.07) == pytest.approx(12.0, abs=0.1)
    assert speed_cm_s(12.1) == pytest.approx(25.0, abs=0.1)


def test_dead_zone():
    assert speed_cm_s(2) == 0.0 and speed_cm_s(3.6) == 0.0


def test_straight_lines_between_points():
    assert speed_cm_s(7.5) == pytest.approx(3.0 + (7.5 - 6.05) / (8.07 - 6.05) * 9.0, rel=0.01)


def test_reverse_keeps_the_sign():
    assert speed_cm_s(-10) == -15.5


def test_above_the_measured_top_the_top_counts():
    # nothing above 20 % (the old 100 %) is measured: the table's top holds
    top = car_specs.SPEED_TABLE[-1]
    assert top[0] == pytest.approx(20.2, abs=0.1) and top[1] == 50.0
    assert speed_cm_s(150) == speed_cm_s(100) == speed_cm_s(30) == MAX_SPEED_CM_S == 50.0
