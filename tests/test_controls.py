import math, pytest
from core.controls import Command, overlay_text, csv_row, CSV_COLUMNS

def test_defaults_are_straight_and_stopped():
    assert Command() == Command(wheel=50, speed=0) == Command.stop()

@pytest.mark.parametrize("wheel,expected", [(-30, 0), (500, 100), (45, 45)])
def test_wheel_is_clamped(wheel, expected):
    assert Command(wheel=wheel).wheel == expected

@pytest.mark.parametrize("speed,expected", [(-5, -5), (-50, -30), (150, 100), (60, 60)])
def test_speed_is_clamped(speed, expected):
    assert Command(speed=speed).speed == expected

@pytest.mark.parametrize("bad", [math.nan, math.inf, -math.inf])
def test_non_finite_values_raise(bad):
    with pytest.raises(ValueError):
        Command(wheel=bad)
    with pytest.raises(ValueError):
        Command(speed=bad)

def test_default_command_is_straight():
    assert Command().wheel == 50

def test_overlay_text_matches_assignment_format():
    assert overlay_text(Command(wheel=55, speed=60)) == ("Wheel: 55%", "Speed: 60%")

def test_csv_row_has_exact_columns():
    row = csv_row(1.5, 45, Command(wheel=55, speed=60), center_offset=-0.25)
    assert tuple(row) == CSV_COLUMNS == ("time", "frame", "wheel", "speed", "center_offset")
    assert row == {"time": 1.5, "frame": 45, "wheel": 55, "speed": 60, "center_offset": -0.25}

def test_csv_row_missing_center_is_empty_not_zero():
    assert csv_row(0.0, 0, Command())["center_offset"] == ""

def test_csv_row_rejects_non_finite_center():
    with pytest.raises(ValueError):
        csv_row(0.0, 0, Command(), center_offset=math.nan)

def test_overlay_text_shows_reverse():
    assert overlay_text(Command(wheel=50, speed=-25)) == ("Wheel: 50%", "Speed: -25%")
