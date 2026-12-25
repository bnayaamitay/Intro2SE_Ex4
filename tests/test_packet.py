import importlib.util, pathlib, pytest
from core.controls import Command, byte_to_wheel, wheel_to_byte, speed_to_byte, build_packet

@pytest.mark.parametrize("wheel,byte", [(0, 0x40), (50, 0x75), (100, 0xC0), (60, 132)])
def test_wheel_to_byte(wheel, byte, monkeypatch):
    monkeypatch.setattr(controls, "STEERING_SKIP_DEAD", False)
    assert wheel_to_byte(wheel) == byte

def test_wheel_to_byte_rounds_not_truncates(monkeypatch):
    monkeypatch.setattr(controls, "STEERING_SKIP_DEAD", False)
    assert wheel_to_byte(55.7) == 126  # 117 + 5.7 * 75/50 = 125.55
    assert isinstance(wheel_to_byte(55.7), int)

def test_wheel_reversed():
    assert wheel_to_byte(0, reversed_=True) == 0xC0
    assert wheel_to_byte(100, reversed_=True) == 0x40
    assert wheel_to_byte(50, reversed_=True) == 0x75

@pytest.mark.parametrize("speed,byte", [(0, 0x80), (100, 0xA0), (60, 147)])
def test_speed_to_byte_without_a_floor(speed, byte):
    assert speed_to_byte(speed, max_byte=0xA0, floor_byte=0x80) == byte

def test_speed_to_byte_custom_max():
    assert speed_to_byte(100, max_byte=0xC0) == 0xC0

def test_stop_packet_is_template_with_checksum():
    p = build_packet(Command.stop())
    assert len(p) == 16
    assert p[9] == 0x75 and p[10] == 0x80
    assert p[14] == p[9] ^ p[10] ^ p[11]

def _load_starter():
    path = pathlib.Path(__file__).parent.parent / "starter" / "beginner_car_control.py"
    spec = importlib.util.spec_from_file_location("starter_car", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

@pytest.mark.parametrize("cmd", [Command(), Command(wheel=0, speed=100), Command(wheel=76, speed=33)])
def test_packet_matches_starter_script(cmd):
    starter = _load_starter()  # needs opencv-python installed (it imports cv2)
    expected = starter.build_packet(wheel_to_byte(cmd.wheel), speed_to_byte(cmd.speed))
    assert build_packet(cmd) == bytes(expected)


# --- Calibration edits must take effect (final review fixes) ---------------
import core.controls as controls


def test_calibration_constants_are_read_at_call_time(monkeypatch):
    monkeypatch.setattr(controls, "STEERING_REVERSED", True)
    monkeypatch.setattr(controls, "SPEED_MAX_BYTE", 0xC0)
    packet = build_packet(Command(wheel=0, speed=100))
    assert packet[9] == 0xC0
    assert packet[10] == 0xC0


def test_wheel_90_is_center_even_with_asymmetric_range(monkeypatch):
    monkeypatch.setattr(controls, "STEERING_BYTE_LEFT", 0x48)
    assert wheel_to_byte(0) == 0x48
    assert wheel_to_byte(50) == 0x75
    assert wheel_to_byte(100) == 0xC0
    assert wheel_to_byte(0, reversed_=True) == 0xC0
    assert wheel_to_byte(100, reversed_=True) == 0x48


def test_wheel_90_follows_calibrated_center(monkeypatch):
    monkeypatch.setattr(controls, "STEERING_SKIP_DEAD", False)
    monkeypatch.setattr(controls, "STEERING_BYTE_CENTER", 0x84)
    assert wheel_to_byte(50) == 0x84
    assert wheel_to_byte(0) == 0x40
    assert wheel_to_byte(180) == 0xC0


@pytest.mark.parametrize("speed,byte", [(-500, 0x01), (500, 0xFF)])
def test_speed_to_byte_stays_within_full_throttle_both_ways(speed, byte):
    assert speed_to_byte(speed) == byte


@pytest.mark.parametrize("wheel,byte", [(-30, 0x40), (500, 0xC0)])
def test_wheel_to_byte_stays_within_lock(wheel, byte):
    assert wheel_to_byte(wheel) == byte


# --- The bytes the car's steering does not hear (#55) ----------------------

@pytest.mark.parametrize("asked", [54, 56, 58, 60, 62])
def test_the_car_does_not_hear_a_gentle_turn_to_the_right(asked, monkeypatch):
    monkeypatch.setattr(controls, "STEERING_SKIP_DEAD", False)
    assert byte_to_wheel(wheel_to_byte(asked)) == pytest.approx(53.6, abs=1.2)


@pytest.mark.parametrize("asked", list(range(0, 101, 2)))
def test_so_it_is_sent_the_byte_that_turns_it_as_far_as_asked(asked):
    assert byte_to_wheel(wheel_to_byte(asked)) == pytest.approx(asked, abs=1.1)      # a byte is 0.7 to 2 of the wheel


def test_a_little_more_to_the_right_never_sends_less():
    sent = [wheel_to_byte(w / 4) for w in range(0, 401)]
    assert sent == sorted(sent)


def test_the_ends_and_straight_stay_what_was_measured():
    assert [wheel_to_byte(w) for w in (0, 50, 100)] == [0x40, 0x75, 0xC0]
    assert [byte_to_wheel(b) for b in (0x40, 0x75, 0xC0)] == [0, 50, 100]


def test_negative_speed_always_reverses():
    assert speed_to_byte(-25) < 0x80
    assert speed_to_byte(-100, max_byte=0xA0, floor_byte=0x80) == 0x60
    assert speed_to_byte(-50, max_byte=0xA0, floor_byte=0x80) == 0x70


# --- The speed floor: every positive speed moves the real car (#39) --------

def test_speed_zero_is_stop():
    assert speed_to_byte(0) == 0x80
    assert speed_to_byte(-0.0) == 0x80


def test_smallest_positive_speed_is_the_floor():
    assert speed_to_byte(0.51, max_byte=0xA0, floor_byte=0x88) == 0x88
    assert speed_to_byte(1, max_byte=0xA0, floor_byte=0x88) == 0x88


def test_full_speed_is_max():
    assert speed_to_byte(100, max_byte=0xA0, floor_byte=0x88) == 0xA0


def test_speed_is_monotonic_above_the_floor():
    bytes_ = [speed_to_byte(s, max_byte=0xA0, floor_byte=0x88) for s in range(0, 101)]
    assert bytes_ == sorted(bytes_)
    assert all(0x88 <= b <= 0xA0 for b in bytes_[1:])


def test_reverse_gets_the_mirrored_floor():
    assert speed_to_byte(-0.51, max_byte=0xA0, floor_byte=0x88) == 0x78
    assert speed_to_byte(-100, max_byte=0xA0, floor_byte=0x88) == 0x60


def test_floor_above_max_is_clamped():
    assert speed_to_byte(50, max_byte=0x84, floor_byte=0x88) == 0x84


def test_default_floor_is_read_at_call_time(monkeypatch):
    monkeypatch.setattr(controls, "SPEED_FLOOR_BYTE", 0x90)
    assert speed_to_byte(1, max_byte=0xA0) == 0x90


@pytest.mark.parametrize("speed", [0.4, 0.5, -0.4, -0.5, 1e-9])
def test_a_speed_the_gauge_shows_as_zero_is_stop(speed):
    # The gauge and the overlay show round(speed): "0%" must not crawl at the floor
    # (e.g. Manual after Auto, slowed with S down to 0.4 %).
    assert speed_to_byte(speed, floor_byte=0x88) == 0x80


def test_full_speed_is_the_cars_full_throttle():
    # raised from 0xA0 (2026-12-15): 100 % is the most the car takes
    assert controls.SPEED_MAX_BYTE == 0xFF
    assert speed_to_byte(100) == 0xFF


def test_straight_is_the_byte_the_wheels_point_straight_at():
    # 2026-12-16: the car turned right at wheel 50 (0x80); trimmed on the mat to 0x75. The full
    # locks (19 deg at 0xC0, 13.9 at 0x40) still give about the same degrees per byte both sides
    assert controls.STEERING_BYTE_CENTER == 0x75
    per_byte_right = 19.0 / (0xC0 - controls.STEERING_BYTE_CENTER)
    per_byte_left = 13.9 / (controls.STEERING_BYTE_CENTER - 0x40)
    assert per_byte_right == pytest.approx(per_byte_left, rel=0.05)
