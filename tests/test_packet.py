import importlib.util, pathlib, pytest
from core.controls import Command, wheel_to_byte, speed_to_byte, build_packet

@pytest.mark.parametrize("wheel,byte", [(0, 0x40), (90, 0x80), (180, 0xC0), (99, 134)])
def test_wheel_to_byte(wheel, byte):
    assert wheel_to_byte(wheel) == byte

def test_wheel_to_byte_rounds_not_truncates():
    assert wheel_to_byte(99.6) == 135  # 64 + 99.6 * 128/180 = 134.83
    assert isinstance(wheel_to_byte(99.6), int)

def test_wheel_reversed():
    assert wheel_to_byte(0, reversed_=True) == 0xC0
    assert wheel_to_byte(180, reversed_=True) == 0x40
    assert wheel_to_byte(90, reversed_=True) == 0x80

@pytest.mark.parametrize("speed,byte", [(0, 0x80), (100, 0xA0), (60, 147)])
def test_speed_to_byte(speed, byte):
    assert speed_to_byte(speed) == byte

def test_speed_to_byte_custom_max():
    assert speed_to_byte(100, max_byte=0xC0) == 0xC0

def test_stop_packet_is_template_with_checksum():
    p = build_packet(Command.stop())
    assert len(p) == 16
    assert p[9] == 0x80 and p[10] == 0x80
    assert p[14] == p[9] ^ p[10] ^ p[11]

def _load_starter():
    path = pathlib.Path(__file__).parent.parent / "starter" / "beginner_car_control.py"
    spec = importlib.util.spec_from_file_location("starter_car", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

@pytest.mark.parametrize("cmd", [Command(), Command(wheel=0, speed=100), Command(wheel=137, speed=33)])
def test_packet_matches_starter_script(cmd):
    starter = _load_starter()  # needs opencv-python installed (it imports cv2)
    expected = starter.build_packet(wheel_to_byte(cmd.wheel), speed_to_byte(cmd.speed))
    assert build_packet(cmd) == bytes(expected)
