import pytest

from core.controls import Command
from sim.params import SimParams
from sim.session import Held, ManualControl, track_after


def test_speed_rises_while_held_and_stays_when_released():
    m = ManualControl(SimParams())
    for _ in range(10):
        m.update(Held(faster=True))
    assert m.update(Held()).speed == pytest.approx(20.0)


def test_slower_goes_into_reverse_down_to_the_limit():
    m = ManualControl(SimParams(reverse_max_pct=30.0))
    for _ in range(100):
        cmd = m.update(Held(slower=True))
    assert cmd.speed == pytest.approx(-30.0)


def test_faster_stops_at_full_speed():
    m = ManualControl(SimParams())
    for _ in range(100):
        cmd = m.update(Held(faster=True))
    assert cmd.speed == pytest.approx(100.0)


def test_wheel_turns_while_held_and_returns_to_straight():
    m = ManualControl(SimParams())
    for _ in range(5):
        cmd = m.update(Held(right=True))
    assert cmd.wheel == pytest.approx(70.0)
    for _ in range(4):
        cmd = m.update(Held())
    assert cmd.wheel == pytest.approx(54.0)
    for _ in range(3):
        cmd = m.update(Held())
    assert cmd.wheel == pytest.approx(50.0)


def test_wheel_stays_inside_0_to_100():
    m = ManualControl(SimParams())
    for _ in range(30):
        cmd = m.update(Held(left=True))
    assert cmd.wheel == pytest.approx(0.0)


def test_manual_starts_from_the_driver_command():
    m = ManualControl(SimParams())
    m.start_from(Command(70, 25))
    cmd = m.update(Held())
    assert (cmd.wheel, cmd.speed) == (pytest.approx(66.0), pytest.approx(25.0))


def test_stop_keeps_the_wheel():
    m = ManualControl(SimParams())
    m.start_from(Command(70, 25))
    m.stop()
    assert (m.wheel, m.speed) == (70.0, 0.0)


@pytest.mark.parametrize("name, nxt", [("dark_mat", "white_board"), ("white_board", "random:1"),
                                       ("random:1", "random:2"), ("random:9", "random:10"),
                                       ("oval", "random:1")])
def test_track_order(name, nxt):
    assert track_after(name) == nxt
