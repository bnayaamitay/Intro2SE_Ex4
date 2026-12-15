"""The recovery ladder on its own: rewind, back, search, wait."""

import pytest

from core.controls import Command
from driver.params import Params
from driver.recovery import RecoveryLadder

P = Params()
DT = 0.05


def test_rewind_replays_history_backward():
    ladder = RecoveryLadder(P)
    ladder.remember(Command(70, 40), DT)
    ladder.remember(Command(30, 40), DT)
    first = ladder.start(0.0, 1, back_first=False)
    assert first == Command(wheel=30, speed=-P.rewind_speed)
    assert ladder.rewinding and ladder.active and ladder.step == "rewind"


def test_back_then_search_then_wait():
    ladder = RecoveryLadder(P)
    assert not ladder.has_history
    assert ladder.start(0.0, 1, back_first=False) == Command(wheel=0, speed=-P.rewind_speed)
    assert ladder.step == "back" and ladder.road_side == 1
    assert ladder.frame(False, P.back_s / 2) == Command(wheel=0, speed=-P.rewind_speed)
    assert ladder.frame(False, P.back_s + 0.01) == Command(wheel=100, speed=P.search_speed)
    assert ladder.searching
    assert ladder.frame(False, P.back_s + P.search_s + 0.02) == Command.stop()
    assert ladder.step == "wait"
    assert ladder.frame(True, P.back_s + P.search_s + 0.1) == Command.stop()   # the caller ends a wait


def test_back_first_skips_the_rewind():
    ladder = RecoveryLadder(P)
    ladder.remember(Command(70, 40), DT)
    assert ladder.start(0.0, -1, back_first=True) == Command(wheel=100, speed=-P.rewind_speed)
    assert ladder.step == "back" and not ladder.has_history


def test_seen_frames_end_the_ladder():
    ladder = RecoveryLadder(P)
    ladder.start(0.0, 1, back_first=False)
    cmds = [ladder.frame(True, 0.01 * (k + 1)) for k in range(P.recover_frames)]
    assert cmds[-1] == Command.stop()
    assert not ladder.active and ladder.step is None


def test_end_and_clear_history():
    ladder = RecoveryLadder(P)
    ladder.remember(Command(60, 30), DT)
    ladder.remember(Command(60, -30), DT)                # reverse is never kept
    assert ladder.has_history
    ladder.start(0.0, 1, back_first=False)
    ladder.end()
    assert not ladder.active
    ladder.clear_history()
    assert not ladder.has_history


@pytest.mark.parametrize("dt, kept", [(0.05, 40), (0.1, 20)])
def test_history_keeps_rewind_s(dt, kept):
    ladder = RecoveryLadder(P)
    for _ in range(100):
        ladder.remember(Command(55, 30), dt)
    assert len(ladder.history) == kept
