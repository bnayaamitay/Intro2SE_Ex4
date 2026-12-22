import numpy as np
import pytest

from core.car_specs import CAR_WIDTH_CM
from driver.controller import Controller
from driver.lane import Confidence, LaneEstimate
from driver.loop_memory import LoopMemory
from tests.test_controller import JDT, feed, hlane
from tests.traced_world import traced_params

P = traced_params(loop_memory=True, wide_line=True)
LOOP = [(+1, 40), (-1, 25), (+1, 60), (+1, 30)]
TURN_FRAMES = 8


def drive(mem, turns, laps=1):
    """Straights of `gap` cm at 1 cm per frame, each followed by a tight turn of 8 frames."""
    for _ in range(laps):
        for side, gap in turns:
            for _ in range(gap):
                mem.observe(50.0, 1.0)
            for _ in range(TURN_FRAMES):
                mem.observe(50.0 + side * 30.0, 1.0)


def learned():
    mem = LoopMemory(P)
    drive(mem, LOOP, laps=2)
    return mem


def test_learns_a_loop_and_predicts_the_next_turn():
    mem = learned()
    assert mem.known
    side, left = mem.next_turn()
    # the next opening comes after the rest of this turn, the straight and the first tight frames
    rest = TURN_FRAMES - P.recover_frames
    assert side == 1
    assert left == pytest.approx(LOOP[0][1] + P.recover_frames, abs=1.5)
    for _ in range(10):
        mem.observe(50.0, 1.0)
    assert mem.next_turn()[1] == pytest.approx(LOOP[0][1] + P.recover_frames - 10, abs=1.5)
    assert rest > 0


def test_no_loop_from_the_first_lap():
    mem = LoopMemory(P)
    drive(mem, LOOP)
    assert not mem.known
    assert mem.next_turn() is None
    assert [s for s, _ in mem.events] == [s for s, _ in LOOP]


def test_mismatch_forgets():
    mem = learned()
    drive(mem, [(-1, 40)])                 # the memory expected a right turn
    assert not mem.known
    assert len(mem.events) == 1


def test_a_turn_that_never_comes_forgets():
    mem = learned()
    for _ in range(int(1.5 * (LOOP[0][1] + TURN_FRAMES))):
        mem.observe(50.0, 1.0)
    assert not mem.known


def test_short_wobble_is_not_a_turn():
    mem = LoopMemory(P)
    for _ in range(P.recover_frames - 1):
        mem.observe(80.0, 1.0)
    for _ in range(10):
        mem.observe(50.0, 1.0)
    assert mem.events == []


def test_forget_clears_everything():
    mem = learned()
    mem.forget()
    assert not mem.known and mem.events == []


def _known_controller():
    c = Controller(P)
    drive(c.loop, LOOP, laps=2)
    assert c.loop.known
    return c


def test_controller_forgets_the_loop_on_ladder_push_and_manual():
    c = _known_controller()
    c._start_ladder(0.0)
    assert not c.loop.known
    c = _known_controller()
    _, t = feed(c, [hlane(Confidence.BOTH_EDGES)] * 10)
    c.loop.forget()
    drive(c.loop, LOOP, laps=2)
    feed(c, [hlane(Confidence.BOTH_EDGES, 60.0)] * 2, t)
    assert c.doubting and not c.loop.known
    c = _known_controller()
    c.forget_motion(c.last)
    assert not c.loop.known


def straight(width=12.4):
    return LaneEstimate(np.zeros((5, 2)), Confidence.BOTH_EDGES, 0.0, (0.0, P.steer_lookahead_cm), 0.0, width, 0.0)


def test_memory_starts_the_shift_before_the_turn_is_seen():
    c = _known_controller()
    while c.loop.next_turn()[1] > P.loop_prepare_cm:     # drive the straight until the turn is near
        c.loop.observe(50.0, 1.0)
    room = (12.4 - CAR_WIDTH_CM) / 2 - P.wide_margin_cm
    c.loop.observe = lambda wheel, dist: None            # hold the memory where it is
    for i in range(30):
        c.step(straight(), i * JDT)
    assert c.wide_offset_cm == pytest.approx(-room)      # the next turn is to the right: move left


def test_far_turn_does_not_shift():
    c = _known_controller()
    assert c.loop.next_turn()[1] > P.loop_prepare_cm
    c.loop.observe = lambda wheel, dist: None
    for i in range(10):
        c.step(straight(), i * JDT)
    assert c.wide_offset_cm == 0.0


def test_controller_feeds_the_memory_when_driving():
    c = Controller(P)
    for i in range(20):
        c.step(straight(), i * JDT)
    assert c.loop._since > 0


def test_switch_off_records_nothing():
    c = Controller(traced_params(wide_line=True))
    for i in range(20):
        c.step(straight(), i * JDT)
    assert c.loop.events == [] and c.loop._since == 0.0


@pytest.mark.parametrize("key,value", [("loop_match_turns", 0), ("loop_tolerance", 0), ("loop_prepare_cm", -1),
                                       ("loop_memory", "on")])
def test_loop_params_are_checked(tmp_path, key, value):
    import json
    from driver.params import load_params
    path = tmp_path / "p.json"
    path.write_text(json.dumps({key: value}), encoding="utf-8")
    with pytest.raises(ValueError):
        load_params(path)
