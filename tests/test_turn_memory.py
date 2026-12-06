import numpy as np, pytest
from driver.params import Params, load_params
from driver.lane import LaneEstimate, Confidence
from driver.controller import Controller

P = Params()

def lane(x, f, conf=Confidence.ONE_EDGE):
    if conf == Confidence.LOST:
        return LaneEstimate(np.zeros((0, 2)), conf, None, None, 0.0, 30.0)
    return LaneEstimate(np.zeros((5, 2)), conf, x / 40, (x, f), 0.05, 30.0)

def into_turn(c, n=10):
    out = None
    for i in range(n):
        out = c.step(lane(15.0, 15.0), i * 0.04)
    return out, n * 0.04

def test_sudden_straight_in_a_tight_turn_keeps_turning_slowly():
    c = Controller(P)
    turn, t = into_turn(c)
    assert turn.wheel > 75
    cmd = c.step(lane(1.0, 25.0), t)
    assert c.in_turn_memory and cmd.wheel >= turn.wheel and cmd.speed <= P.turn_commit_speed

def test_both_edges_are_believed_at_once():
    c = Controller(P)
    turn, t = into_turn(c)
    cmd = c.step(lane(-10.0, 20.0, Confidence.BOTH_EDGES), t)
    assert not c.in_turn_memory and cmd.wheel < 50

def test_memory_ends_after_its_time():
    c = Controller(P)
    _, t = into_turn(c)
    for i in range(int(P.turn_commit_s / 0.04) + 2):
        cmd = c.step(lane(1.0, 25.0), t + i * 0.04)
    assert not c.in_turn_memory and cmd.wheel < 60

def test_memory_ends_when_the_lane_agrees_again():
    c = Controller(P)
    _, t = into_turn(c)
    c.step(lane(1.0, 25.0), t)
    for i in range(1, P.recover_frames + 1):
        c.step(lane(15.0, 15.0), t + i * 0.04)
    assert not c.in_turn_memory

def test_lost_in_a_tight_turn_keeps_turning():
    c = Controller(P)
    turn, t = into_turn(c)
    cmd = c.step(lane(0, 0, Confidence.LOST), t)
    assert cmd.wheel >= turn.wheel and 0 < cmd.speed <= P.turn_commit_speed

@pytest.mark.parametrize("key", ["turn_commit_s", "turn_commit_speed", "turn_commit_drop"])
def test_new_params_must_be_positive(tmp_path, key):
    (tmp_path / "p.json").write_text('{"%s": 0}' % key)
    with pytest.raises(ValueError, match=key):
        load_params(tmp_path / "p.json")

