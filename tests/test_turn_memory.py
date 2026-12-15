import numpy as np, pytest
from driver.params import load_params
from tests.traced_world import traced_params as Params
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


def test_lost_for_good_backs_up_after_turn_memory_then_memory_mode():
    c = Controller(P)
    _, t = into_turn(c)
    limit = t + P.turn_commit_s + P.memory_timeout_s + 0.1
    k, cmd, restarted = 0, None, False
    ended = None
    while t + k * 0.04 <= limit + 0.2:
        now = t + k * 0.04
        cmd = c.step(lane(0, 0, Confidence.LOST), now)
        if ended is None and not c.in_turn_memory and k > 0:
            ended = now
        if ended is not None and c.in_turn_memory:
            restarted = True
        k += 1
    assert not restarted and c.rewinding and cmd.speed < 0          # backing up, not turning again

def test_lane_returning_with_a_normal_hairpin_wheel_ends_the_memory():
    c = Controller(P)
    turn, t = into_turn(c)                               # wheel ~83
    for i in range(12):                                  # ramps to full lock, memory still on
        c.step(lane(1.0, 25.0), t + i * 0.04)
    assert c.in_turn_memory
    t += 12 * 0.04
    for i in range(P.recover_frames):                    # lane asks for a normal hairpin wheel again
        c.step(lane(12.0, 18.0), t + i * 0.04)
    assert not c.in_turn_memory

def test_a_clear_reversal_is_followed_at_once():
    c = Controller(P)
    _, t = into_turn(c)
    cmd = c.step(lane(-15.0, 15.0), t)                   # one edge, but clearly the other way
    assert not c.in_turn_memory and cmd.wheel < 50


def test_dashes_are_believed_at_once():
    c = Controller(P)
    _, t = into_turn(c)
    c.step(lane(1.0, 25.0, Confidence.DASHES), t)
    assert not c.in_turn_memory


def test_one_wild_frame_is_not_a_tight_turn():
    c = Controller(P)
    t = 0.0
    for i in range(10):                                   # straight road
        c.step(lane(0.0, 20.0), t)
        t += 0.04
    spike = c.step(lane(20.0, 8.0), t)                    # one frame far to the side
    assert spike.wheel > 50 + P.turn_commit_wheel
    c.step(lane(0.0, 20.0), t + 0.04)                     # and straight again
    assert not c.in_turn_memory


def test_a_gentle_turn_is_not_a_tight_one():
    # radius ~70 cm: the lane jumping to straight here is believed, no turn memory
    c = Controller(P)
    for i in range(10):
        c.step(lane(5.0, 20.0), i * 0.04)
    assert 55 < c.last.wheel < 50 + P.turn_commit_wheel
    c.step(lane(0.0, 20.0), 0.4)
    assert not c.in_turn_memory


from dataclasses import replace
from core import car_specs

from driver.controller import travel_cm_s

FAR = replace(P, turn_commit_cm=30.0, turn_commit_speed=40.0, cap_one_edge=40.0)   # speeds the measured car moves at


def test_with_a_distance_the_memory_outlasts_its_time():
    c = Controller(FAR)
    _, t = into_turn(c)
    for i in range(int(FAR.turn_commit_s / 0.04) + 5):
        cmd = c.step(lane(1.0, 25.0), t + i * 0.04)
    assert c.in_turn_memory and cmd.wheel > 75


def test_with_a_distance_the_memory_ends_after_that_distance():
    c = Controller(FAR)
    _, t = into_turn(c, n=40)                  # up to a speed the measured car moves at
    driven, i = 0.0, 0
    while i < 2000:
        cmd = c.step(lane(1.0, 25.0), t + i * 0.04)
        if not c.in_turn_memory:
            break
        driven += travel_cm_s(cmd, FAR) * 0.04            # slower in the turn, as the car
        i += 1
    assert FAR.turn_commit_cm - 1.0 <= driven <= FAR.turn_commit_cm + 1.0


def test_turn_distance_must_not_be_negative(tmp_path):
    (tmp_path / "p.json").write_text('{"turn_commit_cm": -1}')
    with pytest.raises(ValueError, match="turn_commit_cm"):
        load_params(tmp_path / "p.json")
