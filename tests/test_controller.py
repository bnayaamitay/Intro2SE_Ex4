import numpy as np, pytest
from core.controls import Command
from tests.traced_world import traced_params as Params
from driver.lane import LaneEstimate, Confidence
from driver.controller import Controller, steer_to_wheel, speed_for_curvature

P = Params()

def lane(x_cm=0.0, kappa=0.0, conf=Confidence.BOTH_EDGES):
    if conf == Confidence.LOST:
        return LaneEstimate(np.zeros((0, 2)), conf, None, None, 0.0, 30.0)
    return LaneEstimate(np.zeros((5, 2)), conf, x_cm / 40, (x_cm, P.steer_lookahead_cm), kappa, 30.0)

def test_straight_ahead_is_wheel_50():
    assert steer_to_wheel((0.0, 25.0), P) == pytest.approx(50.0)

def test_target_right_turns_right_and_left_turns_left():
    assert steer_to_wheel((5.0, 25.0), P) > 50 > steer_to_wheel((-5.0, 25.0), P)

def test_speed_table_matches_spec_examples():
    assert speed_for_curvature(0.0, P) == 70.0
    assert speed_for_curvature(0.06, P) == 20.0
    assert speed_for_curvature(1.0, P) == 20.0
    assert 50.0 < speed_for_curvature(0.01, P) < 70.0

def ramp(c, l, n, t0=0.0):
    out = None
    for i in range(n):
        out = c.step(l, t0 + i * 0.04)
    return out

def test_speed_rises_slowly_and_drops_at_once():
    c = Controller(P)
    first = c.step(lane(), 0.0)
    assert first.speed <= P.speed_rise_per_frame
    assert ramp(c, lane(), 40, 0.04).speed == pytest.approx(70.0)
    assert c.step(lane(kappa=0.06), 2.0).speed == pytest.approx(20.0)

@pytest.mark.parametrize("conf,cap", [(Confidence.DASHES, 25.0), (Confidence.ONE_EDGE, 15.0)])
def test_confidence_caps(conf, cap):
    assert ramp(Controller(P), lane(conf=conf), 60).speed == pytest.approx(cap)

def test_memory_mode_then_rewind():
    c = Controller(P)
    ramp(c, lane(x_cm=3.0), 40)
    last_wheel = c.step(lane(x_cm=3.0), 1.6).wheel
    held = c.step(lane(conf=Confidence.LOST), 1.64)
    assert held.wheel == pytest.approx(last_wheel) and held.speed == pytest.approx(20.0)
    back = c.step(lane(conf=Confidence.LOST), 1.64 + 0.51)          # memory over: back up
    assert c.rewinding and back.speed == -P.rewind_speed and back.wheel == pytest.approx(last_wheel)

def test_recovery_needs_several_good_frames():
    c = Controller(P)
    ramp(c, lane(), 40)
    c.step(lane(conf=Confidence.LOST), 2.0)
    c.step(lane(conf=Confidence.LOST), 2.6)                       # backing up
    assert c.step(lane(), 2.64).speed < 0                         # 1 good frame: still backing up
    c.step(lane(), 2.68)
    assert c.step(lane(), 2.72) == Command.stop()                 # 3rd good frame: stop
    assert c.step(lane(), 2.76).speed > 0                         # then drive


# --- backing up along the way it came after losing the road ------------------------

from dataclasses import replace

DT = 0.04


def lose_the_road(c, wheels_x, conf=Confidence.ONE_EDGE, warm=30):
    """Drive warm frames straight, then one frame per x in wheels_x, then lose the lane.
    Returns the wheels of the turning frames, the time, and the rewind's commands."""
    t = 0.0
    for _ in range(warm):
        c.step(lane(conf=conf), t); t += DT
    wheels = []
    for x in wheels_x:
        wheels.append(c.step(lane(x_cm=x, conf=conf), t).wheel); t += DT
    out = []
    for _ in range(120):
        cmd = c.step(lane(conf=Confidence.LOST), t); t += DT
        if c.rewinding or cmd.speed < 0:
            out.append(cmd)
        elif out:
            break
    return wheels, t, out


def runs(values):
    """[(value, how many in a row), ...]"""
    out = []
    for v in values:
        if out and out[-1][0] == pytest.approx(v):
            out[-1][1] += 1
        else:
            out.append([v, 1])
    return out


def test_rewind_replays_the_history_backward():
    c = Controller(replace(P, rewind_speed=15.0, rewind_s=2.0))     # ONE_EDGE caps the speed at 15
    wheels, _, back = lose_the_road(c, [0.5 * (i + 1) for i in range(10)])
    assert back and all(cmd.speed == -15.0 for cmd in back)
    order = [w for w, _ in runs([cmd.wheel for cmd in back])]
    assert order[:11] == pytest.approx(wheels[::-1] + [50.0])         # newest first, then straight


def test_faster_history_is_replayed_for_more_frames():
    c = Controller(replace(P, rewind_speed=7.5, rewind_s=2.0))      # history at 15 %: 2 frames each
    wheels, _, back = lose_the_road(c, [0.5 * (i + 1) for i in range(10)])
    counts = runs([cmd.wheel for cmd in back])
    assert [n for _, n in counts[1:10]] == [2] * 9


def test_good_frames_end_the_rewind_with_a_stop_then_ramp():
    c = Controller(replace(P, rewind_speed=15.0))
    t = 0.0
    for _ in range(30):
        c.step(lane(conf=Confidence.ONE_EDGE), t); t += DT
    while not c.rewinding:
        c.step(lane(conf=Confidence.LOST), t); t += DT
    cmds = []
    for _ in range(P.recover_frames + 3):
        cmds.append(c.step(lane(), t)); t += DT
    assert all(x.speed < 0 for x in cmds[:P.recover_frames - 1])
    assert cmds[P.recover_frames - 1] == Command.stop() and not c.rewinding
    assert [x.speed for x in cmds[P.recover_frames:]] == pytest.approx(
        [P.speed_rise_per_frame * k for k in (1, 2, 3)])


def test_used_up_history_stops_the_car():
    c = Controller(replace(P, rewind_speed=15.0, rewind_s=0.2))     # 5 frames of history
    _, t, back = lose_the_road(c, [])
    assert len(back) == 5
    assert all(c.step(lane(conf=Confidence.LOST), t + k * DT) == Command.stop() for k in range(10))
    assert not c.rewinding


def test_empty_history_stops_as_before():
    c = Controller(P)
    cmds = [c.step(lane(conf=Confidence.LOST), k * DT) for k in range(30)]
    assert all(x == Command.stop() for x in cmds) and not c.rewinding


def test_no_rewind_during_turn_memory():
    from tests.test_turn_memory import into_turn, lane as turn_lane
    c = Controller(P)
    _, t = into_turn(c)
    seen_memory = False
    for k in range(80):
        cmd = c.step(turn_lane(0, 0, Confidence.LOST), t + k * DT)
        if c.in_turn_memory:
            seen_memory = True
            assert not c.rewinding and cmd.speed > 0
        if c.rewinding:
            break
    assert seen_memory and c.rewinding
    assert k * DT >= P.turn_commit_s * 0.9                          # only after the turn memory ...


def test_forget_motion_drops_the_history_and_an_ongoing_rewind():
    """After someone else drove (manual, a pause, a put-back), the history is not the
    car's path: nothing to replay, and the next command starts from what the car ran."""
    c = Controller(replace(P, rewind_speed=15.0))
    t = 0.0
    for _ in range(30):
        c.step(lane(conf=Confidence.ONE_EDGE), t); t += DT
    while not c.rewinding:
        c.step(lane(conf=Confidence.LOST), t); t += DT
    c.forget_motion(Command(wheel=70, speed=40))
    assert not c.rewinding and c.last == Command(wheel=70, speed=40)
    cmds = [c.step(lane(conf=Confidence.LOST), t + k * DT) for k in range(60)]
    back = [cmd for cmd in cmds if cmd.speed < 0]
    assert back and all(cmd.wheel == 70 for cmd in back)       # only what it drove since
    c.forget_motion(Command(wheel=50, speed=-25))
    assert c.last.speed == 0                                    # never carries a reverse on
