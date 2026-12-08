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

def test_memory_mode_then_stop():
    c = Controller(P)
    ramp(c, lane(x_cm=3.0), 40)
    last_wheel = c.step(lane(x_cm=3.0), 1.6).wheel
    held = c.step(lane(conf=Confidence.LOST), 1.64)
    assert held.wheel == pytest.approx(last_wheel) and held.speed == pytest.approx(20.0)
    assert c.step(lane(conf=Confidence.LOST), 1.64 + 0.51) == Command.stop()

def test_recovery_needs_several_good_frames():
    c = Controller(P)
    ramp(c, lane(), 40)
    c.step(lane(conf=Confidence.LOST), 2.0)
    c.step(lane(conf=Confidence.LOST), 2.6)                       # stopped
    assert c.step(lane(), 2.64) == Command.stop()                 # 1 good frame: still stopped
    c.step(lane(), 2.68)
    assert c.step(lane(), 2.72).speed > 0                         # 3rd good frame: driving
