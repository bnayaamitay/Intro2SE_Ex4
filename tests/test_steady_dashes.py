import numpy as np
import pytest

from driver.controller import Controller
from driver.lane import Confidence, LaneEstimate
from tests.traced_world import traced_params

P = traced_params(steady_dashes=True)


def lane(x_cm=0.0, heading=0.0, width=12.4, conf=Confidence.DASHES, p=P):
    return LaneEstimate(np.zeros((5, 2)), conf, x_cm / 40, (x_cm, p.steer_lookahead_cm), 0.0, width, heading)


def drive(c, lanes, t0=0.0):
    out = []
    for i, l in enumerate(lanes):
        out.append(c.step(l, t0 + i * 0.04))
    return out


def test_steady_dashes_raise_the_cap():
    c = Controller(P)
    last = drive(c, [lane()] * 60)[-1]
    assert P.cap_dashes < last.speed <= P.cap_dashes_top


def test_cap_rises_gradually():
    p = traced_params(steady_dashes=True, speed_rise_per_frame=50.0)   # only the cap limits the rise
    c = Controller(p)
    speeds = [cmd.speed for cmd in drive(c, [lane(p=p)] * 40)]
    assert speeds[p.steady_min_frames - 2] == pytest.approx(p.cap_dashes)
    steps = np.diff(speeds[p.steady_min_frames:])
    assert np.all(steps <= p.cap_dashes_rise + 1e-9)
    assert speeds[-1] > p.cap_dashes


def test_sideways_jump_drops_the_cap_at_once():
    c = Controller(P)
    drive(c, [lane()] * 60)
    cmd = c.step(lane(x_cm=0.2 * 12.4), 60 * 0.04)
    assert cmd.speed <= P.cap_dashes
    assert c.steady_frames == 0


def test_heading_change_resets():
    c = Controller(P)
    drive(c, [lane()] * 60)
    cmd = c.step(lane(heading=10.0), 60 * 0.04)
    assert cmd.speed <= P.cap_dashes
    assert c.steady_frames == 0


def test_unknown_width_is_not_steady():
    c = Controller(P)
    last = drive(c, [lane(width=None)] * 60)[-1]
    assert last.speed == pytest.approx(P.cap_dashes)


def test_one_edge_keeps_its_cap():
    c = Controller(P)
    last = drive(c, [lane(conf=Confidence.ONE_EDGE)] * 60)[-1]
    assert last.speed <= P.cap_one_edge


def test_both_edges_count_as_steady_for_the_dashes_that_follow():
    c = Controller(P)
    drive(c, [lane(conf=Confidence.BOTH_EDGES)] * 60)
    assert c.step(lane(), 60 * 0.04).speed > P.cap_dashes


def test_lost_lane_resets():
    c = Controller(P)
    drive(c, [lane()] * 60)
    c.step(lane(conf=Confidence.LOST), 60 * 0.04)
    assert c.steady_frames == 0


def test_switch_off_is_the_old_cap():
    p = traced_params()
    c = Controller(p)
    last = drive(c, [lane(p=p)] * 60)[-1]
    assert last.speed == pytest.approx(p.cap_dashes)


def test_forget_motion_resets():
    c = Controller(P)
    drive(c, [lane()] * 60)
    c.forget_motion(c.last)
    assert c.steady_frames == 0
