import dataclasses

import numpy as np
import pytest

from core.car_specs import CAR_WIDTH_CM
from driver.controller import Controller
from driver.lane import Confidence, LaneEstimate
from driver.params import Params
from tests.traced_world import traced_params

P = traced_params(wide_line=True)
OFF = traced_params()
W = 12.4
ROOM = (W - CAR_WIDTH_CM) / 2 - P.wide_margin_cm


def lane(kappa=0.0, bend=0, x_cm=0.0, width=W, sigma=0.0, conf=Confidence.BOTH_EDGES, heading=0.0, f=None, p=P):
    if conf == Confidence.LOST:
        return LaneEstimate(np.zeros((0, 2)), conf, None, None, 0.0, width)
    return LaneEstimate(np.zeros((5, 2)), conf, x_cm / 40, (x_cm, f or p.steer_lookahead_cm), kappa, width,
                        heading, curvature_raw=kappa, curvature_sigma=sigma, bend=bend)


def drive(c, lanes, t0=0.0):
    return [c.step(l, t0 + i * 0.04) for i, l in enumerate(lanes)]


def offsets(c, lanes):
    out = []
    for i, l in enumerate(lanes):
        c.step(l, i * 0.04)
        out.append(c.wide_offset_cm)
    return out


def test_straight_has_no_shift():
    on, off = Controller(P), Controller(OFF)
    a, b = drive(on, [lane()] * 20), drive(off, [lane(p=OFF)] * 20)
    assert on.wide_offset_cm == 0.0
    assert a[-1].wheel == pytest.approx(b[-1].wheel)


def test_tight_right_bend_shifts_left():
    on, off = Controller(P), Controller(OFF)
    a = drive(on, [lane(0.07, 1)] * 30)
    b = drive(off, [lane(0.07, 1, p=OFF)] * 30)
    assert on.wide_offset_cm == pytest.approx(-ROOM)
    assert a[-1].wheel < b[-1].wheel


def test_ramp_between_min_and_full():
    c = Controller(P)
    mid = (P.wide_min_curvature + P.wide_full_curvature) / 2
    drive(c, [lane(mid, -1)] * 40)
    assert c.wide_offset_cm == pytest.approx(ROOM / 2, rel=0.05)


def test_shift_is_rate_limited():
    c = Controller(P)
    out = offsets(c, [lane(0.07, 1)] * 30 + [lane()] * 30)
    assert abs(out[0]) <= P.wide_step_cm + 1e-9
    assert np.all(np.abs(np.diff(out[:30])) <= P.wide_step_cm + 1e-9)
    back = np.diff(np.abs(out[29:]))
    assert np.all(back <= 1e-9) and np.all(back >= -P.wide_return_cm - 1e-9)
    assert out[-1] == pytest.approx(0.0, abs=1e-9)


def test_s_bend_moves_through_the_rate_limit():
    c = Controller(P)
    out = offsets(c, [lane(0.07, 1)] * 30 + [lane(0.07, -1)] * 30)
    assert np.all(np.abs(np.diff(out)) <= P.wide_step_cm + 1e-9)
    assert out[-1] == pytest.approx(ROOM)


@pytest.mark.parametrize("width", [4.0, None])
def test_no_shift_without_room_or_width(width):
    c = Controller(P)
    drive(c, [lane(0.07, 1, width=width)] * 20)
    assert c.wide_offset_cm == 0.0


def test_uncertain_bend_does_not_shift():
    c = Controller(P)
    drive(c, [lane(0.07, 1, sigma=0.06)] * 20)
    assert c.wide_offset_cm == 0.0


def test_unknown_sigma_does_not_shift():
    c = Controller(P)
    drive(c, [lane(0.07, 1, sigma=float("inf"))] * 20)
    assert c.wide_offset_cm == 0.0


def test_shift_follows_the_road_direction():
    c = Controller(P)
    drive(c, [lane(0.07, 1, heading=30.0)] * 30)
    x, f = c._wide_target(lane(0.07, 1, heading=30.0))
    # moved to the left of a road heading 30 degrees right: back and to the left
    assert x == pytest.approx(-ROOM * np.cos(np.radians(30.0)))
    assert f == pytest.approx(P.steer_lookahead_cm + ROOM * np.sin(np.radians(30.0)))


def test_lost_resets_the_shift():
    c = Controller(P)
    drive(c, [lane(0.07, 1)] * 30)
    c.step(lane(conf=Confidence.LOST), 30 * 0.04)
    assert c.wide_offset_cm == 0.0


def test_off_in_turn_memory_and_after_forget_motion():
    c = Controller(P)
    drive(c, [lane(0.07, 1, x_cm=15.0, f=15.0, conf=Confidence.ONE_EDGE)] * 10)
    c.step(lane(0.07, 1, x_cm=1.0, f=25.0, conf=Confidence.ONE_EDGE), 10 * 0.04)
    assert c.in_turn_memory
    assert c.wide_offset_cm == 0.0
    d = Controller(P)
    drive(d, [lane(0.07, 1)] * 30)
    d.forget_motion(d.last)
    assert d.wide_offset_cm == 0.0


@pytest.mark.parametrize("p", [P, dataclasses.replace(Params(), wide_line=True)], ids=["traced", "car"])
def test_outward_shift_is_not_a_tight_turn(p):
    c = Controller(p)
    drive(c, [lane(0.07, 1, p=p)] * 10)
    assert abs(c.wide_offset_cm) > 2.0                  # the shift is under way
    assert c.tight_frames == 0
    assert not c.in_turn_memory


@pytest.mark.parametrize("data", [{"wide_full_curvature": 0.02, "wide_min_curvature": 0.03},
                                  {"wide_step_cm": 0}, {"wide_line": 1}, {"wide_margin_cm": -1}])
def test_wide_line_params_are_checked(tmp_path, data):
    import json
    from driver.params import load_params
    path = tmp_path / "p.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError):
        load_params(path)
