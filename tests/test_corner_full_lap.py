"""Corner turns tuned for a full lap on the real mat (#47): a turn distance per side, the way
into a sharp right turn (aim to the outer side, do not turn in early) and the end of a turn
(a sure lane, a far line across does not hold it, a rest only for the same side)."""
import dataclasses

from driver.lane import Confidence
from tests.test_corner import CP, DT, drive, lane, warm


def params(**changes):
    return dataclasses.replace(CP, **changes)


# --- the turn distance per side ---------------------------------------------------------

def test_left_corner_turns_at_its_own_distance():
    p = params(corner_turn_cm=12.0, corner_turn_left_cm=16.0)
    c, t = warm(p)
    drive(c, [lane(corner_cm=15.0, side=-1)], t)
    assert c.in_corner and c.corner_side == -1
    c, t = warm(p)
    drive(c, [lane(corner_cm=15.0, side=1)], t)
    assert not c.in_corner                               # a right corner waits for 12 cm
    drive(c, [lane(corner_cm=11.0, side=1)], t + DT)
    assert c.in_corner and c.corner_side == 1


def test_left_distance_zero_is_the_common_one():
    p = params(corner_turn_cm=12.0, corner_turn_left_cm=0.0)
    c, t = warm(p)
    drive(c, [lane(corner_cm=15.0, side=-1)], t)
    assert not c.in_corner
    drive(c, [lane(corner_cm=11.0, side=-1)], t + DT)
    assert c.in_corner


# --- into a sharp right turn ------------------------------------------------------------

AIM = dict(corner_turn_cm=12.0, corner_out_right_cm=5.0, corner_out_from_cm=25.0)


def test_aims_to_the_outer_side_before_a_right_corner():
    c, t = warm(params(**AIM))
    cmds, _ = drive(c, [lane(corner_cm=20.0, side=1)] * 3, t)
    assert not c.in_corner and cmds[-1].wheel < 45       # left: the outer side of a right turn


def test_no_aim_for_a_far_or_a_left_corner():
    c, t = warm(params(**AIM))
    cmds, _ = drive(c, [lane(corner_cm=30.0, side=1)] * 3, t)
    assert abs(cmds[-1].wheel - 50) < 2                  # beyond corner_out_from_cm
    c, t = warm(params(**AIM, corner_turn_left_cm=16.0))
    cmds, _ = drive(c, [lane(corner_cm=20.0, side=-1)] * 3, t)
    assert abs(cmds[-1].wheel - 50) < 2


def test_steers_at_most_pre_wheel_toward_a_right_corner():
    p = params(corner_turn_cm=12.0, corner_pre_right_wheel=10.0)
    c, t = warm(p)
    cmds, _ = drive(c, [lane(x_cm=6.0, corner_cm=20.0, side=1)] * 3, t)
    assert cmds[-1].wheel <= 60.0 + 1e-9
    c, t = warm(p)
    cmds, _ = drive(c, [lane(x_cm=6.0)] * 3, t)
    assert cmds[-1].wheel > 60.0                         # no corner in sight: no limit
    c, t = warm(params(corner_turn_cm=12.0, corner_turn_left_cm=16.0, corner_pre_right_wheel=10.0))
    cmds, _ = drive(c, [lane(x_cm=-6.0, corner_cm=20.0, side=-1)] * 3, t)
    assert cmds[-1].wheel < 40.0                         # a left corner: no limit


# --- the end of a turn ------------------------------------------------------------------

def start_turn(p, side=1):
    c, t = warm(p)
    _, t = drive(c, [lane(corner_cm=11.0, side=side)], t)
    assert c.in_corner
    return c, t


def test_turn_ends_only_on_a_sure_enough_lane():
    p = params(corner_turn_cm=12.0, corner_done_confidence=int(Confidence.DASHES))
    c, t = start_turn(p)
    _, t = drive(c, [lane(Confidence.ONE_EDGE)] * int(2 * p.corner_min_s / DT), t)
    assert c.in_corner                                   # one edge (a mat border?) is not enough
    drive(c, [lane(Confidence.DASHES)] * p.corner_done_frames, t)
    assert not c.in_corner


def test_a_far_line_across_does_not_hold_the_turn():
    p = params(corner_turn_cm=12.0, corner_done_line_cm=14.0)
    c, t = start_turn(p)
    _, t = drive(c, [lane(corner_cm=10.0)] * int(2 * p.corner_min_s / DT), t)
    assert c.in_corner                                   # this turn's own line, near
    drive(c, [lane(corner_cm=20.0)] * p.corner_done_frames, t)
    assert not c.in_corner                               # the next corner, far ahead


def test_rest_holds_back_only_a_turn_to_the_same_side():
    p = params(corner_turn_cm=12.0, corner_rest_same_side=True)
    c, t = start_turn(p, side=1)
    _, t = drive(c, [lane()] * int(p.corner_min_s / DT + 5), t)
    assert not c.in_corner
    _, t2 = drive(c, [lane(corner_cm=11.0, side=1)] * 3, t)
    assert not c.in_corner                               # same side: its own lines, rest
    drive(c, [lane(corner_cm=11.0, side=-1)], t2)
    assert c.in_corner and c.corner_side == -1           # the other side: a new corner


def test_steers_at_most_out_wheel_away_before_a_right_corner():
    # the real car (car_20261215_144231): aiming 5 cm out swung the wheel from 53 to 13 in
    # one frame and the car left the mat on the outer side before the corner came
    p = params(**AIM, corner_out_right_wheel=10.0)
    c, t = warm(p)
    cmds, _ = drive(c, [lane(x_cm=-3.0, corner_cm=20.0, side=1)] * 3, t)
    assert 40.0 - 1e-9 <= cmds[-1].wheel < 50.0         # out, but gently
    c, t = warm(p)
    cmds, _ = drive(c, [lane(x_cm=-3.0)] * 3, t)
    assert cmds[-1].wheel < 40.0                         # no corner in sight: no limit


def test_moving_out_before_a_right_corner_is_not_a_tight_turn():
    # on the real mat (car_20261215_144231) the wheel held at the out limit counted as a
    # tight turn; the turn memory then ramped it to full left and the car left the mat
    p = params(**AIM, corner_out_right_wheel=15.0, turn_commit_wheel=15.0)
    c, t = warm(p)
    lanes = [lane(x_cm=-3.0, corner_cm=24.0 - 0.1 * i, side=1) for i in range(60)]
    lanes += [lane(Confidence.ONE_EDGE, x_cm=1.0, corner_cm=17.0, side=1)] * 10
    cmds, _ = drive(c, lanes, t)
    assert c.turn_since is None
    assert all(m.wheel >= 35.0 - 1e-9 for m in cmds)
