"""The far point on the classic driver's center line, and the outside line taken early before a
turn it shows (issue #50)."""
import json
import math
from dataclasses import replace

import numpy as np
import pytest

from driver.lane import LaneFinder, far_point
from driver.params import load_params
from tests.synth import make_bev
from tests.traced_world import traced_params

P = traced_params()
PPC = 4.0


def line(fn, f0=6.5, f1=60.0):
    f = np.arange(f0, f1, 0.5)
    return np.stack([[fn(v) for v in f], f], axis=1)


# --- the far point -----------------------------------------------------------------------

def test_straight_line_far_point_is_ahead_and_not_to_the_side():
    pt, side = far_point(line(lambda f: 2.0), 30.0, 8.0)
    assert pt == pytest.approx((2.0, 36.5), abs=0.3)
    assert side == pytest.approx(0.0, abs=0.05)


def test_far_point_is_measured_along_the_line():
    pt, _ = far_point(line(lambda f: 0.5 * (f - 6.5)), 30.0, 8.0)   # slanted: 30 cm along, not forward
    assert math.hypot(pt[0], pt[1] - 6.5) == pytest.approx(30.0, abs=0.5)


@pytest.mark.parametrize("side", [1, -1])
def test_bending_line_puts_the_far_point_to_the_turns_side(side):
    R = 30.0
    pts, side_cm = far_point(line(lambda f: side * (R - math.sqrt(max(R * R - (f - 6.5) ** 2, 0.0))), f1=30.0), 30.0, 8.0)
    assert side * side_cm > 5.0


def test_short_line_ends_at_its_far_end():
    pt, _ = far_point(line(lambda f: 0.0, f1=20.0), 30.0, 8.0)
    assert pt == pytest.approx((0.0, 19.5), abs=0.01)


def test_line_too_short_has_no_far_point():
    assert far_point(np.zeros((1, 2)), 30.0, 8.0) == (None, 0.0)


@pytest.mark.parametrize("side", [1, -1])
def test_lane_finder_reports_the_far_point_on_a_turning_road(side):
    R = 60.0
    img = make_bev(P, center_cm=lambda f: side * (R - math.sqrt(max(R * R - (f - 13.0) ** 2, 0.0))))
    est = LaneFinder(P, PPC, P.bev_near_cm).find(img, np.ones(img.shape[:2], bool))
    assert est.far_point_cm is not None
    assert side * est.far_point_cm[0] > 3.0
    assert side * est.far_side_cm > 3.0


def test_lane_finder_straight_road_has_no_side():
    img = make_bev(P)
    est = LaneFinder(P, PPC, P.bev_near_cm).find(img, np.ones(img.shape[:2], bool))
    assert est.far_point_cm is not None and abs(est.far_side_cm) < 1.0


# --- the outside line, early -------------------------------------------------------------

from core.car_specs import CAR_WIDTH_CM
from core.controls import WHEEL_CENTER, Command
from driver.controller import Controller
from driver.lane import Confidence, LaneEstimate

ON = traced_params(far_point=True, corner=True)
OFF = traced_params(corner=True)
W = 12.4
ROOM = (W - CAR_WIDTH_CM) / 2 - ON.wide_margin_cm


def lane(side_cm=0.0, x_cm=0.0, corner_cm=None, corner_side=0, width=W, conf=Confidence.BOTH_EDGES, p=ON):
    if conf == Confidence.LOST:
        return LaneEstimate(np.zeros((0, 2)), conf, None, None, 0.0, width)
    return LaneEstimate(np.zeros((5, 2)), conf, x_cm / 40, (x_cm, p.steer_lookahead_cm), 0.0, width, 0.0,
                        corner_cm=corner_cm, corner_side=corner_side,
                        far_point_cm=(side_cm, 40.0), far_side_cm=side_cm)


def run(c, lanes, t0=0.0):
    out = []
    for i, l in enumerate(lanes):
        cmd = c.step(l, t0 + i * 0.04)
        out.append((cmd, c.wide_offset_cm))
    return out


def test_no_turn_ahead_no_shift():
    on, off = Controller(ON), Controller(OFF)
    a, b = run(on, [lane()] * 20), run(off, [lane(p=OFF)] * 20)
    assert on.wide_offset_cm == 0.0
    assert a[-1][0].wheel == pytest.approx(b[-1][0].wheel)


@pytest.mark.parametrize("side", [1, -1])
def test_far_bend_moves_to_the_outer_side(side):
    c = Controller(ON)
    run(c, [lane(side * ON.far_bend_full_cm)] * 30)
    assert c.wide_offset_cm == pytest.approx(-side * ROOM)


def test_small_bend_is_no_turn_and_the_shift_ramps():
    c = Controller(ON)
    run(c, [lane(ON.far_bend_min_cm * 0.9)] * 30)
    assert c.wide_offset_cm == 0.0
    run(c, [lane((ON.far_bend_min_cm + ON.far_bend_full_cm) / 2)] * 30)
    assert c.wide_offset_cm == pytest.approx(-ROOM / 2, rel=0.05)


def test_shift_grows_at_the_step_rate():
    c = Controller(ON)
    offs = [o for _, o in run(c, [lane(10.0)] * 4)]
    assert offs == pytest.approx([-ON.wide_step_cm * k for k in (1, 2, 3, 4)])


@pytest.mark.parametrize("side", [1, -1])
def test_line_across_within_reach_moves_out_fully(side):
    c = Controller(ON)
    far = ON.far_point_cm - 1.0
    assert far > ON.corner_turn_cm                      # not yet the corner turn
    run(c, [lane(0.0, corner_cm=far, corner_side=side)] * 30)
    assert c.corner_since is None
    assert c.wide_offset_cm == pytest.approx(-side * ROOM)


def test_line_across_beyond_reach_is_no_turn_yet():
    c = Controller(ON)
    run(c, [lane(0.0, corner_cm=ON.far_point_cm + 5.0, corner_side=1)] * 20)
    assert c.wide_offset_cm == 0.0


def test_moving_out_keeps_the_wheel_gentle():
    c = Controller(ON)
    # a wide road (a big room) and a turn right ahead: the shift alone would pull the wheel far
    # left, but it stays within far_out_wheel of straight
    res = run(c, [lane(10.0, width=40.0)] * 30)
    assert c.wide_offset_cm < -10.0
    assert min(cmd.wheel for cmd, _ in res) == pytest.approx(WHEEL_CENTER - ON.far_out_wheel)


def test_the_roads_own_steering_is_not_clamped():
    # the road itself bends left now (an S-bend: a right turn far ahead): the wheel may go as far
    # left as the road needs, past far_out_wheel
    alone = run(Controller(ON), [lane(0.0, x_cm=-8.0)] * 30)[-1][0].wheel
    assert alone < WHEEL_CENTER - ON.far_out_wheel
    moving_out = run(Controller(ON), [lane(10.0, x_cm=-8.0)] * 30)[-1][0].wheel
    assert moving_out <= alone + 1e-9


def test_moving_out_pulls_at_most_far_out_wheel_from_the_roads_own_wheel():
    # Between two left corners (run 153217, 44 s) the road itself asked for the wheel at 14, a
    # left turn ahead moved the car out to the right, and the wheel went to 44: the car came into
    # the next corner 4 cm wide and over-turned it. The shift may take the wheel only
    # far_out_wheel off what the road alone asks for.
    alone = run(Controller(ON), [lane(0.0, x_cm=-4.0)] * 30)[-1][0].wheel
    assert alone < WHEEL_CENTER - ON.far_out_wheel
    moving_out = run(Controller(ON), [lane(-10.0, x_cm=-4.0)] * 30)[-1][0].wheel
    assert moving_out > alone                      # it still moves out a little
    assert moving_out <= alone + ON.far_out_wheel + 1e-9


def test_moving_out_is_not_a_tight_turn():
    c = Controller(ON)
    run(c, [lane(10.0, width=40.0)] * 30)
    assert c.tight_frames == 0


def test_corner_turn_sets_the_shift_back():
    c = Controller(ON)
    run(c, [lane(0.0, corner_cm=ON.far_point_cm - 1.0, corner_side=1)] * 20)
    assert c.wide_offset_cm < 0
    run(c, [lane(0.0, corner_cm=ON.corner_turn_cm - 1.0, corner_side=1)], t0=1.0)
    assert c.corner_since is not None and c.wide_offset_cm == 0.0


def test_switch_off_changes_nothing():
    on, off = Controller(traced_params(corner=True, far_point=False)), Controller(OFF)
    lanes = [lane(10.0, x_cm=1.0, p=OFF)] * 20
    assert [r[0] for r in run(on, lanes)] == [r[0] for r in run(off, lanes)]
    assert on.wide_offset_cm == 0.0


@pytest.mark.parametrize("width", [None, 4.0])
def test_no_shift_without_a_width_or_room(width):
    c = Controller(ON)
    run(c, [lane(10.0, width=width)] * 20)
    assert c.wide_offset_cm == 0.0


def test_shift_moves_at_its_rates_out_across_and_back():
    # out to the left of a right turn, across for a left one, back to the middle of a straight
    offs = [o for _, o in run(Controller(ON), [lane(10.0)] * 30 + [lane(-10.0)] * 30 + [lane()] * 30)]
    assert offs[29] == pytest.approx(-ROOM) and offs[59] == pytest.approx(ROOM)
    assert np.abs(np.diff(offs)).max() <= ON.wide_step_cm + 1e-9
    back = np.diff(offs[59:])
    assert back.max() <= 1e-9 and back.min() >= -ON.wide_return_cm - 1e-9
    assert offs[-1] == pytest.approx(0.0, abs=1e-9)


def test_shift_goes_across_the_roads_direction():
    c = Controller(ON)
    turned = replace(lane(10.0), heading_deg=30.0)
    run(c, [turned] * 30)
    x, f = c._wide_target(turned)
    # to the left of a road heading 30 degrees right: to the left and ahead
    assert x == pytest.approx(-ROOM * math.cos(math.radians(30.0)))
    assert f == pytest.approx(ON.steer_lookahead_cm + ROOM * math.sin(math.radians(30.0)))


def test_shift_starts_over_when_the_road_is_lost_or_someone_else_drove():
    c = Controller(ON)
    run(c, [lane(10.0)] * 30)
    run(c, [lane(conf=Confidence.LOST)], t0=1.2)
    assert c.wide_offset_cm == 0.0
    run(c, [lane(10.0)] * 30, t0=1.24)
    assert c.wide_offset_cm < 0
    c.forget_motion(c.last)
    assert c.wide_offset_cm == 0.0


def test_the_turn_memory_sets_the_shift_back():
    c = Controller(ON)
    run(c, [lane(10.0, x_cm=12.0, conf=Confidence.ONE_EDGE)] * 10)       # in a tight right turn, moved out
    assert c.wide_offset_cm < 0 and not c.in_turn_memory
    run(c, [lane(10.0, x_cm=0.0, conf=Confidence.ONE_EDGE)], t0=0.4)     # suddenly "straight": its exit is out of view
    assert c.in_turn_memory and c.wide_offset_cm == 0.0


@pytest.mark.parametrize("key, value", [("wide_step_cm", 0), ("wide_return_cm", 0), ("wide_margin_cm", -1), ("far_point", 1)])
def test_the_shifts_params_are_checked(tmp_path, key, value):
    (tmp_path / "p.json").write_text(json.dumps({key: value}), encoding="utf-8")
    with pytest.raises(ValueError, match=key):
        load_params(tmp_path / "p.json")


# --- the far point is never the steering point -------------------------------------------

def test_line_ending_near_the_steering_point_has_no_far_point():
    # the line is 13.5 cm long, and the far point must lie at least 15 cm along it (the steering
    # point's place plus far_min_gap_cm): there is nothing to look at beyond the steering point
    assert far_point(line(lambda f: 0.0, f1=20.0), 30.0, 8.0, min_s=15.0) == (None, 0.0)


def test_line_reaching_past_the_steering_point_keeps_its_far_point():
    pt, _ = far_point(line(lambda f: 0.0, f1=40.0), 30.0, 8.0, min_s=10.0)
    assert pt == pytest.approx((0.0, 36.5), abs=0.3)


def test_lane_finder_far_point_lies_beyond_the_target():
    img = make_bev(P)
    est = LaneFinder(P, PPC, P.bev_near_cm).find(img, np.ones(img.shape[:2], bool))
    gap = math.hypot(est.far_point_cm[0] - est.target_cm[0], est.far_point_cm[1] - est.target_cm[1])
    assert gap >= P.far_min_gap_cm


# --- the steering point at a fixed distance ----------------------------------------------

from driver.lane import extend_to


def test_short_line_is_extended_straight_to_the_distance():
    pts = line(lambda f: 0.5 * (f - 6.5), f1=12.0)       # slanted, ends ~6 cm from the camera's ground point
    x, f = extend_to(pts, 15.0)
    assert math.hypot(x, f) == pytest.approx(15.0, abs=1e-6)
    assert (x - pts[-1, 0]) / (f - pts[-1, 1]) == pytest.approx(0.5, abs=0.02)   # the line's own direction


def test_line_reaching_the_distance_is_not_extended():
    pts = line(lambda f: 0.0, f1=30.0)
    x, f = extend_to(pts, 15.0)
    assert (x, f) == pytest.approx((0.0, 15.0), abs=0.5)


def test_steer_fixed_keeps_the_target_at_the_lookahead():
    p = traced_params(steer_fixed=True)
    img = make_bev(p, center_cm=lambda f: 0.0)
    img[: int(img.shape[0] * 0.8)] = img[-1, 0]              # only the nearest rows of road show
    est = LaneFinder(p, PPC, p.bev_near_cm).find(img, np.ones(img.shape[:2], bool))
    assert est.target_cm is not None
    assert math.hypot(*est.target_cm) == pytest.approx(p.steer_lookahead_cm, abs=0.3)


# --- a corner turn ends on one edge once it has gone on long enough ----------------------

def _corner_then_straight(p, conf, seconds, x_cm=0.0):
    c = Controller(p)
    run(c, [lane(0.0, corner_cm=p.corner_turn_left_cm - 1.0, corner_side=-1, p=p)], t0=0.0)
    assert c.corner_since is not None
    n = int(seconds / 0.04)
    run(c, [lane(0.0, x_cm=x_cm, conf=conf, p=p)] * n, t0=0.04)
    return c


def test_one_edge_far_to_the_outer_side_does_not_end_the_turn():
    # The end of the right U-turn (run 155009, 61.5 s): the road still turned right (heading
    # 114 deg), then one edge read off the mat's border put the road 6.6 cm to the outer side,
    # straight ahead; the turn ended on it and the car left the mat. A lane that sure only
    # because of corner_done_one_edge_s must be near straight ahead, not to the outer side.
    p = traced_params(corner=True, corner_turn_left_cm=16.0, corner_done_confidence=2, corner_done_one_edge_s=5.0,
                      corner_done_out_cm=10.0, corner_done_out_s=5.0, corner_max_s=20.0)
    assert _corner_then_straight(p, Confidence.ONE_EDGE, 7.0, x_cm=6.6).corner_since is not None
    assert _corner_then_straight(p, Confidence.DASHES, 7.0, x_cm=6.6).corner_since is None


def test_one_edge_does_not_end_the_turn_early():
    p = traced_params(corner=True, corner_turn_left_cm=16.0, corner_done_confidence=2, corner_done_one_edge_s=5.0,
                      corner_max_s=20.0)
    assert _corner_then_straight(p, Confidence.ONE_EDGE, 4.0).corner_since is not None


def test_one_edge_ends_the_turn_after_corner_done_one_edge_s():
    p = traced_params(corner=True, corner_turn_left_cm=16.0, corner_done_confidence=2, corner_done_one_edge_s=5.0,
                      corner_max_s=20.0)
    assert _corner_then_straight(p, Confidence.ONE_EDGE, 6.0).corner_since is None


def test_without_the_setting_one_edge_never_ends_the_turn():
    p = traced_params(corner=True, corner_turn_left_cm=16.0, corner_done_confidence=2, corner_max_s=20.0)
    assert _corner_then_straight(p, Confidence.ONE_EDGE, 10.0).corner_since is not None


# --- the corner's side by a vote of the recent frames ------------------------------------

def _approach(p, sides):
    """A right corner coming closer, one frame per entry of sides (the side each frame saw);
    the last frame is at the turn distance."""
    c = Controller(p)
    n = len(sides)
    lanes = [lane(0.0, corner_cm=p.corner_turn_cm + 0.5 * (n - 1 - k), corner_side=s, p=p) for k, s in enumerate(sides)]
    run(c, lanes)
    return c


def test_one_odd_frame_does_not_flip_the_corners_side():
    # run 152404: a right corner seen for 0.9 s, then at the turn the car turned left off the
    # board: one frame must have read the side as left
    p = traced_params(corner=True, corner_side_votes=True)
    c = _approach(p, [1] * 12 + [-1])
    assert c.in_corner and c.corner_side == 1


def test_without_votes_the_last_frame_decides():
    p = traced_params(corner=True)
    c = _approach(p, [1] * 12 + [-1])
    assert c.in_corner and c.corner_side == -1


def test_votes_follow_a_side_that_lasts():
    p = traced_params(corner=True, corner_side_votes=True)
    c = _approach(p, [1] * 3 + [-1] * 8)
    assert c.in_corner and c.corner_side == -1


@pytest.mark.parametrize("max_cm, side", [(26.0, -1), (0.0, 1)])
def test_a_line_too_far_ahead_names_no_side(max_cm, side):
    # run 20261223_230502 replayed with the camera's measured angle, 51.4-51.8 s: the rays hit the
    # floor behind the mat 33-35 cm ahead, on the right, and its votes outweighed the left corner's
    # own line 1.4 s later
    p = traced_params(corner=True, corner_side_votes=True, corner_side_max_cm=max_cm)
    c = Controller(p)
    run(c, [lane(0.0, corner_cm=33.0, corner_side=1, p=p)] * 12, t0=0.0)
    run(c, [lane(0.0, corner_cm=p.corner_turn_cm - 1.0, corner_side=-1, p=p)], t0=0.5)
    assert c.in_corner and c.corner_side == side


# --- out of a corner turn, the car stays on the side it came out on ----------------------

def _exit_left_corner(p, x_cm, seconds):
    """A left corner turn, then a straight lane x_cm to the side (the car came out on the
    other side of it), for `seconds`; the wheels after the turn ended."""
    c = Controller(p)
    run(c, [lane(0.0, corner_cm=p.corner_turn_left_cm - 1.0, corner_side=-1, p=p)], t0=0.0)
    assert c.corner_since is not None
    out = run(c, [lane(0.0, x_cm=x_cm, p=p)] * int(seconds / 0.04), t0=0.04)
    assert c.corner_since is None
    return c, [cmd.wheel for cmd, _ in out]


EXIT = traced_params(far_point=True, corner=True, corner_turn_left_cm=16.0, corner_min_s=1.0,
                     corner_exit_hold_s=2.0)


def test_out_of_a_corner_the_car_stays_on_its_outer_side():
    # Run 161323, 13.4 s: out of a right corner the car was 2.2 cm to its outer side, just where
    # the right U-turn 30 cm on wants it, then steered back to the middle and started the
    # U-turn from there. With corner_exit_hold_s it keeps that side for a while.
    # A left corner: the car came out on the right, the road's center 2.2 cm to its left.
    _, held = _exit_left_corner(EXIT, -2.2, 2.6)
    _, plain = _exit_left_corner(replace(EXIT, corner_exit_hold_s=0.0), -2.2, 2.6)
    after = slice(int(1.3 / 0.04), int(2.2 / 0.04))       # the first second after the turn
    assert min(plain[after]) < WHEEL_CENTER - 5            # without: back to the middle
    assert all(abs(w - WHEEL_CENTER) < 2 for w in held[after])


def test_the_hold_ends_after_corner_exit_hold_s():
    _, held = _exit_left_corner(EXIT, -2.2, 6.0)
    assert held[-1] < WHEEL_CENTER - 5


def test_out_on_the_inner_side_is_not_held():
    # came out on the corner's inner side (the road's center to the right of a left turn's
    # car): that is no place to keep
    _, held = _exit_left_corner(EXIT, 2.2, 2.6)
    _, plain = _exit_left_corner(replace(EXIT, corner_exit_hold_s=0.0), 2.2, 2.6)
    assert held == plain


def test_out_of_a_corner_toward_an_opposite_turn_seen_in_it():
    # Run 165146, 36.3 s: out of the second left corner the car was on the right, and kept
    # there, while the right U-turn just after it (seen to the right during the left turn, the
    # far point 14 cm to the side) wants it on the left: it started the U-turn from the inner
    # side. A turn the other way seen during the corner sends the car across at the exit.
    c = Controller(EXIT)
    run(c, [lane(0.0, corner_cm=EXIT.corner_turn_left_cm - 1.0, corner_side=-1)], t0=0.0)
    run(c, [lane(10.0, x_cm=-2.2)] * int(0.9 / 0.04), t0=0.04)      # the right turn ahead, in view
    assert c.corner_since is not None
    out = run(c, [lane(0.0, x_cm=-2.2)] * int(1.5 / 0.04), t0=1.0)   # then out of view
    assert c.corner_since is None
    assert c.wide_offset_cm < -2.0                                   # toward the U-turn's outer side
    assert min(cmd.wheel for cmd, _ in out) < WHEEL_CENTER - 10


# --- a line across with no side: the side the far point showed lately ---------------------

def test_a_corner_with_no_side_takes_the_far_points_side():
    # Run 190012, 22.4 s: the right U-turn's line across at 13-14 cm, its side unknown, so no
    # corner turn started and the car drifted; half a second before, the far point lay 7-12 cm
    # to the right.
    p = traced_params(far_point=True, corner=True, corner_side_from_far=True)
    c = Controller(p)
    run(c, [lane(10.0)] * 10, t0=0.0)                                   # the far point: right
    run(c, [lane(0.0, corner_cm=p.corner_turn_cm - 1.0, corner_side=0)] * 2, t0=0.5)
    assert c.corner_since is not None and c.corner_side == 1


def test_without_the_setting_no_side_no_turn():
    p = traced_params(far_point=True, corner=True)
    c = Controller(p)
    run(c, [lane(10.0)] * 10, t0=0.0)
    run(c, [lane(0.0, corner_cm=p.corner_turn_cm - 1.0, corner_side=0)] * 2, t0=0.5)
    assert c.corner_since is None


def test_an_old_far_side_does_not_count():
    p = traced_params(far_point=True, corner=True, corner_side_from_far=True)
    c = Controller(p)
    run(c, [lane(10.0)] * 10, t0=0.0)
    run(c, [lane(0.0)] * 2, t0=0.5)
    run(c, [lane(0.0, corner_cm=p.corner_turn_cm - 1.0, corner_side=0)] * 2, t0=0.5 + p.corner_side_keep_s + 0.5)
    assert c.corner_since is None


def test_one_odd_frame_does_not_flip_the_far_points_side():
    # run 20261222_193052 with the broken lines mended: the far point lay 6-10 cm to the left for a
    # second, then 9 cm to the right in one frame (59.7 s); 0.8 s later the left corner's line across
    # showed no side, and the car would have turned right
    p = traced_params(far_point=True, corner=True, corner_side_from_far=True, corner_side_votes=True)
    c = Controller(p)
    run(c, [lane(-10.0)] * 10 + [lane(10.0)], t0=0.0)
    run(c, [lane(0.0, corner_cm=p.corner_turn_cm - 1.0, corner_side=0)] * 2, t0=0.5)
    assert c.corner_since is not None and c.corner_side == -1


def test_the_far_point_changes_its_side_within_half_a_second():
    # out of the second left corner the far point still lies to the left; the right U-turn after it
    # comes 0.1-3.5 s later. Over the last 2 s the left still has the most votes
    p = traced_params(far_point=True, corner=True, corner_side_from_far=True, corner_side_votes=True)
    c = Controller(p)
    run(c, [lane(-10.0)] * 30, t0=0.0)
    run(c, [lane(10.0)] * 10, t0=1.2)
    run(c, [lane(0.0, corner_cm=p.corner_turn_cm - 1.0, corner_side=0)] * 2, t0=1.6)
    assert c.corner_since is not None and c.corner_side == 1


def test_the_far_point_before_a_turn_does_not_vote_after_it():
    # a short turn (0.6 s) to the right; the frames before it, within corner_side_keep_s, say
    # nothing of the next corner, which the few frames since show to the left
    p = traced_params(far_point=True, corner=True, corner_side_from_far=True, corner_side_votes=True,
                      corner_max_s=0.5, corner_rest_s=0.0)
    c = Controller(p)
    run(c, [lane(10.0)] * 10 + [lane(10.0, corner_cm=p.corner_turn_cm - 1.0, corner_side=1)] * 2, t0=0.0)
    assert c.corner_side == 1
    run(c, [lane(0.0)] * 2, t0=1.2)                                                 # the turn ends
    assert c.corner_since is None
    run(c, [lane(-10.0)] * 4, t0=1.3)
    run(c, [lane(0.0, corner_cm=p.corner_turn_cm - 1.0, corner_side=0)] * 2, t0=1.5)
    assert c.corner_since is not None and c.corner_side == -1


def test_a_put_back_forgets_the_far_points_votes():
    p = traced_params(far_point=True, corner=True, corner_side_from_far=True, corner_side_votes=True)
    c = Controller(p)
    run(c, [lane(10.0)] * 10, t0=0.0)
    c.forget_motion(Command.stop())
    run(c, [lane(-10.0)] * 4 + [lane(0.0, corner_cm=p.corner_turn_cm - 1.0, corner_side=0)] * 2, t0=0.5)
    assert c.corner_since is not None and c.corner_side == -1


def test_a_line_that_shows_its_side_outweighs_the_far_point():
    # Run 204440, 46.8-47.0 s: at the second right U-turn the line across showed its side, right,
    # at 15-16 cm, yet the car turned left at full lock: the far point was confused (left), and
    # frames of a line with no side had voted left; the votes outweighed the line's own side
    p = traced_params(far_point=True, corner=True, corner_side_from_far=True, corner_side_votes=True)
    c = Controller(p)
    run(c, [lane(-10.0)] * 10, t0=0.0)                                              # far point: left
    run(c, [lane(-10.0, corner_cm=p.corner_turn_cm + 5.0, corner_side=0)] * 6, t0=0.5)  # a line, no side yet
    run(c, [lane(0.0, corner_cm=p.corner_turn_cm - 1.0, corner_side=1)] * 2, t0=0.8)    # now it shows: right
    assert c.corner_since is not None and c.corner_side == 1
