"""A U-turn seen from its island's tip, in the classic driver (#50): the lane names it, the
overlay shows it, and the controller moves out for it."""
import dataclasses

import pytest

from driver.birdseye import BirdsEye
from driver.driver import Driver
from driver.overlay import TIP_RING, draw_center
from driver.params import Params
from tests.synth import STYLES, corner_chain, make_bev_chain, render_frame

P = dataclasses.replace(Params(), along_path=True, uturn_cue=True)
BE = BirdsEye(P, P.calibration("car"))
DT = 0.05


def frame(chain):
    img = render_frame(make_bev_chain(P, chain), BE)
    img[(img == 150).all(axis=2)] = STYLES["white"][0]        # the sheet goes on past the view
    return img


def drive(d, img, n=4, t0=0.0):
    r = None
    for i in range(n):
        r = d.step(img, t0 + i * DT)
    return r


def uturn(side, start_cm=20.0):
    """180 degrees around an island 6 cm wide (the real mat's), on a 12 cm road."""
    return corner_chain(9.0, 180.0, side, start_cm, after_cm=40.0)


@pytest.mark.parametrize("side", [1, -1])
def test_the_lane_names_a_u_turn_ahead(side):
    r = drive(Driver(P, "car"), frame(uturn(side)))
    assert r.lane.uturn_side == side
    assert r.lane.uturn_cm == pytest.approx(23.0, abs=2.0)      # the island's apex
    assert r.lane.uturn_seen == 4                               # in every frame of the drive


def test_without_the_switch_the_lane_names_none():
    r = drive(Driver(dataclasses.replace(P, uturn_cue=False), "car"), frame(uturn(1)))
    assert r.lane.uturn_side == 0 and r.lane.uturn_cm is None and r.uturn_image is None


def test_the_overlay_shows_the_tip():
    img = frame(uturn(1))
    r = drive(Driver(P, "car"), img)
    assert r.uturn_image is not None
    ring = (draw_center(img, r) == TIP_RING).all(axis=2)
    assert ring.any()
    assert not (draw_center(img, dataclasses.replace(r, uturn_image=None)) == TIP_RING).all(axis=2).any()


def test_the_tip_goes_once_the_car_turns_to_its_side():
    d = Driver(P, "car")
    img = frame(uturn(1))
    drive(d, img)
    assert d.path_finder.tips.active() is not None
    d.controller.corner_since, d.controller.corner_side = 0.0, 1    # the U-turn's full lock runs
    d.step(img, 4 * DT)
    assert d.path_finder.tips.active() is None


# --- the controller ------------------------------------------------------------------------

from core.controls import Command                                          # noqa: E402
from driver.controller import WHEEL_CENTER, Controller                      # noqa: E402
from tests.test_far_point import ROOM, lane, run                             # noqa: E402
from tests.traced_world import traced_params                                 # noqa: E402

U = traced_params(far_point=True, corner=True, uturn_cue=True, corner_turn_left_cm=16.0,
                  corner_min_s=1.0, corner_exit_hold_s=2.0)


def ulane(uturn_side, side_cm=0.0, p=U, **kw):
    """A lane with the far point side_cm to the side and an island's tip ahead to uturn_side."""
    return dataclasses.replace(lane(side_cm, p=p, **kw), uturn_side=uturn_side,
                               uturn_cm=15.0 if uturn_side else None, uturn_seen=20 if uturn_side else 0)


@pytest.mark.parametrize("side", [1, -1])
def test_a_tip_ahead_moves_out_to_the_u_turns_outer_side(side):
    c = Controller(U)
    run(c, [ulane(side)] * 30)
    assert c.wide_offset_cm == pytest.approx(-side * ROOM)


def test_the_tip_outweighs_a_far_point_on_the_other_side():
    # run 204554, 43.1-45.1 s: the far point flipped 16-25 cm to the left (a sign drawn beyond
    # the outer line), the move out turned back, and the car met the right U-turn mid-road
    c, off = Controller(U), Controller(dataclasses.replace(U, uturn_cue=False))
    run(c, [ulane(1, -2 * U.far_bend_full_cm)] * 30)
    run(off, [ulane(1, -2 * U.far_bend_full_cm, p=off.p)] * 30)
    assert c.wide_offset_cm == pytest.approx(-ROOM)
    assert off.wide_offset_cm == pytest.approx(ROOM)


def test_a_line_across_with_its_own_side_comes_first():
    c = Controller(U)
    run(c, [ulane(1, corner_cm=U.far_point_cm - 1.0, corner_side=-1)] * 30)
    assert c.corner_since is None and c.wide_offset_cm == pytest.approx(ROOM)


def test_out_of_a_corner_toward_a_u_turn_the_other_way():
    # the second left corner, then the right U-turn 30 cm on: the tip ahead sends the car across
    # to the U-turn's outer side at the corner's exit (as a far point seen in the turn does)
    c = Controller(U)
    run(c, [lane(0.0, corner_cm=U.corner_turn_left_cm - 1.0, corner_side=-1, p=U)], t0=0.0)
    run(c, [ulane(0, x_cm=-2.2)] * int(0.9 / 0.04), t0=0.04)
    assert c.corner_since is not None
    out = run(c, [ulane(1, x_cm=-2.2)] * int(1.5 / 0.04), t0=1.0)
    assert c.corner_since is None
    assert c.wide_offset_cm < -2.0
    assert min(cmd.wheel for cmd, _ in out) < WHEEL_CENTER - 10


def test_a_corner_with_no_side_takes_the_tips_side():
    c = Controller(U)
    run(c, [ulane(1)] * 10, t0=0.0)
    run(c, [ulane(1, corner_cm=U.corner_turn_cm - 1.0, corner_side=0)] * 2, t0=0.5)
    assert c.corner_since is not None and c.corner_side == 1


def test_without_the_switch_a_tip_changes_nothing():
    p = dataclasses.replace(U, uturn_cue=False)
    a, b = Controller(p), Controller(p)
    ra = run(a, [ulane(1, p=p)] * 20 + [ulane(1, corner_cm=p.corner_turn_cm - 1.0, corner_side=0, p=p)] * 2)
    rb = run(b, [ulane(0, p=p)] * 20 + [ulane(0, corner_cm=p.corner_turn_cm - 1.0, corner_side=0, p=p)] * 2)
    assert [x[0] for x in ra] == [x[0] for x in rb] and a.corner_since is None


# --- a U-turn's full lock: one edge ends it only later ---------------------------------------

from driver.lane import Confidence                                            # noqa: E402

LONG = dataclasses.replace(U, corner_done_confidence=2, corner_done_one_edge_s=5.0, corner_max_s=20.0,
                           uturn_done_one_edge_s=10.0)


def _right_turn_then_one_edge(p, seconds, tip=True):
    """A right corner turn begun with a tip of its side held (a U-turn) or none, then a straight
    lane of one edge for `seconds`; the controller after."""
    c = Controller(p)
    run(c, [ulane(1 if tip else 0, corner_cm=p.corner_turn_cm - 1.0, corner_side=1, p=p)], t0=0.0)
    assert c.corner_since is not None and c.corner_side == 1
    run(c, [ulane(0, conf=Confidence.ONE_EDGE, p=p)] * int(seconds / 0.04), t0=0.04)
    return c


def test_a_u_turn_does_not_end_on_one_edge_at_corner_done_one_edge_s():
    # runs 221846 (27.3 s) and 221944 (57.6 s): the second right U-turn's lock, begun from the
    # outer side, ended on one edge after 5 s, half way round (the phone: ~90 deg), and the car
    # turned left off the mat
    assert _right_turn_then_one_edge(LONG, 6.0).corner_since is not None
    assert _right_turn_then_one_edge(LONG, 10.5).corner_since is None


def test_a_corner_without_a_tip_keeps_corner_done_one_edge_s():
    assert _right_turn_then_one_edge(LONG, 6.0, tip=False).corner_since is None


@pytest.mark.parametrize("keep_s, passed_s, side, goes_on", [
    (0.5, 0.4, 1, True), (0.5, 0.6, 1, False), (0.5, 0.4, -1, False), (0.0, 0.08, 1, False)])
def test_a_tip_the_car_has_just_passed_still_makes_a_u_turn(keep_s, passed_s, side, goes_on):
    # runs 20261223_144744 and 20261223_230502: in 3 of 12 U-turns the tip was behind the car's nose
    # 0.30-0.43 s before the full lock, and the turn ended at a corner's angle, 20-25 deg too early
    p = dataclasses.replace(LONG, uturn_keep_s=keep_s)
    c = Controller(p)
    start = 0.4 + passed_s
    run(c, [ulane(side, p=p)] * 11, t0=0.0)                          # the tip, last seen at 0.4 s
    run(c, [ulane(0, p=p)] * (round(passed_s / 0.04) - 1), t0=0.44)
    run(c, [ulane(0, corner_cm=p.corner_turn_cm - 1.0, corner_side=1, p=p)], t0=start)
    assert c.corner_since is not None and c.corner_side == 1
    run(c, [ulane(0, conf=Confidence.ONE_EDGE, p=p)] * int(6.0 / 0.04), t0=start + 0.04)
    assert (c.corner_since is not None) == goes_on


@pytest.mark.parametrize("seen, passed, goes_on", [(20, True, True), (3, True, False), (4, False, True)])
def test_a_passed_tip_counts_only_when_seen_in_many_frames(seen, passed, goes_on):
    # runs 20261223_144744, 261.4 s, and 20261223_230502, 62.6 s: just out of the first left corner
    # the second one's inner edge met the lens's dark corner and looked like a tip in 3 frames;
    # remembered until 0.17-0.34 s before the full lock, it would have made the corner a U-turn.
    # A tip still ahead at the lock counts as it did (run 20261222_190012: a U-turn's, seen in 4)
    p = dataclasses.replace(LONG, uturn_keep_s=0.5)
    c = Controller(p)
    tip = dataclasses.replace(ulane(1, p=p), uturn_seen=seen)
    run(c, [tip] * 11, t0=0.0)
    start = dataclasses.replace(ulane(0 if passed else 1, corner_cm=p.corner_turn_cm - 1.0, corner_side=1, p=p),
                                uturn_seen=0 if passed else seen)
    run(c, [start], t0=0.44)
    assert c.corner_since is not None and c.corner_side == 1
    run(c, [ulane(0, conf=Confidence.ONE_EDGE, p=p)] * int(6.0 / 0.04), t0=0.48)
    assert (c.corner_since is not None) == goes_on


def test_a_put_back_forgets_the_passed_tip():
    p = dataclasses.replace(LONG, uturn_keep_s=0.5)
    c = Controller(p)
    run(c, [ulane(1, p=p)] * 11, t0=0.0)
    c.forget_motion(Command.stop())
    run(c, [ulane(0, corner_cm=p.corner_turn_cm - 1.0, corner_side=1, p=p)], t0=0.44)
    run(c, [ulane(0, conf=Confidence.ONE_EDGE, p=p)] * int(6.0 / 0.04), t0=0.48)
    assert c.corner_since is None                        # ended as a corner


def test_without_uturn_done_one_edge_s_a_u_turn_ends_as_any_turn():
    p = dataclasses.replace(LONG, uturn_done_one_edge_s=0.0)
    assert _right_turn_then_one_edge(p, 6.0).corner_since is None


# --- across to a U-turn's outer side: the wheel may pull harder --------------------------------

WIDE = dataclasses.replace(U, far_out_wheel=15.0, uturn_out_wheel=50.0)


def _wheels(p, uturn_side, n=25):
    """The road ahead bending right (its own wheel right of straight), a wide road: the shift
    toward a right U-turn's outer side pulls left against it."""
    c = Controller(p)
    return [cmd.wheel for cmd, _ in run(c, [ulane(uturn_side, x_cm=3.0, width=20.0, p=p)] * n)]


def test_across_to_a_u_turns_outer_side_the_wheel_pulls_harder():
    # run 231518, 45.9-47.3 s: out of the second left corner toward the right U-turn, far_out_wheel
    # held the wheel at 20-35; the car got 1.7 cm out of the 3.4 it had room for, and the U-turn
    # from there ended on the outer line
    harder = _wheels(WIDE, 1)
    gentle = _wheels(dataclasses.replace(WIDE, uturn_out_wheel=0.0), 1)
    assert min(harder) < min(gentle) - 5.0


def test_without_a_tip_the_move_out_stays_gentle():
    p = dataclasses.replace(WIDE, far_point=True)
    c, plain = Controller(p), Controller(dataclasses.replace(p, uturn_out_wheel=0.0))
    lanes = [ulane(0, 2 * p.far_bend_full_cm, x_cm=3.0, width=20.0, p=p)] * 25
    assert [x[0] for x in run(c, lanes)] == [x[0] for x in run(plain, lanes)]


def test_a_right_u_turn_line_ahead_does_not_hold_the_wheel_gentle():
    # run 231518, 46.7-47.2 s: the U-turn's line across in view, corner_out_right_wheel held the
    # wheel at 35 for the last half second before the lock
    p = dataclasses.replace(WIDE, corner_out_right_wheel=15.0, corner_pre_right_wheel=10.0)
    far = min(p.corner_out_from_cm, p.far_point_cm) - 1.0
    assert far > p.corner_turn_cm

    def wheels(q):
        c = Controller(q)
        return [cmd.wheel for cmd, _ in run(c, [ulane(1, corner_cm=far, corner_side=1, x_cm=3.0, width=20.0, p=q)] * 25)]

    gentle = wheels(dataclasses.replace(p, uturn_out_wheel=0.0))
    assert min(gentle) >= WHEEL_CENTER - 15.0 - 1e-6
    assert min(wheels(p)) < WHEEL_CENTER - 15.0 - 5.0
