"""A corner's full lock waits until the car's own circle ends where it should (path_wait; driver/turn_plan.py), and a
turning car is not cut off by the clock (corner_stuck_deg_s): two of the things that put the car over the lines of a
hand-drawn white board on 2026-12-24 (the third one: the floor taken for the road, tests/test_mat.py)."""
import dataclasses
import math

import numpy as np
import pytest

from core.controls import Command
from driver.controller import Controller, travel_cm_s
from driver.driver import Driver
from driver.lane import Confidence
from driver.params import CAR_PARAMS, Params, load_params
from driver.simple.path import Path
from driver.simple.points import DASH, LEFT, RIGHT, Points
from driver.turn_plan import (ENDS_KEEP_CM, ENDS_LEAST, RIGHT_TURN_DEG, STEER_LAG_S, LockEnds, lock_end,
                              lock_radius_cm, onto_middle, road_middle)
from tests.synth import corner_chain
from tests.test_far_point import lane, run
from tests.test_turn_by_angle import ANGLE, DT, LOST, feed, turn
from tests.test_turn_plan import ON, corner
from tests.test_uturn import frame

P = Params()
WAIT = dataclasses.replace(ON, path_wait=True, corner_turn_cm=17.0, corner_turn_left_cm=18.0, uturn_turn_cm=14.0,
                           path_lock_left_cm=-2.5)


# --- the road's middle as one frame shows it --------------------------------------------------

def beside(path, off_cm, at):
    """Points off_cm to the right of the path, at so many cm along it."""
    at = np.asarray(at, float)
    x, y, h = np.interp(at, path.s, path.xy[:, 0]), np.interp(at, path.s, path.xy[:, 1]), path.heading_at(at)
    return np.stack([x + off_cm * np.cos(h), y - off_cm * np.sin(h)], axis=1)


def points(*kinds):
    """Points of ((kind, xy), ...)."""
    xy = np.vstack([xy for _, xy in kinds])
    kind = np.concatenate([np.full(len(xy), k, np.int8) for k, xy in kinds])
    return Points(xy, kind, np.tile([0.0, 1.0], (len(xy), 1)), np.zeros(len(xy), bool))


def dashes(road, first=4.0, last=40.0):
    """A dashed line on the road's middle: 2 cm dashes, 5 cm apart, a point every 0.5 cm."""
    return [(DASH, beside(road, 0.0, np.arange(s, s + 2.01, 0.5))) for s in np.arange(first, last, 5.0)]


def lines(road, width_cm=12.5, at=np.arange(1.0, 45.0, 0.5)):
    return [(LEFT, beside(road, -width_cm / 2, at)), (RIGHT, beside(road, width_cm / 2, at))]


@pytest.mark.parametrize("side", [-1, 1])
@pytest.mark.parametrize("shown", [dashes, lines, lambda road: dashes(road, last=12.0) + lines(road)])
def test_a_path_off_the_middle_is_moved_onto_it(side, shown):
    """The path is one line moved in by half the road's width. With the width it kept, 16 cm where the road had 12-13,
    it lay 2-3 cm to the inner side of the dashes (the white board, simulated and in two drives)."""
    road = corner(side, 14.0)
    path = Path(beside(road, 2.0 * side, road.s), road.seen)
    assert abs(lock_end(path, side, 0.0, P) - lock_end(road, side, 0.0, P)) > 1.5
    middle = onto_middle(path, points(*shown(road)), 11.0)
    assert lock_end(middle, side, 0.0, P) == pytest.approx(lock_end(road, side, 0.0, P), abs=0.4)


@pytest.mark.parametrize("shown", [
    lambda road: dashes(road, last=12.0),                                   # nothing past the corner
    lambda road: dashes(road, first=30.0, last=31.0),                       # one dash only
    lambda road: lines(road)[:1],                                           # one line only
    lambda road: [(DASH, beside(road, 0.0, [6.0, 6.5, 16.0, 16.5, 30.0, 30.5]))]])    # specks, no dashes
def test_a_middle_not_seen_past_the_corner_says_nothing(shown):
    road = corner(1, 14.0)
    assert onto_middle(road, points(*shown(road)), 11.0) is None


def test_beside_a_dash_the_lines_are_not_asked():
    road = corner(1, 14.0)
    at = np.arange(4.0, 38.0, 0.5)
    wrong = [(LEFT, beside(road, -6.0, at)), (RIGHT, beside(road, 2.0, at))]
    for at, off in road_middle(road, points(*dashes(road), *wrong), 11.0):
        assert off == pytest.approx(0.0, abs=0.2), at


# --- the readings of the last second together ---------------------------------------------------

@pytest.mark.parametrize("side", [-1, 1])
def test_a_dash_inside_a_bend_is_one_dash(side):
    """Beside the inner side of a bend a dash is spread out along the path: its points, 0.5 cm apart, came 1 cm apart, and
    it was dropped as specks. On the simulated second pink mat the first right lock then waited for the line at 12 cm in 5
    of 8 races, and ended up to 4.9 cm too far out."""
    turn = lambda r, a: (side * (5.0 - r * math.cos(a)), 12.0 + r * math.sin(a))    # a bend of radius 5, 12 cm ahead
    bend = [turn(5.0, a) for a in np.arange(0.0, math.pi / 2, 0.05)]
    road = Path.from_points(np.array([(0.0, 0.0), *bend, (side * 20.0, 17.0)]), np.ones(len(bend) + 2, bool))
    dash = np.array([turn(2.5, a) for a in np.arange(0.5, 1.3, 0.2)])               # 2 cm long, 2.5 cm inside it
    (_, off), = road_middle(road, points((DASH, dash)), 11.0)
    assert off == pytest.approx(side * 2.5, abs=0.2)


def test_jumping_readings_do_not_reach_the_wanted_place():
    """Before the white board's first corner they jumped between -6.5 and -10.5 cm (run 20261224_145116)."""
    ends = LockEnds()
    for seen in (-10.5, -6.4, -10.3, -8.7, -1.0, -6.4, -10.1):
        ends.update(seen, 0.0)
    assert ends.end_cm == pytest.approx(-8.7)


def test_the_ends_move_with_the_car_and_go_with_the_way_driven():
    ends = LockEnds()
    for _ in range(ENDS_LEAST - 1):
        ends.update(-6.0, 0.0)
        assert ends.end_cm is None                                      # too few readings
    ends.update(-6.0, 0.0)
    for _ in range(4):
        ends.update(None, ENDS_KEEP_CM / 4)
    assert ends.end_cm == pytest.approx(-6.0 + ENDS_KEEP_CM)
    ends.update(None, 0.1)
    assert ends.end_cm is None


# --- in the controller --------------------------------------------------------------------------

def drive_up(p, side, line_cm, end_cm, see=lambda k, line, end: (line, end), frames=300, **kw):
    """The car drives up to a corner: a line across line_cm ahead, a lock begun now ending at end_cm. see: the line and
    the end that the k-th frame shows. (line, end) as they are when the lock begins, or None."""
    c, driven = Controller(p), 0.0
    for k in range(frames):
        line, end = line_cm - driven, end_cm + driven
        seen_line, seen_end = see(k, line, end)
        ahead = {"corner_cm": seen_line, "corner_side": side if seen_line is not None else 0,
                 "left_lock_end_cm" if side < 0 else "right_lock_end_cm": seen_end, **kw}
        c.step(dataclasses.replace(lane(p=p), **ahead), k * 0.04)
        if c.corner_since is not None:
            assert c.corner_side == side
            return line, end
        driven += max(0.0, travel_cm_s(c.last, p)) * 0.04
    return None


@pytest.mark.parametrize("end_at_17, line_cm", [
    (0.5, 17.0),            # on the road's middle already: at once, as before
    (-4.5, 15.0),           # the mats' right corners (-3.0 to -4.6): 2 cm later
    (-8.9, 12.0)])          # the white board's first one: until the line is 12 cm ahead, whatever the path says
def test_a_right_lock_waits_until_it_ends_at_the_middle(end_at_17, line_cm):
    line, end = drive_up(WAIT, 1, 22.0, end_at_17 - 5.0)
    assert line == pytest.approx(line_cm, abs=0.35)
    before, _ = drive_up(dataclasses.replace(WAIT, path_wait=False), 1, 22.0, end_at_17 - 5.0)
    assert before == pytest.approx(17.0, abs=0.35)


@pytest.mark.parametrize("end_at_18", [-3.0, -9.0])
def test_a_left_lock_does_not_wait(end_at_18):
    """The car's left circle needs the 18 cm (16.4 cm radius, the right one's 11.8). On the second white board, driven the
    other way round, the wait held the lock back until the line was 7-13 cm ahead, and the car left the board at the same
    corner four times in a row (runs 20261224_180222 and _180318)."""
    line, _ = drive_up(WAIT, -1, 22.0, end_at_18 - 4.0)
    assert line == pytest.approx(18.0, abs=0.35)


@pytest.mark.parametrize("right_end, left_frames", [(-28.0, 1), (-8.0, 6)])
def test_a_path_to_the_right_does_not_make_a_left_corner_a_right_one(right_end, left_frames):
    """There the path bent to the right 30 cm beyond the corner, and one of the four locks was a right one. So it must be
    the near corner that it shows, and a line that several frames read as a left one is one."""
    c = Controller(dataclasses.replace(WAIT, corner_side_votes=True))
    seen = dataclasses.replace(lane(p=WAIT), corner_cm=20.0, right_lock_end_cm=right_end)
    left = dataclasses.replace(seen, corner_side=-1)
    run(c, [seen] * (7 - left_frames) + [left] * (left_frames - 1) + [dataclasses.replace(left, corner_cm=17.0)])
    assert c.corner_side == -1


def test_a_corner_the_path_does_not_show_locks_at_the_lines_distance():
    assert drive_up(WAIT, 1, 22.0, -12.0, lambda k, line, end: (line, None))[0] == pytest.approx(17.0, abs=0.35)


def test_a_frame_that_reads_it_wrong_neither_begins_the_lock_nor_holds_it_back():
    for wrong in (4.0, -4.0):
        see = lambda k, line, end: (line, end + (wrong if k % 4 == 0 else 0.0))
        assert drive_up(WAIT, 1, 22.0, -9.5, see)[1] == pytest.approx(-2.5, abs=0.5)


@pytest.mark.parametrize("line_too", [True, False])
def test_the_lock_comes_also_when_the_corner_is_lost_on_the_way(line_too):
    see = lambda k, line, end: (None if line_too and line < 16.0 else line, end if line > 16.0 else None)
    line, end = drive_up(WAIT, 1, 22.0, -10.5, see)
    assert end == pytest.approx(-2.5, abs=0.4)
    line, end = drive_up(WAIT, 1, 22.0, -16.0, see)                      # it would wait too long: the line ends it
    assert line == pytest.approx(12.0, abs=0.5)


def test_the_wait_is_over_at_its_own_line_whatever_the_path_shows_then():
    """The line is lost at 15 cm, and the path's next reading is of the corner after this one."""
    see = lambda k, line, end: (line, end) if line > 15.0 else (None, end - 13.0)
    assert drive_up(WAIT, 1, 22.0, -12.0, see)[0] == pytest.approx(12.0, abs=0.5)


@pytest.mark.parametrize("wrong_cm", [7.7, 11.5])
def test_another_line_nearer_does_not_end_the_wait(wrong_cm):
    see = lambda k, line, end: (wrong_cm if 15.0 < line < 15.5 else line, end)
    line, end = drive_up(WAIT, 1, 22.0, -10.5, see)
    assert end == pytest.approx(-2.5, abs=0.3) and line == pytest.approx(14.0, abs=0.3)


@pytest.mark.parametrize("end_at_14, line_cm", [(-1.0, 14.0), (-3.5, 13.0)])
def test_a_u_turn_waits_for_its_line_and_for_its_end(end_at_14, line_cm):
    line, _ = drive_up(WAIT, 1, 22.0, end_at_14 - 8.0, uturn_side=1, uturn_cm=20.0, uturn_seen_cm=5.0)
    assert line == pytest.approx(line_cm, abs=0.35)


@pytest.mark.parametrize("at_cm_s, cm_s, line_cm", [(0.0, 17.0, 14.0), (9.0, 8.0, 14.0), (9.0, 17.0, 16.0)])
def test_a_faster_car_begins_a_u_turns_lock_earlier(at_cm_s, cm_s, line_cm):
    c, line = Controller(dataclasses.replace(WAIT, uturn_turn_at_cm_s=at_cm_s)), 22.0
    for k in range(200):
        c.take_speed(cm_s, cm_s * 0.02)
        c.step(dataclasses.replace(lane(p=WAIT), corner_cm=line, corner_side=1, right_lock_end_cm=-1.0,
                                   uturn_side=1, uturn_cm=20.0, uturn_seen_cm=5.0), k * 0.02)
        if c.corner_since is not None:
            break
        line -= cm_s * 0.02
    assert c.in_uturn and line == pytest.approx(line_cm, abs=0.4)


@pytest.mark.parametrize("side, at_cm_s, cm_s, line_cm", [(1, 0.0, 25.0, 17.0), (1, 12.0, 11.0, 17.0),
                                                          (1, 12.0, 24.0, 20.0), (-1, 12.0, 24.0, 21.0)])
def test_a_faster_car_begins_a_corners_lock_earlier(side, at_cm_s, cm_s, line_cm):
    """0.25 s at 12 cm/s more are 3 cm: the line at which a corner's lock may begin is that much farther ahead."""
    c, line = Controller(dataclasses.replace(WAIT, corner_turn_at_cm_s=at_cm_s)), 28.0
    for k in range(400):
        c.take_speed(cm_s, cm_s * 0.01)
        c.step(dataclasses.replace(lane(p=WAIT), corner_cm=line, corner_side=side), k * 0.01)
        if c.corner_since is not None:
            break
        line -= cm_s * 0.01
    assert c.corner_side == side and line == pytest.approx(line_cm, abs=0.3)
    assert Params().corner_turn_at_cm_s == 0.0


def into_the_u_turn(past_deg, side=1, yaw_deg=0.0, ahead_cm=40.0, **kw):
    """The line's distance when the U-turn's lock begins, after a turn the other way that left the nose past_deg past
    the road's direction (away from the island), and the car turning on by yaw_deg (+ right) on the way."""
    c, line, n = Controller(dataclasses.replace(WAIT, uturn_turn_by_nose=True, **kw)), 26.0, 0
    c._ahead_side, c._ahead_cm, c._ahead_past = side, ahead_cm, past_deg
    for k in range(200):
        c.take_speed(8.0, 8.0 * 0.02)
        c.take_yaw(yaw_deg / 20 if k < 20 else 0.0)
        c.step(dataclasses.replace(lane(p=WAIT), corner_cm=line, corner_side=side, uturn_side=side,
                                   uturn_cm=20.0, uturn_seen_cm=5.0), k * 0.02)
        if c.corner_since is not None:
            break
        line -= 8.0 * 0.02
    assert c.in_uturn
    return line


@pytest.mark.parametrize("side", [-1, 1])
def test_a_u_turn_begins_earlier_for_a_nose_past_the_road(side):
    # the circle of a car whose nose points 15 deg away from the island reaches 0.26 radius deeper into the U-turn
    r, back = lock_radius_cm(side, WAIT), WAIT.camera_to_rear_axle_cm
    for past in (-10.0, 0.0, 15.0):
        a = math.radians(past)
        wanted = (14.0 + back + r * math.sin(a)) / math.cos(a) - back
        assert into_the_u_turn(past, side) == pytest.approx(wanted, abs=0.35)
    assert into_the_u_turn(15.0, side) - into_the_u_turn(0.0, side) > 3.0


def test_the_nose_is_followed_on_the_way_to_the_u_turn():
    assert into_the_u_turn(15.0, yaw_deg=15.0) == pytest.approx(into_the_u_turn(0.0), abs=0.35)
    assert into_the_u_turn(15.0, side=-1, yaw_deg=-15.0) == pytest.approx(into_the_u_turn(0.0, side=-1), abs=0.35)


def test_the_turn_the_car_still_has_counts_for_the_nose():
    # the lock before the U-turn has just ended: the car turns on for 0.25 s, 12-15 deg on the real mat
    now = Controller(dataclasses.replace(WAIT, uturn_turn_by_nose=True, steer_ahead_s=0.25))
    now._ahead_side, now._ahead_cm, now._ahead_past = 1, 40.0, 5.0
    straight = now._uturn_turn_cm(1)
    now._move = (0.0, 3.0, math.radians(-12.0))
    r, back, a = lock_radius_cm(1, WAIT), WAIT.camera_to_rear_axle_cm, math.radians(17.0)
    assert now._uturn_turn_cm(1) == pytest.approx((14.0 + back + r * math.sin(a)) / math.cos(a) - back)
    assert now._uturn_turn_cm(1) > straight + 2.0


@pytest.mark.parametrize("ago_s, sooner_cm", [(0.0, 1.4), (0.04, 0.6), (0.5, 0.0)])
def test_a_u_turn_begins_earlier_while_the_wheels_come_back_from_the_other_lock(ago_s, sooner_cm):
    # from lock to lock they need 0.07 s more than from straight ahead: 1.4 cm at 20 cm/s
    c = Controller(dataclasses.replace(WAIT, uturn_turn_by_nose=True))
    c._ahead_side, c._ahead_cm, c._ahead_past = 1, 40.0, 0.0
    c.take_speed(20.0, 0.4)
    c._last_t = 10.0
    straight = c._uturn_turn_cm(1)
    c._corner_end_t = 10.0 - ago_s
    assert c._uturn_turn_cm(1) - straight == pytest.approx(sooner_cm, abs=0.05)


@pytest.mark.parametrize("ahead_cm, frames", [(10.0, 1), (0.0, 2)])
def test_a_u_turn_the_last_turn_came_out_before_needs_no_second_frame_of_its_line(ahead_cm, frames):
    # its island was seen all the way: waiting for a second frame took the lock 1.4 cm deeper at 18 cm/s
    c = Controller(dataclasses.replace(WAIT, uturn_turn_by_nose=True, corner_line_frames=2))
    c._ahead_side, c._ahead_cm, c._ahead_past = 1, ahead_cm, 0.0
    near = dataclasses.replace(lane(p=WAIT), corner_cm=13.0, corner_side=1, uturn_side=1, uturn_cm=5.0, uturn_seen_cm=5.0)
    for k in range(1, 4):
        c.step(near, k * DT)
        if c.in_corner:
            break
    assert c.in_uturn and k == frames


def test_a_u_turn_with_no_turn_just_before_it_begins_as_ever():
    assert into_the_u_turn(15.0, ahead_cm=0.0) == pytest.approx(14.0, abs=0.35)
    assert not Params().uturn_turn_by_nose


def test_a_wrong_near_line_does_not_cut_a_u_turns_way_short():
    see = lambda k, line, end: (line if line > 16.0 else 9.0, end)
    line, _ = drive_up(WAIT, 1, 22.0, -9.0, see, uturn_side=1, uturn_cm=20.0, uturn_seen_cm=5.0)
    assert line == pytest.approx(14.0, abs=0.35)


def test_a_tip_seen_during_the_wait_makes_it_a_u_turn():
    c = Controller(WAIT)
    near = dataclasses.replace(lane(p=WAIT), corner_cm=13.5, corner_side=1, right_lock_end_cm=-6.0)
    run(c, [dataclasses.replace(near, corner_cm=20.0)] * 4 + [near] * 4)
    assert c.corner_since is None and c._wait_cm is not None
    tip = dataclasses.replace(near, uturn_side=1, uturn_cm=12.0, uturn_seen_cm=5.0, corner_cm=11.5)
    run(c, [tip] * 2, t0=0.32)
    assert c.corner_side == 1 and c.in_uturn


def test_a_put_back_forgets_the_wait_and_the_ends():
    c = Controller(WAIT)
    near = dataclasses.replace(lane(p=WAIT), corner_cm=16.5, corner_side=1, right_lock_end_cm=-4.0)
    run(c, [dataclasses.replace(near, corner_cm=20.0)] * 4 + [near] * 2)
    assert c._wait_cm is not None and c._ends[1].end_cm is not None
    c.forget_motion(Command.stop())
    assert c._wait_cm is None and c._ends[1].end_cm is None
    run(c, [lane(p=WAIT)] * 60, t0=0.24)
    assert c.corner_since is None


def test_the_path_names_the_side_of_a_right_corner_whose_line_reads_left():
    """Simulated on real_board2: before the first corner the line had no side in most frames, one of the last second
    read left, and the car locked left with 9 frames of the path showing the road to the right."""
    far = dataclasses.replace(lane(p=WAIT), corner_cm=20.0, corner_side=0)
    near = dataclasses.replace(far, corner_cm=11.5, corner_side=-1)
    for ends, side in ((dict(right_lock_end_cm=-1.0), 1), (dict(right_lock_end_cm=-1.0, left_lock_end_cm=-1.0), -1), ({}, -1)):
        c = Controller(dataclasses.replace(WAIT, path_lock=False))
        run(c, [dataclasses.replace(far, **ends)] * 6 + [dataclasses.replace(near, **ends)])
        assert c.corner_side == side, ends


CAR = load_params(CAR_PARAMS)
ON_MAT = dataclasses.replace(WAIT, on_mat=True, max_steer_deg=CAR.max_steer_deg, max_steer_left_deg=CAR.max_steer_left_deg,
                             wheelbase_cm=CAR.wheelbase_cm, camera_to_rear_axle_cm=CAR.camera_to_rear_axle_cm)


def around_an_island(tip_cm, see=lambda k, tip: tip, road_cm=11.0, **kw):
    """The car drives up to a left U-turn whose island's tip is tip_cm ahead. The path cuts in front of the tip: by it a
    lock begun at any moment ends at the middle. How far ahead the tip is when the lock begins."""
    c, driven = Controller(ON_MAT), 0.0
    for k in range(400):
        tip = tip_cm - driven
        seen = see(k, tip)
        ahead = dict(uturn_side=-1, uturn_cm=seen, uturn_seen_cm=4.0) if seen is not None else {}
        c.step(dataclasses.replace(lane(p=WAIT), left_lock_end_cm=-1.9, road_width_cm=road_cm, **ahead, **kw), k * 0.04)
        if c.corner_since is not None:
            assert c.corner_side == -1
            return tip
        driven += max(0.0, travel_cm_s(c.last, ON_MAT)) * 0.04
    return None


def test_a_left_lock_by_the_path_waits_for_the_islands_tip():
    """The second white board, runs 20261224_173827 (40.6 s) and _173948 (25.0 s): in single frames the path cut in front
    of the island, and the lock began with its tip 18 and 16.5 cm ahead: the car drove into the island. (The 14 other left
    locks of that day: no tip in view any more, or right beside the car.)"""
    assert around_an_island(22.0) == pytest.approx(10.0, abs=1.5)
    wide = around_an_island(22.0, road_cm=15.0)
    assert wide < around_an_island(22.0) - 1.0                      # its middle is farther beyond the tip


def test_a_tip_lost_on_the_way_still_holds_the_lock_back():
    assert around_an_island(22.0, lambda k, tip: tip if tip > 15.0 else None) == pytest.approx(10.0, abs=1.5)


def test_no_tip_to_the_left_holds_no_lock_back():
    assert around_an_island(22.0, lambda k, tip: None) > 20.5
    c = Controller(ON_MAT)
    ahead = dataclasses.replace(lane(p=WAIT), uturn_side=-1, uturn_cm=17.0, uturn_seen_cm=4.0)
    run(c, [ahead] * 4)
    c.forget_motion(Command.stop())                                 # carried elsewhere
    run(c, [dataclasses.replace(lane(p=WAIT), left_lock_end_cm=-1.9)] * 10, t0=0.16)
    assert c.corner_side == -1


@pytest.mark.parametrize("frames, locks", [(1, True), (2, False)])
def test_one_frames_line_across_begins_no_lock(frames, locks):
    """Run 20261224_145116, 109.4 s: on a straight, both edges in view, one frame showed a line 6.8 cm ahead."""
    c = Controller(dataclasses.replace(WAIT, corner_line_frames=frames))
    line = dataclasses.replace(lane(p=WAIT), corner_cm=6.8, corner_side=-1)
    run(c, [lane(p=WAIT)] * 10)
    c.step(line, 0.40)
    assert (c.corner_since is not None) == locks
    if not locks:
        run(c, [lane(p=WAIT)] * 4, t0=0.44)                              # gone again
        c.step(line, 0.60)
        assert c.corner_since is None
        run(c, [lane(p=WAIT), line], t0=0.64)                            # two of the last four frames
        assert c.corner_side == -1


def test_the_lines_from_before_a_turn_do_not_count_after_it():
    c = Controller(dataclasses.replace(WAIT, corner_line_frames=2, path_wait=False))
    line = dataclasses.replace(lane(p=WAIT), corner_cm=10.0, corner_side=1)
    run(c, [line] * 4)
    assert c.corner_side == 1 and not any(c._line_seen)


@pytest.mark.parametrize("line_cm, turned, over", [
    (17.5, 14.0, False),        # the corner's own line is still ahead
    (None, 14.0, True),         # nothing lies across the road: there was no corner
    (17.5, 60.0, True)])        # far enough round: that is the next road's line
def test_a_lock_is_not_over_while_its_line_is_still_ahead(line_cm, turned, over):
    """The second white board, run 20261224_182022: in all four laps the left lock begun with the line 18 cm ahead was
    dropped after 14 deg, because the old road still lay straight ahead. The car locked again, once to the right."""
    p = dataclasses.replace(ANGLE, corner_done_line_cm=16.0)
    c = turn(p, tip=False)
    n = int(2.0 / DT)
    t = feed(c, LOST, turned / n, n)
    assert c.corner_since is not None
    feed(c, dataclasses.replace(lane(p=p), corner_cm=line_cm), 0.0, 10, t0=t)
    assert (c.corner_since is None) == over


# --- a slow turn is not a stuck car -------------------------------------------------------------

def test_a_slow_turn_goes_on_past_corner_max_s():
    """On the white board the car turned 8-10 deg/s, and 15 s ended two locks after 120 and 131 deg (145116)."""
    p = dataclasses.replace(ANGLE, corner_max_s=15.0, corner_stuck_deg_s=5.0, corner_max_deg=140.0)
    c = turn(p, tip=False)
    t = feed(c, LOST, 8.0 * DT, int(16.5 / DT))                          # 132 deg
    assert c.corner_since is not None
    feed(c, LOST, 8.0 * DT, int(1.5 / DT), t0=t)
    assert c.corner_since is None                                        # past its 140 deg
    old = turn(dataclasses.replace(p, corner_stuck_deg_s=0.0), tip=False)
    feed(old, LOST, 8.0 * DT, int(15.2 / DT))
    assert old.corner_since is None


@pytest.mark.parametrize("first_s", [4.0, 7.0])
def test_a_car_that_gets_stuck_in_the_turn_still_stops(first_s):
    """80 or 140 deg, then it stands. By the average of the whole turn the second one went on until 28 s."""
    c = turn(dataclasses.replace(ANGLE, corner_max_s=15.0, corner_stuck_deg_s=5.0), tip=False)
    t = feed(c, LOST, 20.0 * DT, int(first_s / DT))
    t = feed(c, LOST, 0.0, int((14.5 - first_s) / DT), t0=t)
    assert c.corner_since is not None
    feed(c, LOST, 0.0, int(1.0 / DT), t0=t)
    assert c.corner_since is None


def test_a_car_that_gets_stuck_after_corner_max_s_stops_soon():
    c = turn(dataclasses.replace(ANGLE, corner_max_s=15.0, corner_stuck_deg_s=5.0), tip=False)
    t = feed(c, LOST, 8.0 * DT, int(16.0 / DT))
    feed(c, LOST, 0.0, int(3.2 / DT), t0=t)
    assert c.corner_since is None


# --- in the driver ------------------------------------------------------------------------------

DRIVES = dataclasses.replace(Params(), along_path=True, corner=True, far_point=True, path_lock=True, path_wait=True,
                             speed_max=7.0)


@pytest.mark.parametrize("side", [-1, 1])
@pytest.mark.parametrize("on", [True, False])
def test_the_driver_reads_where_a_lock_to_either_side_ends(side, on):
    p = dataclasses.replace(DRIVES, path_wait=on)
    d = Driver(p, "car")
    for i in range(4):
        d.ran(Command.stop())
        lag_cm = STEER_LAG_S * travel_cm_s(d.controller.last, p)
        r = d.step(frame(corner_chain(6.0, 90.0, side, 14.0)), 0.04 * i)
    ends = {-1: r.lane.left_lock_end_cm, 1: r.lane.right_lock_end_cm}
    assert ends[-side] is None
    if side > 0 and not on:
        assert ends[1] is None
    else:
        assert ends[side] == pytest.approx(lock_end(corner(side, 14.0), side, lag_cm, p), abs=1.0)


def test_a_path_beside_the_road_says_nothing(monkeypatch):
    """Simulated on real_board2: the path followed the floor's joints beside the board for 4 frames, with the lane well
    in view, and the car locked left on a straight."""
    d = Driver(DRIVES, "car")
    straight = corner_chain(6.0, 0.0, -1, 40.0)
    for off_cm, seen in ((0.0, True), (-9.0, False)):
        monkeypatch.setattr(d.path_finder, "find", lambda *a, **k: corner(-1, 12.0, lateral_cm=off_cm))
        lane_seen = d.step(frame(straight), 0.0).lane
        assert lane_seen.confidence >= Confidence.DASHES and (lane_seen.left_lock_end_cm is not None) == seen


@pytest.mark.parametrize("off_cm, left", [(0.0, True), (-4.0, True), (-9.0, False), (9.0, False)])
def test_one_edge_beside_the_path_allows_no_left_lock(off_cm, left, monkeypatch):
    """Simulated on real_board: in a wide right bend with only its outer line in view, the path left the road to the left
    across that line for 5 frames, and the car locked left and left the board."""
    d = Driver(DRIVES, "car")
    find = d.lane_finder.find
    monkeypatch.setattr(d.lane_finder, "find", lambda *a: dataclasses.replace(find(*a), confidence=Confidence.ONE_EDGE))
    monkeypatch.setattr("driver.driver.onto_middle", lambda path, *a: path)
    straight = frame(corner_chain(6.0, 0.0, -1, 40.0))
    monkeypatch.setattr(d.path_finder, "find", lambda *a, **k: corner(-1, 12.0, lateral_cm=off_cm))
    assert (d.step(straight, 0.0).lane.left_lock_end_cm is not None) == left
    monkeypatch.setattr(d.path_finder, "find", lambda *a, **k: corner(1, 12.0, lateral_cm=off_cm))
    assert d.step(straight, 0.04).lane.right_lock_end_cm is not None        # to the right it only makes a lock wait


def test_the_real_cars_files_drive_by_these_rules():
    for name in ("classic_circle", "classic_circle_step1", "classic_circle_step2"):
        p = load_params(CAR_PARAMS.with_name(name + ".json"))
        assert p.path_wait and p.corner_line_frames == 2 and p.corner_stuck_deg_s == 5.0
