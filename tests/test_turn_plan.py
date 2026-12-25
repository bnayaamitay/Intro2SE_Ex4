"""When a left corner's full lock begins by the path along the road (driver/turn_plan.py, path_lock)."""
import dataclasses
import math

import numpy as np
import pytest

from core.controls import WHEEL_CENTER, Command
from driver.controller import Controller, travel_cm_s
from driver.driver import Driver
from driver.lane import Confidence
from driver.params import Params
from driver.simple.memory import move_points
from driver.simple.path import Path
from driver.turn_plan import (TIP_SEEN_CM, UTURN_TIP_CM, APPROACH_FAR_CM, APPROACH_PULL_DEG, APPROACH_SHORT_DEG,
                              APPROACH_SIGHTINGS, STEER_LAG_S, LockPlan, UturnApproach, lock_end, lock_radius_cm)
from tests.synth import corner_chain
from tests.test_far_point import lane, run
from tests.test_uturn import U, frame, ulane
from tests.traced_world import traced_params

P = Params()
BACK = P.camera_to_rear_axle_cm


def corner(side, to_corner_cm, deg=90.0, radius_cm=6.0, lateral_cm=0.0, after_cm=30.0):
    """The road's center in the car's frame: straight on, a bend of deg to side that begins
    to_corner_cm ahead of the lens, and straight again."""
    y = np.arange(-BACK, to_corner_cm, 0.5)
    xy = [np.stack([np.zeros_like(y), y], axis=1)]
    a = np.radians(np.arange(0.0, deg + 1, 3.0))
    xy.append(np.stack([side * radius_cm * (1 - np.cos(a)), to_corner_cm + radius_cm * np.sin(a)], axis=1))
    d = np.arange(0.5, after_cm, 0.5)[:, None]
    xy.append(xy[-1][-1] + d * np.array([side * math.sin(a[-1]), math.cos(a[-1])]))
    xy = np.vstack(xy) + [lateral_cm, 0.0]
    return Path.from_points(xy, np.ones(len(xy), bool))


def driven_end(path, side, lag_cm, deg):
    """The same lock driven: lag_cm straight on, then full lock for deg; how far the rear axle is
    from the road's center then, + = to the corner's outer side."""
    p = P
    xy = move_points(path.xy, 50.0, lag_cm, p)
    r = lock_radius_cm(side, p)
    for _ in range(100):
        xy = move_points(xy, 100.0 if side > 0 else 0.0, math.radians(deg) * r / 100, p)
    (x0, y0), (x1, y1) = xy[-2], xy[-1]                         # the road after the corner
    along = np.array([x1 - x0, y1 - y0]) / math.hypot(x1 - x0, y1 - y0)
    right = (0.0 - x1) * along[1] - (-BACK - y1) * along[0]     # + = the axle to the right of it
    return -side * right


@pytest.mark.parametrize("side", [-1, 1])
@pytest.mark.parametrize("to_corner_cm", [4.0, 10.0, 14.0])
@pytest.mark.parametrize("deg", [80.0, 90.0])
def test_the_prediction_is_where_the_lock_ends(side, to_corner_cm, deg):
    path = corner(side, to_corner_cm, deg)
    assert lock_end(path, side, 1.0, P) == pytest.approx(driven_end(path, side, 1.0, deg), abs=0.3)


def test_each_cm_driven_moves_the_end_a_cm_to_the_outer_side():
    ends = [lock_end(corner(-1, d), -1, 0.0, P) for d in (16.0, 15.0, 14.0, 13.0)]
    assert np.diff(ends) == pytest.approx([1.0] * 3, abs=0.1)


def test_on_the_mat_the_circle_is_wider():
    mat = dataclasses.replace(P, on_mat=True)
    assert lock_radius_cm(-1, mat) == pytest.approx(16.4, abs=0.2)
    assert lock_end(corner(-1, 14.0), -1, 0.0, mat) > lock_end(corner(-1, 14.0), -1, 0.0, P) + 0.7


@pytest.mark.parametrize("path", [None, corner(1, 12.0), corner(-1, 12.0, deg=40.0), corner(-1, 60.0, deg=0.0)])
def test_without_a_left_corner_in_view_there_is_no_answer(path):
    assert lock_end(path, -1, 0.0, P) is None


# --- followed over the frames --------------------------------------------------------------

def test_the_plan_is_ready_when_the_end_reaches_the_wanted_place():
    plan, end, ready = LockPlan(), -5.0, None
    for i in range(60):
        plan.update(end + (0.6 if i % 2 else -0.6), 0.2)       # each frame reads it 0.6 cm off
        if plan.ready(-1.0):
            ready = end
            break
        end += 0.2
    assert ready == pytest.approx(-1.0, abs=0.6)


def test_an_end_seen_at_once_far_past_the_wanted_place_is_not_believed():
    plan = LockPlan()
    for _ in range(20):
        plan.update(6.0, 0.0)
        assert not plan.ready(-1.0)


def test_a_few_odd_frames_do_not_start_a_lock():
    plan = LockPlan()
    for i in range(10):
        plan.update(-8.0, 0.0)
    for _ in range(2):
        plan.update(-0.5, 0.0)                                 # a glance elsewhere
        assert not plan.ready(-1.0)
    plan.update(-8.0, 0.0)
    assert plan.end_cm == pytest.approx(-8.0) and not plan.ready(-1.0)


def test_the_plan_goes_with_the_corner_out_of_view():
    plan = LockPlan()
    for _ in range(6):
        plan.update(-3.0, 0.0)
    for _ in range(12):
        plan.update(None, 0.3)
        assert not plan.ready(-1.0)                            # nothing seen now: no lock on memory alone
    assert plan.end_cm is None


# --- in the controller ---------------------------------------------------------------------

ON = traced_params(far_point=True, corner=True, uturn_cue=True, corner_turn_left_cm=18.0, path_lock=True,
                   path_lock_left_cm=-1.0, corner_rest_s=1.2, corner_rest_same_side=True, speed_max=7.0)


def ahead(end_cm, side_cm=-12.0, p=ON, **kw):
    """A lane whose left lock would end at end_cm, the far point side_cm to the side."""
    return dataclasses.replace(lane(side_cm, p=p, **kw), left_lock_end_cm=end_cm)


def approach(c, p=ON, frames=200, **kw):
    """The corner comes nearer as the car drives; the predicted end at the lock, or None."""
    end = -6.0
    for i in range(frames):
        c.step(dataclasses.replace(ahead(end, p=p), **kw), i * 0.04)
        if c.corner_since is not None:
            return end
        end += max(0.0, travel_cm_s(c.last, p)) * 0.04
    return None


def test_a_left_lock_begins_by_the_path_with_no_line_in_view():
    c = Controller(ON)
    assert approach(c) == pytest.approx(-1.0, abs=0.4)
    assert c.corner_side == -1 and c.last.wheel == 0.0


def test_without_the_switch_the_path_starts_no_lock():
    p = dataclasses.replace(ON, path_lock=False)
    assert approach(Controller(p), p) is None


@pytest.mark.parametrize("right", [dict(uturn_side=1, uturn_cm=20.0, uturn_seen_cm=0.5), dict(far_side_cm=12.0),
                                   dict(corner_cm=25.0, corner_side=1)])
def test_a_road_that_goes_right_starts_no_left_lock(right):
    # the simulated and the real mat's second right U-turn: for a few frames the path bent left
    assert approach(Controller(ON), **right) is None


@pytest.mark.parametrize("seen_cm, uturn", [(1.1, False), (2.9, True)])
def test_a_lock_by_the_path_is_a_u_turns_only_with_a_tip_in_view_far_enough(seen_cm, uturn):
    # runs 20261223_230502, 87.6 s, and 20261223_144744, 282.7 s: the inner edge of the second left corner
    # looked like a tip in 3 frames just before its lock. With a U-turn's rules that lock may turn 195 deg:
    # two simulated cars turned 153 and 198 deg there and left the road
    c = Controller(ON)
    assert approach(c, uturn_side=-1, uturn_cm=15.0, uturn_seen_cm=seen_cm) is not None
    assert c.corner_side == -1 and c.in_uturn == uturn


def test_no_second_left_lock_right_after_a_left_corner():
    c = Controller(ON)
    c._corner_end_t, c._corner_end_side = 0.0, -1
    t = 0.0
    while c.corner_since is None and t < 3.0:
        t += 0.04
        c.step(ahead(-0.8), t)                                  # it stands: the end stays
        c.last = Command.stop()
    assert t == pytest.approx(ON.corner_rest_s, abs=0.1)


def test_a_path_that_shows_the_next_left_corner_needs_a_shorter_rest():
    p = dataclasses.replace(ON, path_rest_s=0.3, corner_turn_left_cm=18.0)
    for by_path, rest_s in ((True, 0.3), (False, ON.corner_rest_s)):        # a line across alone: the whole rest
        c, t = Controller(p), 0.0
        c._corner_end_t, c._corner_end_side = 0.0, -1
        while c.corner_since is None and t < 3.0:
            t += 0.04
            c.step(ahead(-0.8, p=p) if by_path else lane(0.0, corner_cm=15.0, corner_side=-1, p=p), t)
            c.last = Command.stop()
        assert c.corner_side == -1 and t == pytest.approx(rest_s, abs=0.1)


@pytest.mark.parametrize("by_line, turned_deg", [(False, 45.0), (True, 15.0)])
def test_the_old_road_ahead_does_not_end_a_lock_begun_by_the_path(by_line, turned_deg):
    # begun before the line across is near, the lock still has the old road straight ahead: simulated
    # (2026-12-24), it ended after 0.9 s and 14 deg, and the car came into the corner 4 cm late
    p = dataclasses.replace(ON, turn_by_angle=True, corner_min_s=1.0)
    c = Controller(p)
    if by_line:
        c.step(ahead(-9.0, p=p, corner_cm=p.corner_turn_left_cm - 0.5, corner_side=-1), 0.0)
    else:
        for i in range(8):
            c.step(ahead(-0.8, p=p), -0.04 * (8 - i))
            c.last = Command.stop()
    assert c.corner_since is not None
    turned = 0.0
    for i in range(200):
        c.take_yaw(-0.6)                                        # 15 deg/s to the left
        c.step(ahead(None, 0.0, p=p), 0.04 * (i + 1))           # both edges, straight ahead
        turned += 0.6
        if c.corner_since is None:
            break
    assert turned == pytest.approx(turned_deg, abs=3.0)


def test_a_put_back_forgets_the_plan():
    c = Controller(ON)
    run(c, [ahead(-3.0)] * 10)
    assert c._plan.sightings > 0
    c.forget_motion(Command.stop())
    assert c._plan.end_cm is None and c._plan.sightings == 0


@pytest.mark.parametrize("on", [True, False])
def test_the_driver_reads_the_left_corner_ahead(on):
    p = dataclasses.replace(Params(), along_path=True, corner=True, far_point=True, path_lock=on, speed_max=7.0)
    d = Driver(p, "car")
    for i in range(4):
        d.ran(Command.stop())
        lag_cm = STEER_LAG_S * travel_cm_s(d.controller.last, p)
        r = d.step(frame(corner_chain(6.0, 90.0, -1, 14.0)), 0.04 * i)
    if on:
        assert r.lane.left_lock_end_cm == pytest.approx(lock_end(corner(-1, 14.0), -1, lag_cm, p), abs=1.0)
    else:
        assert r.lane.left_lock_end_cm is None


# --- the way out of a turn into a U-turn the other way (corner_on_to_uturn) --------------------

MAT = dataclasses.replace(P, on_mat=True)


def seen_from(x_cm, y_cm, past_deg, u=1):
    """What a car sees of the island: the rear axle x_cm beside the axis and y_cm before the tip, its
    nose past_deg past the road's direction (away from the island), a U-turn to u ahead. The lane's
    heading (deg, + right; pulled into the U-turn, as on the real mat) and the tip's apex (lateral,
    forward of the lens)."""
    a = math.radians(past_deg)
    lateral = x_cm * math.cos(a) + y_cm * math.sin(a)
    forward = y_cm * math.cos(a) - x_cm * math.sin(a)
    return u * (past_deg + APPROACH_PULL_DEG), (u * lateral, forward - MAT.camera_to_rear_axle_cm)


def coming_round(x_cm, u=1, start_deg=-45.0, end_deg=0.0, wrong=lambda past, y: 0.0, p=MAT, y0=14.0):
    """An approach fed by a car that turns 1 deg a frame until its nose is end_deg past straight ahead,
    on a circle that is x_cm beside the axis there and y0 cm before the tip; wrong: how far the lane's heading is off."""
    plan, r = UturnApproach(u, p), lock_radius_cm(-u, p)
    for k in range(int(end_deg - start_deg) + 1):
        past = start_deg + k
        a = math.radians(past)
        x, y = x_cm + r * (1 - math.cos(a)), y0 - r * math.sin(a)
        heading, apex = seen_from(x, y, past, u)
        plan.update(heading + u * wrong(past, y), float(k), apex, TIP_SEEN_CM)
    return plan


@pytest.mark.parametrize("u", [1, -1])
def test_an_approach_knows_where_the_u_turns_circle_will_lie(u):
    r = lock_radius_cm(u, MAT)
    for x in (9.0, r + 0.05, r + 2.0):
        plan = coming_round(x, u)
        assert plan.past_deg == pytest.approx(0.0, abs=0.01)
        assert plan.center_cm == pytest.approx(x - r, abs=0.05)
        assert plan.fits() == (x > r)


def test_the_approach_does_not_follow_a_lane_that_bends_into_the_u_turn():
    # near the island the lane's heading was pulled 8 deg (up to 15) into the U-turn on the real mat
    plan = coming_round(9.0, wrong=lambda past, y: 20.0 if y < APPROACH_FAR_CM else 0.0)
    assert plan.past_deg == pytest.approx(0.0, abs=0.01)


def test_a_few_wrong_headings_do_not_turn_the_approach():
    plan = coming_round(9.0, wrong=lambda past, y: 40.0 if int(past) % 4 == 0 else 0.0)
    assert plan.past_deg == pytest.approx(0.0, abs=0.01)


def test_a_car_too_near_the_island_turns_on_past_straight_but_not_far():
    plan = coming_round(9.0)
    r, r0 = lock_radius_cm(1, MAT), lock_radius_cm(-1, MAT)
    assert not plan.fits()
    for past in range(1, 30):
        a = math.radians(past)
        x, y = 9.0 + r0 * (1 - math.cos(a)), 14.0 - r0 * math.sin(a)
        heading, apex = seen_from(x, y, past)
        plan.update(heading, 45.0 + past, apex, TIP_SEEN_CM)
        if plan.fits():
            break
    assert 5 <= past <= ON_TO.uturn_past_deg            # 2.8 cm short: as far as it may
    near = coming_round(r - 0.4)
    assert not near.fits()                           # 0.4 cm short: a few degrees are enough
    for past in range(1, 30):
        a = math.radians(past)
        heading, apex = seen_from(r - 0.4 + r0 * (1 - math.cos(a)), 14.0 - r0 * math.sin(a), past)
        near.update(heading, 45.0 + past, apex, TIP_SEEN_CM)
        if near.fits():
            break
    assert past < 6


@pytest.mark.parametrize("by_nose, swing_cm", [(False, 3.0), (True, 0.0), (True, 3.0)])
def test_a_turn_ends_in_time_for_the_u_turn(by_nose, swing_cm):
    # 3 cm too near the island and its tip only 8 cm ahead: turning on past straight would mend the place across the
    # road, but the nose that far out takes the circle over the U-turn's end (simulated real mat, 2026-12-25: 2 cm).
    # The car drives swing_cm more while its wheels swing over to the U-turn's lock: the turn ends that much earlier
    p = dataclasses.replace(MAT, uturn_turn_by_nose=by_nose, uturn_past_deg=18.0)
    plan, r, r0 = UturnApproach(1, p), lock_radius_cm(1, MAT), lock_radius_cm(-1, MAT)
    for past in range(-45, 30):
        a = math.radians(past)
        x, y = r - 3.0 + r0 * (1 - math.cos(a)), 8.0 - r0 * math.sin(a)
        heading, apex = seen_from(x, y, past)
        plan.update(heading, 45.0 + past, apex, TIP_SEEN_CM)
        if plan.fits(swing_cm=swing_cm):
            break
    begins = UTURN_TIP_CM + r * math.sin(math.radians(past))        # the tip ahead where this nose's circle must begin
    if by_nose:
        assert -2 <= past <= 8 and y == pytest.approx(begins + swing_cm, abs=0.6)
    else:
        assert past >= 12 and y < begins - 3.0


def test_the_turn_the_car_still_has_takes_it_nearer_to_the_island():
    # 15 deg more on the lock's circle are 4 cm along the road, and that nose needs 3 cm more to begin the U-turn
    p = dataclasses.replace(MAT, uturn_turn_by_nose=True, uturn_past_deg=40.0)
    plan = coming_round(lock_radius_cm(1, p) - 3.0, p=p, y0=10.0)
    assert plan.past_deg == pytest.approx(0.0, abs=0.01) and plan.tip_cm == pytest.approx(10.0, abs=0.1)
    assert not plan.fits() and plan.fits(still_deg=15.0)


@pytest.mark.parametrize("u", [1, -1])
def test_an_approach_goes_on_without_the_tip(u):
    # simulated hallway, 2026-12-24: glare drew a tip on the other side for 7 frames, and the turn ended
    # 31 deg short of straight ahead
    r, r0 = lock_radius_cm(u, MAT), lock_radius_cm(-u, MAT)
    plan = coming_round(r - 1.0, u, end_deg=-20.0)
    for past in range(-19, 1):
        plan.update(None, 45.0 + past, None, 0.0)
    assert plan.past_deg == pytest.approx(0.0, abs=0.01)
    assert plan.center_cm == pytest.approx(-1.0, abs=0.05)


def test_one_wrong_place_of_the_tip_moves_the_approach_only_a_little():
    plan = coming_round(9.0)
    before = plan.center_cm
    heading, apex = seen_from(9.0, 14.0, 0.0)
    plan.update(None, 45.0, (apex[0] + 5.0, apex[1]), TIP_SEEN_CM)
    assert 0.0 < plan.center_cm - before <= 2.01


def test_an_approach_says_nothing_before_it_saw_the_road_ahead():
    plan = UturnApproach(1, MAT)
    assert not plan.ready
    for k in range(APPROACH_SIGHTINGS - 1):
        plan.update(-30.0, 40.0 + k, (4.0, 20.0), 0.2 * k)
    plan.update(None, 46.0, (4.0, 20.0), 0.8)        # no lane in view
    plan.update(-20.0, 47.0, (4.0, 8.0), 1.0)        # the tip too near
    plan.update(0.0, 20.0, (4.0, 20.0), 1.1)        # the old road, still straight ahead
    plan.update(-20.0, 48.0, (4.0, 20.0), 1.2)      # enough headings, but the tip only for a moment
    assert not plan.ready and not plan.fits()
    plan.update(-20.0, 49.0, (4.0, 20.0), TIP_SEEN_CM)
    assert plan.ready


ON_TO = dataclasses.replace(U, corner_on_to_uturn=True, turn_by_angle=True, on_mat=True, corner_max_deg=150.0,
                            wheelbase_cm=P.wheelbase_cm, max_steer_deg=P.max_steer_deg,
                            max_steer_left_deg=P.max_steer_left_deg,      # the real car's circles
                            corner_rest_same_side=True, corner_rest_s=0.0, speed_max=7.06)


def comes_out(x_cm, u=1, camera=True, bends=True, tip_side=None, lost_from_deg=math.inf, p=None, deg=1.0, cm_s=None,
              seen_cm=None, c=None):
    """A turn to -u at deg a frame that comes round x_cm beside the island of a U-turn to u: the
    controller when the turn has ended, the time, how far past the road's direction the nose is and how far
    before the tip the rear axle is. tip_side: what the last 25 deg name; lost_from_deg: neither lane nor tip
    is in view from there on; cm_s: the measured speed; seen_cm: driven with the tip in view; c: a controller that
    drove before."""
    p = p or ON_TO
    c, r, y0 = c or Controller(p), lock_radius_cm(-u, p), 14.0
    turn_cm = p.corner_turn_left_cm if u > 0 else p.corner_turn_cm
    run(c, [lane(0.0, corner_cm=turn_cm - 1.0, corner_side=-u, p=p)], t0=0.0)
    for k in range(int(140 / deg)):
        past = deg * k - 80.0
        a = math.radians(past)
        y = y0 - r * math.sin(a)
        heading, apex = seen_from(x_cm + r * (1 - math.cos(a)), y, past, u)
        if bends and y < APPROACH_FAR_CM:
            heading += u * 12.0                      # near the island the lane bends into the U-turn
        side = u if y < 26.0 else 0
        if tip_side is not None and past > -25.0:
            side = tip_side
        near = dataclasses.replace(ulane(side, p=p), heading_deg=heading, target_cm=(0.0, 12.0),
                                   uturn_cm=apex[1], uturn_lateral_cm=apex[0])
        if seen_cm is not None:
            near = dataclasses.replace(near, uturn_seen_cm=seen_cm)
        if past >= lost_from_deg:
            near = lane(None, conf=Confidence.LOST, p=p)
        c.take_yaw(-u * deg if camera else None)
        if cm_s is not None:
            c.take_speed(cm_s, cm_s * 0.04)
        c.step(near, 0.04 * (k + 1))
        if c.corner_since is None:
            return c, 0.04 * (k + 1), past, y
    raise AssertionError("the turn never ended")


def leaves_at(*args, **kw):
    return comes_out(*args, **kw)[2]


@pytest.mark.parametrize("u", [1, -1])
def test_the_turn_before_a_u_turn_ends_where_the_u_turns_circle_fits(u):
    r = lock_radius_cm(u, ON_TO)
    assert leaves_at(r, u) == pytest.approx(0.0, abs=ON_TO.corner_done_frames)
    assert leaves_at(9.0, u) == pytest.approx(ON_TO.uturn_past_deg, abs=ON_TO.corner_done_frames)    # too near: on past straight
    assert -APPROACH_SHORT_DEG <= leaves_at(r + 1.5, u) < 0.0                                       # far enough already


@pytest.mark.parametrize("u", [1, -1])
def test_the_circle_may_be_wanted_farther_from_the_island(u, monkeypatch):
    r = lock_radius_cm(u, ON_TO)
    before = leaves_at(r, u)
    monkeypatch.setitem(globals(), "ON_TO", dataclasses.replace(ON_TO, uturn_center_cm=1.0, uturn_past_deg=18.0))
    assert leaves_at(r + 1.0, u) == pytest.approx(before, abs=ON_TO.corner_done_frames)     # there: straight ahead
    assert 3.0 <= leaves_at(r, u) - before <= 12.0                                          # 1 cm short of it: goes on
    assert leaves_at(9.0, u) == pytest.approx(18.0, abs=ON_TO.corner_done_frames)


@pytest.mark.parametrize("u", [1, -1])
@pytest.mark.parametrize("seen_cm", [None, 1.0])        # by the island's place, and while that is not known yet by the lane
def test_a_fast_turn_into_a_u_turn_ends_earlier_by_what_the_car_still_turns(u, seen_cm):
    # at 45 deg/s that was 15 to 20 deg on the real mat (run 20261224_235458)
    x, fast = lock_radius_cm(u, ON_TO), dataclasses.replace(ON_TO, steer_ahead_s=0.25)
    late = comes_out(x, u, deg=1.8, seen_cm=seen_cm)[2]
    c, _, past, _ = comes_out(x, u, p=fast, deg=1.8, seen_cm=seen_cm)
    assert late - past == pytest.approx(45.0 * (0.25 + 0.04 * (fast.corner_done_frames - 1)), abs=3.0)
    if seen_cm is None:
        assert c._ahead_side == u and c._ahead_past == pytest.approx(past, abs=0.5)


def test_a_fast_turn_into_a_u_turn_ends_earlier_by_the_wheels_swing():
    p = dataclasses.replace(ON_TO, uturn_turn_by_nose=True, uturn_past_deg=40.0, uturn_center_cm=6.0)
    slow, fast = (comes_out(lock_radius_cm(1, p), p=p, cm_s=cm_s)[2] for cm_s in (0.1, 30.0))
    assert slow - fast >= 3.0                                   # it drives 2 cm while the wheels swing over


def test_after_a_back_up_the_nose_is_not_known_until_the_next_turn():
    p = dataclasses.replace(ON_TO, uturn_turn_by_nose=True, uturn_turn_cm=14.0)
    c, t, _, _ = comes_out(9.0, p=p)
    assert c._came_out_before(1) and c._uturn_turn_cm(1) > 15.0
    c._start_ladder(t)
    assert not c._came_out_before(1) and c._uturn_turn_cm(1) == 14.0
    again = Controller(p)
    again._ahead_moved = True
    assert comes_out(9.0, p=p, c=again)[0]._came_out_before(1)


@pytest.mark.parametrize("tip_side", [0, -1])
def test_that_turn_does_not_end_early_when_the_tip_goes_or_jumps_to_the_other_side(tip_side):
    assert leaves_at(lock_radius_cm(1, ON_TO), tip_side=tip_side) == pytest.approx(0.0, abs=ON_TO.corner_done_frames)


def test_without_the_cameras_angle_that_turn_ends_on_the_lanes_word():
    assert leaves_at(9.0, camera=False, bends=False) == pytest.approx(-3.0, abs=ON_TO.corner_done_frames)


@pytest.mark.parametrize("u", [1, -1])
def test_the_lock_after_that_turn_is_the_u_turns_until_the_car_has_passed_the_tip(u):
    # past straight ahead the tip is out of the view, for longer than uturn_keep_s
    for share, uturn in ((0.8, True), (1.2, False)):
        c, t, _, y = comes_out(9.0, u)
        assert y > 4.0
        driven = 0.0
        while driven < share * y:
            driven += 0.04 * travel_cm_s(c.last, ON_TO)
            t += 0.04
            c.step(ulane(0, p=ON_TO), t)
        turn_cm = ON_TO.corner_turn_cm if u > 0 else ON_TO.corner_turn_left_cm
        c.step(ulane(0, corner_cm=turn_cm - 1.0, corner_side=u, p=ON_TO), t + 0.04)
        assert c.corner_side == u and c.in_uturn == uturn


def turns_with_another_tip(seen_cm, uturn=False, heading_deg=0.0, degrees=60):
    """How far a right lock turns, 1 deg a frame, with what looks like an island's tip 18 cm to the left
    and 25 cm ahead: in view from 17 deg on while the car drives seen_cm (0.2 a frame), and then only
    remembered. The lane shows one edge, which does not end a turn by itself."""
    c = Controller(dataclasses.replace(ON_TO, corner_done_confidence=int(Confidence.DASHES)))
    run(c, [ulane(1 if uturn else 0, corner_cm=ON_TO.corner_turn_cm - 1.0, corner_side=1, p=ON_TO)], t0=0.0)
    assert c.in_uturn == uturn
    for k in range(1, degrees + 1):
        so_far = min(max(0.0, 0.2 * (k - 16)), seen_cm)
        c.take_yaw(1.0)
        c.step(dataclasses.replace(ulane(-1 if so_far else 0, conf=Confidence.ONE_EDGE, p=ON_TO), heading_deg=heading_deg,
                                   uturn_seen_cm=so_far, uturn_cm=25.0, uturn_lateral_cm=-18.0), 0.04 * k)
        if c.corner_since is None:
            return k
    return degrees


@pytest.mark.parametrize("heading_deg", [0.0, -76.0])
def test_what_looks_like_another_island_for_a_moment_does_not_end_a_turn(heading_deg):
    # run 20261223_144744, 223.7-224.1 s: in the first right turn two lines cut off by the view's left side
    # looked like a tip over 1.1 cm of driving, and the turn would have ended after 23 deg
    assert turns_with_another_tip(1.1, heading_deg=heading_deg) == 60


def test_the_old_road_straight_ahead_is_not_the_road_after_the_turn():
    assert 45 <= turns_with_another_tip(5.0, heading_deg=0.0) < 60
    assert turns_with_another_tip(5.0, heading_deg=-76.0) == 60          # nor is a road to the other side


def test_a_u_turn_is_not_the_way_into_another_one():
    # simulated, 2026-12-24: in a right U-turn the outer line's own corner looked like a tip on the left; the
    # U-turn ended after 101 deg...
    assert turns_with_another_tip(5.0, uturn=True) == 60
    # ...or went on to its cap of 195, to bring the road within 3 deg of straight ahead
    c = Controller(ON_TO)
    c.corner_side, c._uturn_turn = 1, True
    assert c._done_deg(ulane(-1, p=ON_TO)) == ON_TO.corner_done_deg


@pytest.mark.parametrize("tip, end_deg", [(False, 60 - ON_TO.corner_done_deg), (True, 57)])
def test_a_tip_that_only_flickered_keeps_the_turn_going(tip, end_deg):
    # simulated, 2026-12-24: in the second left corner the island's tip came and went, and in a frame without
    # it the turn ended, 25 deg before straight ahead; the car came out of the U-turn 0.9 cm over the line
    c = Controller(ON_TO)
    run(c, [ulane(0, corner_cm=ON_TO.corner_turn_cm - 1.0, corner_side=1, p=ON_TO)], t0=0.0)
    for k in range(1, 70):
        seen = tip and 24 <= k <= 26
        c.take_yaw(1.0)
        c.step(dataclasses.replace(ulane(-1 if seen else 0, p=ON_TO), heading_deg=60.0 - k, uturn_seen_cm=0.2,
                                   uturn_cm=25.0, uturn_lateral_cm=-12.0), 0.04 * k)
        if c.corner_since is None:
            break
    assert k == pytest.approx(end_deg, abs=ON_TO.corner_done_frames)


def test_a_flickering_tip_is_in_view_for_the_sum_of_its_stretches():
    plan = UturnApproach(1, MAT)
    for k in range(APPROACH_SIGHTINGS):
        plan.update(-30.0, 40.0 + k, (4.0, 20.0), 0.2 * k)       # 0.8 cm...
    plan.update(-25.0, 45.0, None, 0.0)                          # ...then another tip took its place
    for k in range(1, 6):
        plan.update(-24.0, 45.0 + k, (4.0, 20.0), 0.2 * k)       # ...and 1.0 cm more
    assert not plan.ready
    plan.update(-18.0, 51.0, (4.0, 20.0), 1.4)
    assert plan.ready


def test_a_turn_that_ends_with_no_lane_in_view_goes_on_straight():
    # past straight ahead the tip is out of the view, and the lane may be too: the turn ends all the same, and
    # what the driver keeps doing while the lane is lost was the full lock
    c, t, _, _ = comes_out(9.0, lost_from_deg=2.0)
    assert c.last.wheel == WHEEL_CENTER and c.last.speed > 0
    c.step(lane(None, conf=Confidence.LOST, p=ON_TO), t + 0.04)
    assert c.last.wheel == WHEEL_CENTER and c.last.speed > 0


def test_the_lane_says_where_the_islands_tip_is():
    d = Driver(dataclasses.replace(P, uturn_cue=True, along_path=True), "car")
    for i in range(4):
        r = d.step(frame(corner_chain(9.0, 180.0, 1, 20.0, after_cm=40.0)), 0.04 * i)
    assert r.lane.uturn_side == 1
    assert r.lane.uturn_lateral_cm == pytest.approx(9.0, abs=1.0)       # the middle of the U-turn: one radius to the side
