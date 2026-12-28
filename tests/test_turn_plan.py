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
from driver.turn_plan import (LapMemory, TIP_SEEN_CM, UTURN_TIP_CM, APPROACH_FAR_CM, APPROACH_PULL_DEG, APPROACH_SHORT_DEG,
                              APPROACH_SIGHTINGS, STEER_LAG_S, LockPlan, UturnApproach, lock_end, lock_radius_cm,
                              turn_end)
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


def test_an_end_past_the_wanted_place_is_believed_when_a_line_shows_the_corner_too():
    plan = LockPlan()
    for n in range(3):
        assert not plan.ready(-1.0, line=True)
        plan.update(6.0, 0.0)
    assert plan.ready(-1.0, line=True) and not plan.ready(-1.0)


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


@pytest.mark.parametrize("on, line_cm, ended_s, last, begins", [
    (True, 2.0, 0.0, -1, True), (False, 2.0, 0.0, -1, False),
    (True, -1.0, 0.0, -1, True), (False, -1.0, 0.0, -1, False),                 # near enough for a lock of its own, which rests
    (True, None, 0.0, -1, False), (True, 2.0, -1.0, -1, False), (True, 2.0, 0.0, 1, False)])
def test_the_second_of_two_left_corners_may_be_late_when_a_line_shows_it_too(on, line_cm, ended_s, last, begins):
    # run 20261225_123822, 93.6 s: the car came out of the first left corner wide, the second one was known 3 cm
    # late, and the lock waited for the line across until corner_rest_s was over: 5 cm too near the U-turn's island
    p = dataclasses.replace(ON, path_rest_s=0.2, path_lock_again=on)
    c, t = Controller(p), 0.0
    c._corner_end_t, c._corner_end_side = ended_s, last
    seen = dict(corner_cm=p.corner_turn_left_cm + line_cm, corner_side=-1) if line_cm is not None else {}
    while c.corner_since is None and t < 0.9:
        t += 0.04
        c.step(ahead(p.path_lock_left_cm + 4.0, p=p, **seen), t)
        c.last = Command.stop()
    assert (c.corner_side == -1) == begins
    if begins:
        assert t == pytest.approx(p.path_rest_s, abs=0.05)


@pytest.mark.parametrize("frames, last, begins", [(4, -1, True), (0, -1, False), (4, 1, False), (5, -1, False)])
@pytest.mark.parametrize("odd_cm", [None, -7.0])
def test_the_second_of_two_left_corners_needs_fewer_frames_that_agree(frames, last, begins, odd_cm):
    # run 20261225_134705, 21.0 s: four frames agreed, the next one was odd, then the path was out of sight for 0.4 s
    p = dataclasses.replace(ON, path_rest_s=0.2, path_lock_again=True, path_again_frames=frames, path_lock_left_cm=-2.5)
    c = Controller(p)
    c._corner_end_t, c._corner_end_side = -0.7, last
    for i in range(4):
        c.step(ahead(-2.6, p=p), 0.04 * i)
        c.last = Command.stop()
        assert c.corner_since is None
    c._plan.end_cm = -2.4                                       # (it has come nearer)
    c.step(ahead(odd_cm, p=p), 0.16)
    assert (c.corner_side == -1) == begins


# Run 20261227_001657 (step 15), the first lap's second left corner: seconds since the first one's lock ended, where the path
# said that a lock would end (cm), and how far the car drove (cm) and turned (deg, + right) since the frame before
SWINGING = [(0.034, -3.0, 0.89, -2.8), (0.075, -3.0, 0.92, -3.3), (0.106, -3.1, 0.71, -3.1), (0.174, -3.7, 1.28, -4.6),
            (0.205, -3.0, 0.70, 0.7), (0.234, -2.0, 0.73, 1.0), (0.273, -0.5, 1.00, 0.9), (0.305, 0.1, 0.59, 0.9)]


@pytest.mark.parametrize("by_yaw, begins_s", [(True, 0.234), (False, None)])
def test_a_car_that_still_turns_moves_the_end_of_the_next_left_lock_back(monkeypatch, by_yaw, begins_s):
    # each of these degrees to the left takes the lock's end 0.3 cm back: the readings stood still while the car drove 4 cm,
    # seemed to disagree, and were begun anew. The lock came 0.17 s late, and the car out of the U-turn after it 0.2 cm
    # from the line
    p = dataclasses.replace(ON, path_rest_s=0.2, path_lock_again=True, path_again_frames=4, path_lock_left_cm=-2.5,
                            path_again_by_yaw=by_yaw)
    c, begun = Controller(p), None
    c._corner_end_t, c._corner_end_side = 0.0, -1
    for t, end_cm, driven_cm, yaw_deg in SWINGING:
        monkeypatch.setattr(c, "_driven_cm", lambda cm=driven_cm: cm)
        c.take_yaw(yaw_deg)
        c.step(ahead(end_cm, p=p), t)
        if c.corner_since is not None:
            begun = t
            break
    assert begun == begins_s
    assert not Params().path_again_by_yaw


@pytest.mark.parametrize("last, turning_cm", [(-1, lock_radius_cm(-1, ON) * math.radians(2.0)), (1, 0.0), (0, 0.0)])
def test_the_end_moves_with_the_turning_only_after_a_left_lock_and_with_a_yaw(monkeypatch, last, turning_cm):
    c = Controller(dataclasses.replace(ON, path_lock_again=True, path_again_by_yaw=True))
    c._corner_end_t, c._corner_end_side = 0.0, last
    monkeypatch.setattr(c, "_driven_cm", lambda: 0.5)
    for i, yaw_deg in enumerate((None, None, 2.0)):
        c.take_yaw(yaw_deg)
        c.step(ahead(-8.0 if i == 0 else None), 0.04 * i)
    assert c._plan.end_cm == pytest.approx(-8.0 + 0.5 + 0.5 + turning_cm)


def test_nor_does_the_second_left_corner_begin_by_memory_alone_or_far_too_late():
    for end_cm, driven_cm, ready in ((-2.6, (0.2,), True), (-2.6, (0.0, 0.2), False), (2.0, (0.0,), False)):
        plan = LockPlan()
        for _ in range(5):
            plan.update(end_cm, 0.0)
        for cm in driven_cm:                                    # the path is out of sight, for one frame or for two
            assert not plan.ready(-2.5, again_frames=4)
            plan.update(None, cm)
        assert plan.ready(-2.5, again_frames=4) == ready


def test_a_line_that_names_no_side_shows_no_second_left_corner():
    # the far point's word may be from before the first one: it counts for corner_side_keep_s
    p = dataclasses.replace(ON, path_rest_s=0.2, path_lock_again=True, corner_side_from_far=True)
    c, t = Controller(p), 0.0
    c._corner_end_t, c._corner_end_side, c._far_side, c._far_side_t = 0.0, -1, -1, 0.0
    while c.corner_since is None and t < 0.55:
        t += 0.04
        c.step(ahead(p.path_lock_left_cm + 4.0, p=p, corner_cm=p.corner_turn_left_cm + 2.0, corner_side=0), t)
        c.last = Command.stop()
    assert c.corner_since is None and c._seen_side == -1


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
              seen_cm=None, c=None, other_way=(), tip_from_deg=-math.inf):
    """A turn to -u at deg a frame that comes round x_cm beside the island of a U-turn to u: the
    controller when the turn has ended, the time, how far past the road's direction the nose is and how far
    before the tip the rear axle is. tip_side: what the last 25 deg name; lost_from_deg: neither lane nor tip
    is in view from there on; cm_s: the measured speed; seen_cm: driven with the tip in view; c: a controller that
    drove before; other_way: the frames (deg past the road) that show a road 35 deg to the U-turn's side; tip_from_deg: the
    tip is in view only from there on."""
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
        side = u if y < 26.0 and past >= tip_from_deg else 0
        if tip_side is not None and past > -25.0:
            side = tip_side
        near = dataclasses.replace(ulane(side, p=p), heading_deg=heading, target_cm=(0.0, 12.0),
                                   uturn_cm=apex[1], uturn_lateral_cm=apex[0])
        if seen_cm is not None:
            near = dataclasses.replace(near, uturn_seen_cm=seen_cm)
        if past in other_way:
            near = dataclasses.replace(near, heading_deg=u * 35.0, target_cm=(u * 3.0, 12.0))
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


@pytest.mark.parametrize("u", [1, -1])
def test_a_turn_goes_on_until_the_place_of_the_island_it_sees_is_known(u):
    # run 20261225_121916: the lane's word ended it after 70 and 74 deg, the tip in view for 3 frames, and the car came
    # into the U-turn 11 and 21 deg short; in the lap where the place was known it went on to 98 deg
    x, p = lock_radius_cm(u, ON_TO), dataclasses.replace(ON_TO, steer_ahead_s=0.25)
    waits = dataclasses.replace(p, uturn_wait_deg=85.0)
    early, late = (comes_out(x, u, p=q, deg=1.8, seen_cm=1.0)[2] + 80.0 for q in (p, waits))      # how far it turned
    assert early < 70.0 and 84.0 <= late <= 88.0
    # the lane said that the turn may end: at 85 deg it does, whatever is in view then (simulated, it went on to 150)
    c, t, past, _ = comes_out(x, u, p=waits, deg=1.8, seen_cm=1.0, lost_from_deg=-5.0)
    assert 84.0 <= past + 80.0 <= 88.0 and c.last.wheel == 50.0                                    # ...and straight on
    c._open_cm = 1.0                                                                              # (path_open_cm)
    run(c, [lane(0.0, corner_cm=10.0, corner_side=u, p=waits)] * waits.corner_line_frames, t0=t + 1.0)
    assert c.corner_side == u and not c._end_waits and c._open_cm is None                          # the next lock starts anew
    assert comes_out(x, u, p=waits, deg=1.8)[2] == comes_out(x, u, p=p, deg=1.8)[2]               # known: no wait


@pytest.mark.parametrize("u", [1, -1])
def test_the_islands_place_may_end_that_turn_at_once(u):
    # run 20261227_122811, 27.3 and 40.0 s: the third frame that agreed came 60 and 180 ms after the first
    p = dataclasses.replace(ON_TO, steer_ahead_s=0.25, corner_min_deg=45.0)
    once = dataclasses.replace(p, uturn_fits_at_once=True)
    for deg in (1.8, 3.6):                                          # 45 and 90 deg/s
        c, _, past, _ = comes_out(lock_radius_cm(u, p), u, p=once, deg=deg)
        assert c._corner_done == 1
        assert past == pytest.approx(leaves_at(lock_radius_cm(u, p), u, p=p, deg=deg), abs=1.5 * deg)      # pictures without a gap
    # a place known only now may still jump: it counts from the third frame on
    known_late = dict(u=u, deg=3.6, tip_from_deg=-44.0)
    assert leaves_at(lock_radius_cm(u, p) + 1.5, p=once, **known_late) == leaves_at(lock_radius_cm(u, p) + 1.5, p=p, **known_late)
    # before the place is known the lane's word needs its frames as ever
    assert comes_out(lock_radius_cm(u, p), u, p=once, deg=1.8, seen_cm=1.0)[2] == comes_out(lock_radius_cm(u, p), u, p=p, deg=1.8, seen_cm=1.0)[2]
    assert not Params().uturn_fits_at_once


@pytest.mark.parametrize("u", [1, -1])
def test_that_wait_may_count_what_the_car_still_turns(u):
    # run 20261227_122811, 26.2 and 38.8 s: the lane allowed the end after 65 deg, the lock went on to 85, and at 90 deg/s the
    # car turned 25 to 30 more until its wheels answered: into the U-turn with its nose 10 to 20 deg too far out
    x = lock_radius_cm(u, ON_TO)
    p = dataclasses.replace(ON_TO, steer_ahead_s=0.25, corner_min_deg=45.0, uturn_wait_deg=85.0, uturn_wait_then_deg=95.0)
    for deg in (1.0, 2.0, 3.6):                                     # 25, 50 and 90 deg/s
        still = deg / 0.04 * (0.25 + 0.04 / 2)
        turned = comes_out(x, u, p=p, deg=deg, seen_cm=1.0)[2] + 80.0
        assert turned + still == pytest.approx(95.0, abs=2 * deg)
    assert Params().uturn_wait_then_deg == 0.0


def test_the_angle_of_the_last_lap_with_an_island_counts():
    laps = LapMemory()
    for left_deg, by_place in ((101.0, True), (90.0, False), (104.0, True), (88.0, False)):
        for side, cm, deg, place in ((1, 50.0, 85.0, False), (1, 28.0, 175.0, False), (-1, 8.0, 88.0, False), (-1, 5.0, left_deg, by_place), (1, 5.0, 180.0, False)):
            laps.begins(side, cm)
            laps.ends(deg, place)
    assert laps.last_time() == (0, None)                    # after a U-turn no other one follows
    laps.begins(1, 25.0), laps.ends(85.0), laps.begins(1, 50.0), laps.ends(85.0), laps.begins(1, 28.0), laps.ends(175.0)
    laps.begins(-1, 8.0)
    assert laps.last_time() == (0, None)                    # the first left turn: a corner followed
    laps.ends(88.0), laps.begins(-1, 5.0)
    assert laps.last_time() == (1, 104.0)                   # the second one: the last lap did not see the island, the one before did


def test_the_newest_lap_decides_what_follows():
    laps = LapMemory()
    for followed_deg in (180.0, 88.0):                      # once a U-turn, and in the lap after it a corner
        for side, cm, deg in ((1, 50.0, 85.0), (-1, 28.0, 88.0), (-1, 8.0, 88.0), (1, 5.0, followed_deg)):
            laps.begins(side, cm)
            laps.ends(deg)
    for side, cm in ((1, 50.0), (-1, 28.0)):
        laps.begins(side, cm)
        laps.ends(85.0)
    laps.begins(-1, 8.0)
    assert laps.last_time() == (0, None)


@pytest.mark.parametrize("u", [1, -1])
def test_the_memory_is_told_which_turns_the_island_s_place_ended(u):
    x = lock_radius_cm(u, ON_TO)
    assert [q[3] for q in comes_out(x, u)[0]._laps._turns] == [True]
    assert [q[3] for q in comes_out(x, u, seen_cm=1.0)[0]._laps._turns] == [False]     # its place was never known: by the lane


def test_a_corner_is_not_the_last_lap_s_u_turn():
    # the second white board: two right corners lie before its first U-turn, and two before its last corner. That corner is
    # followed by 67 cm of road, no U-turn
    laps = LapMemory()
    for _ in range(2):
        for side, cm, deg in ((1, 67.0, 89.0), (1, 39.0, 170.0), (-1, 11.0, 175.0), (1, 17.0, 67.0), (1, 9.0, 77.0), (1, 36.0, 80.0)):
            laps.begins(side, cm)
            assert deg > 135.0 or laps.last_time() == (0, None)
            laps.ends(deg)


def lap(c, turns, t, p):
    """Turns one after the other: (side, how many deg, cm of straight road after it); the time after them."""
    for side, deg, pause in turns:
        c.take_yaw(0.0)
        near = (p.corner_turn_cm if side > 0 else p.corner_turn_left_cm) - 1.0
        run(c, [lane(0.0, corner_cm=near, corner_side=side, p=p)] * p.corner_line_frames, t0=t)
        assert c.corner_side == side
        while c.in_corner:
            t += 0.04
            c.take_yaw(side * 2.0)
            c.step(ulane(0, p=p) if c.turned_deg >= deg - 10.0 else lane(None, conf=Confidence.LOST, p=p), t)
        for _ in range(max(1, round(pause / 0.8))):
            t += 0.04
            c.take_yaw(0.0)
            c.take_speed(20.0, 0.8, 20.0)
            c.step(ulane(0, p=p), t)
        t += 0.04
    return t


@pytest.mark.parametrize("u", [1, -1])
def test_a_turn_knows_from_the_last_lap_that_a_u_turn_follows_it(u):
    # run 20261227_122811, 53.1 and 65.8 s: no island in view in the left lock before the pink mat's second U-turn, in the two
    # laps before it was; the lock ended after 60 deg, as a plain corner's, 10 to 20 deg short of the way into the U-turn
    p = dataclasses.replace(ON_TO, steer_ahead_s=0.25, corner_min_deg=45.0, uturn_wait_deg=85.0, uturn_wait_then_deg=97.0,
                            corner_rest_s=0.0, memory_timeout_s=100.0, uturn_max_deg=195.0, corner_max_deg=195.0)
    known = dataclasses.replace(p, lap_memory=True)
    still, side = 2.0 / 0.04 * (0.25 + 0.04 / 2), -u
    a, b = (u, 90.0, 25.0), (side, 80.0, 6.0)

    def last_turn(q, before, c=None, t=0.0):
        """How far the second of two turns to side turns the car, after the turns before it."""
        c = c or Controller(q)
        t = lap(c, before + [a, b], t, q)
        near = (q.corner_turn_cm if side > 0 else q.corner_turn_left_cm) - 1.0
        run(c, [lane(0.0, corner_cm=near, corner_side=side, p=q)] * q.corner_line_frames, t0=t)
        assert c.corner_side == side
        while c.in_corner:
            t += 0.04
            turned = c.turned_deg
            c.take_yaw(side * 2.0)
            c.step(ulane(0, p=q), t)
        return turned + 2.0

    seen = [a, b, (side, 80.0, 1.0), (u, 175.0, 25.0)]                          # ...a U-turn the other way at once
    plain = last_turn(p, seen)
    assert plain < 70.0 and last_turn(known, []) == plain                       # the first lap knows nothing
    assert last_turn(known, seen) + still == pytest.approx(97.0, abs=4.0)
    assert last_turn(known, [a, b, (side, 80.0, 22.0), (u, 175.0, 25.0)]) == plain      # ...a road in between
    assert last_turn(known, [a, b, (side, 80.0, 1.0), (u, 90.0, 25.0)]) == plain        # ...a corner, no U-turn
    assert last_turn(known, [a, b, (side, 80.0, 1.0), (side, 175.0, 25.0)]) == plain    # ...to the same side
    c = Controller(known)                                                       # that lap the island's place ended it, after 108 deg
    ends = c._laps.ends
    c._laps.ends = lambda deg, by_place=False: ends(108.0, True) if len(c._laps._turns) == 3 else ends(deg, by_place)
    assert last_turn(known, seen, c) + still == pytest.approx(108.0, abs=4.0)
    moved = Controller(known)
    t = lap(moved, seen, 0.0, known)
    moved.forget_motion(Command.stop())                                         # put down somewhere else
    assert last_turn(known, [], moved, t) == plain
    back = Controller(known)
    back._start_ladder(lap(back, seen, 0.0, known))                             # it lost the road and backs up
    assert not back._laps._turns
    assert not Params().lap_memory


@pytest.mark.parametrize("u", [1, -1])
def test_that_u_turn_is_one_again_when_its_island_is_not_in_view(u):
    # run 20261227_122811, 53.5 s: driven as a plain corner, at 15.8 % from 45 deg on
    p = dataclasses.replace(ON_TO, corner_min_deg=45.0, corner_rest_s=0.0, memory_timeout_s=100.0, uturn_max_deg=195.0,
                            corner_max_deg=195.0, uturn_after_turn_speed=6.05, turn_fast_speed=7.06, turn_fast_to_deg=195.0,
                            uturn_fast_to_deg=195.0)
    known, side = dataclasses.replace(p, lap_memory=True), -u
    seen = [(u, 90.0, 25.0), (side, 80.0, 6.0), (side, 80.0, 1.0), (u, 175.0, 25.0)]

    def next_turn(q, after_cm=1.0, before=seen):
        """Whether the turn to u after these turns is a U-turn, and its speed; no island is in view in any of them."""
        c = Controller(q)
        t = lap(c, before + [(u, 90.0, 25.0), (side, 80.0, 6.0), (side, 80.0, after_cm)], 0.0, q)
        near = (q.corner_turn_cm if u > 0 else q.corner_turn_left_cm) - 1.0
        for k in range(q.corner_line_frames + 3):
            c.take_yaw(0.0)
            c.step(lane(0.0, corner_cm=near, corner_side=u, p=q), t + 0.04 * k)
        assert c.corner_side == u
        return c.in_uturn, c.last.speed

    assert next_turn(known) == (True, 6.05)
    assert next_turn(p) == next_turn(known, before=[]) == (False, 7.06)         # the first lap knows nothing
    assert next_turn(known, after_cm=22.0) == (False, 7.06)                     # this time a road lies between them
    assert next_turn(known, before=[(u, 175.0, 25.0)] + seen[1:]) == (False, 7.06)      # there a U-turn came before the two turns


@pytest.mark.parametrize("u", [1, -1])
def test_a_road_the_other_way_does_not_end_the_turn_before_a_u_turn_whose_place_is_known(u):
    # (corner_other_way_deg is for a bend without an island behind it, or whose island's place is not known)
    p, frames = dataclasses.replace(ON_TO, corner_other_way_deg=25.0), range(-20, -16)
    x = lock_radius_cm(u, p)
    assert leaves_at(x, u, p=p, other_way=frames) == leaves_at(x, u, other_way=frames)
    assert leaves_at(x, u, p=p, other_way=frames, seen_cm=1.0) == -18.0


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


def straight_in_a_left_lock(ends_cm, on=True):
    """How far (cm) a left lock's wheels are straight when the path says in its frames, from 5 deg on, that it ends
    there (the last one goes on)."""
    p = dataclasses.replace(ON, turn_by_angle=True, path_lock_left_cm=-2.5, path_open_cm=-3.0 if on else 0.0)
    c, t = Controller(p), 0.0
    while c.corner_since is None and t < 1.0:
        t += 0.04
        c.step(ahead(-2.0, p=p), t)
    assert c.corner_side == -1
    straight, turned, wheels, ends = 0.0, 0.0, [], list(ends_cm)
    while turned < 40.0:
        turned += 2.0
        c.take_yaw(-2.0)
        c.take_speed(20.0, 0.8, 20.0)                           # 20 cm/s: 0.8 cm a frame
        t += 0.04
        end = (ends.pop(0) if len(ends) > 1 else ends[0]) if turned >= 5.0 else None
        wheel = c.step(ahead(end, p=p), t).wheel
        wheels.append(wheel)
        straight += 0.8 * (wheel == 50.0)
    assert set(wheels) <= {0.0, 50.0} and wheels[0] == wheels[-1] == 0.0
    return straight


@pytest.mark.parametrize("on, end_cm, opened_cm", [(True, -8.0, 6.0), (True, -5.0, 2.3), (True, -4.0, 0.0), (True, 1.0, 0.0),
                                                   (False, -8.0, 0.0)])
def test_a_left_lock_that_would_end_too_far_in_goes_straight_on_for_a_moment(on, end_cm, opened_cm):
    # run 20261225_132323, 75.6 s: right after the first left corner the second one's circle was tight, and the path
    # said from the turn's first degrees on that the car would come out 6-8 cm too far in: it did, over the line
    assert straight_in_a_left_lock([end_cm], on) == pytest.approx(opened_cm, abs=0.9)


@pytest.mark.parametrize("ends_cm, opened_cm", [
    ((None, -5.9, -2.6, -5.3, -2.5, -2.9, -3.0), 0.0),                              # run 20261225_120503, 45.9 s
    ((None, None, -3.0, -6.0, -6.0, -6.5, -3.6, -3.6, -3.7), 0.0),                  # 012512, 120.2 s
    ((-6.4, -6.1, -2.9, -3.1, -3.2), 0.0),                                          # 012512, 141.1 s
    ((None, -4.9, -5.1, -5.2, -5.0, -5.0, -5.6), 2.4),                              # 121916, 61.6 s
    ((None, -10.7, -9.8, -5.8, -5.5, -5.7, -6.6), 3.2)])                            # 132323, 75.6 s
def test_a_few_wrong_readings_of_the_path_do_not_open_a_lock(ends_cm, opened_cm):
    assert straight_in_a_left_lock(ends_cm) == pytest.approx(opened_cm, abs=0.9)


@pytest.mark.parametrize("turned_deg", [0.0, 15.0, 30.0])
def test_the_end_of_a_lock_is_the_same_all_along_its_circle(turned_deg):
    # what the path says in the turn can be compared with what it said before: on its circle the car changes nothing
    r, a = lock_radius_cm(-1, ON), math.radians(turned_deg)
    path = corner(-1, 14.0)
    axle = np.array([-r * (1 - math.cos(a)), -ON.camera_to_rear_axle_cm + r * math.sin(a)])
    back = path.xy - axle
    turn = np.array([[math.cos(a), math.sin(a)], [-math.sin(a), math.cos(a)]])      # the car's axes after the turn
    seen = Path.from_points(back @ turn.T + [0.0, -ON.camera_to_rear_axle_cm], path.seen)
    assert turn_end(seen, -1, turned_deg, ON) == pytest.approx(lock_end(path, -1, 0.0, ON), abs=0.4)


# side, cm of road before it, deg: the second pink mat (all to the right), and the first one
EASY = ((1, 48.0, 81.0), (1, 26.0, 100.0), (1, 52.0, 99.0), (1, 25.0, 84.0))
FIRST = ((1, 52.0, 75.0), (1, 27.0, 180.0), (-1, 6.0, 85.0), (-1, 4.0, 100.0), (1, 2.0, 180.0), (1, 27.0, 90.0))


def told(turns, heading=0.0):
    """What the memory says after each of these turns of the road to the next one."""
    laps, out = LapMemory(), []
    for side, cm, deg in turns:
        laps.begins(side, cm, heading)
        laps.ends(deg)
        heading += side * deg
        out.append(laps.road_cm())
    return out


@pytest.mark.parametrize("mat", (EASY, FIRST))
def test_the_last_lap_tells_how_long_the_road_to_the_next_turn_is(mat):
    n, start = len(mat), ((mat[0][0], math.inf, mat[0][2]),)        # the drive begins somewhere before the first turn
    roads = told(start + mat[1:] + mat + mat)
    assert roads[:n + 1] == [None] * (n + 1)                # (the turn before the first one is not known)
    assert roads[n + 1:] == [mat[(k + 1) % n][1] for k in range(n + 1, 3 * n)]
    # measured in seven laps of step 14 (run 20261227_151257) and in five drives on the first mat: the same to within 4 cm, 11 at most
    off = [(side, cm + 3.0 * (-1) ** k, deg - 5.0) for k, (side, cm, deg) in enumerate(mat)]
    assert told(start + mat[1:] + tuple(off))[n + 1:] == [mat[(k + 1) % n][1] for k in range(n + 1, 2 * n - 1)] + [off[0][1]]


def test_of_the_last_laps_the_shortest_road_counts():
    # run 20261227_151257: the long straight measured 59, 48, 56, 46 cm in four laps; the car has to slow down in time in all
    laps = [EASY[:1] + ((1, 26.0, 100.0), (1, cm, 99.0), (1, 25.0, 84.0)) for cm in (59.0, 48.0, 56.0, 57.0, 58.0)]
    roads = told(((1, math.inf, 81.0),) + sum(laps, ())[1:])
    assert roads[5::4] == [59.0, 48.0, 48.0, 48.0]
    assert told(((1, math.inf, 81.0),) + sum(laps + [laps[-1]], ())[1:])[-3] == 56.0      # ...of the last three


def test_a_turn_that_only_looks_like_it_tells_nothing():
    start = ((1, math.inf, 81.0),)
    assert told(start + EASY[1:] + EASY[:1] + ((1, 40.0, 100.0),))[-1] is None      # the road before it was 14 cm shorter
    assert told(start + EASY[1:] + EASY[:1] + ((-1, 26.0, 100.0),))[-1] is None     # it goes the other way
    assert told(((1, 30.0, 60.0),) * 5)[-1] is None         # a road that bends like this one every time: no whole circle yet
    assert told(((1, 30.0, 60.0),) * 8)[-1] == 30.0


def test_the_controller_learns_the_roads_of_its_lap():
    p = dataclasses.replace(ON_TO, lap_road=True, corner_min_deg=45.0, corner_rest_s=0.0, memory_timeout_s=100.0, corner_max_deg=195.0)
    c, t = Controller(p), 0.0
    turns = [(1, 80, 26.0), (1, 100, 52.0), (1, 100, 25.0), (1, 80, 48.0)]          # (the road after each)
    said = []
    for turn in turns * 2:
        t = lap(c, [turn], t, p)
        said.append(c._road_cm)
    assert said[:5] == [None] * 5
    assert said[5:] == pytest.approx([52.0, 25.0, 48.0], abs=2.0)
