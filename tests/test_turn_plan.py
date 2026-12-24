"""When a left corner's full lock begins by the path along the road (driver/turn_plan.py, path_lock)."""
import dataclasses
import math

import numpy as np
import pytest

from core.controls import Command
from driver.controller import Controller, travel_cm_s
from driver.driver import Driver
from driver.params import Params
from driver.simple.memory import move_points
from driver.simple.path import Path
from driver.turn_plan import STEER_LAG_S, LockPlan, lock_end, lock_radius_cm
from tests.synth import corner_chain
from tests.test_far_point import lane, run
from tests.test_uturn import frame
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


@pytest.mark.parametrize("right", [dict(uturn_side=1, uturn_cm=20.0, uturn_seen=5), dict(far_side_cm=12.0),
                                   dict(corner_cm=25.0, corner_side=1)])
def test_a_road_that_goes_right_starts_no_left_lock(right):
    # the simulated and the real mat's second right U-turn: for a few frames the path bent left
    assert approach(Controller(ON), **right) is None


def test_no_second_left_lock_right_after_a_left_corner():
    c = Controller(ON)
    c._corner_end_t, c._corner_end_side = 0.0, -1
    t = 0.0
    while c.corner_since is None and t < 3.0:
        t += 0.04
        c.step(ahead(-0.8), t)                                  # it stands: the end stays
        c.last = Command.stop()
    assert t == pytest.approx(ON.corner_rest_s, abs=0.1)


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
