"""Ending a corner turn by the angle the car turned (turn_by_angle): the camera's own yaw
(driver/yaw.py), counted from the turn's start, in place of the seconds the gates counted."""
import dataclasses
import math

import pytest

from core import car_specs
from driver.controller import Controller, travel_cm_s
from driver.lane import Confidence
from tests.test_far_point import lane
from tests.test_uturn import LONG, ulane

# LONG: a turn ends on the dashes or both edges; on one edge only after 5 s (a U-turn: 10 s)
ANGLE = dataclasses.replace(LONG, turn_by_angle=True, corner_max_s=100.0, corner_done_one_edge_deg=60.0,
                            uturn_done_one_edge_deg=135.0, corner_done_out_deg=65.0,
                            corner_max_deg=150.0, uturn_max_deg=195.0)
DT = 0.04
ONE_EDGE = ulane(0, conf=Confidence.ONE_EDGE, p=ANGLE)      # the road straight ahead, one edge seen
LOST = lane(conf=Confidence.LOST, p=ANGLE)


def turn(p=ANGLE, side=1, tip=True, yaw=None):
    """A controller that has just begun a corner turn to side, an island's tip of its side ahead
    (a U-turn) or none; yaw: the camera's yaw handed in before that frame."""
    c = Controller(p)
    turn_cm = p.corner_turn_left_cm if side < 0 and p.corner_turn_left_cm > 0 else p.corner_turn_cm
    c.take_yaw(yaw)
    c.step(ulane(side if tip else 0, corner_cm=turn_cm - 1.0, corner_side=side, p=p), 0.0)
    assert c.corner_since is not None and c.corner_side == side
    return c


def feed(c, the_lane, yaw, n, t0=DT):
    """n frames DT apart of the_lane, each with the camera's yaw (deg, + right; None = none);
    the next frame's time."""
    for i in range(n):
        c.take_yaw(yaw)
        c.step(the_lane, t0 + i * DT)
    return t0 + n * DT


def test_a_u_turn_ends_on_one_edge_only_past_its_angle_whatever_the_time():
    # 232852's second U-turn: 162 deg by 12 s; 162323 and 165146 took 7.0-7.4 s for the same turn
    c = turn()
    t = feed(c, ONE_EDGE, 0.4, 325)              # 13 s, 130 deg: past uturn_done_one_edge_s (10 s)
    assert c.corner_since is not None
    feed(c, ONE_EDGE, 0.4, 20, t0=t)             # past 135 deg
    assert c.corner_since is None


def test_a_fast_u_turn_ends_on_one_edge_at_its_angle():
    c = turn()
    feed(c, ONE_EDGE, 4.0, 40)                   # 160 deg in 1.6 s
    assert c.corner_since is None


def test_a_corner_ends_on_one_edge_past_corner_done_one_edge_deg():
    c = turn(tip=False)
    t = feed(c, ONE_EDGE, 0.5, 110)              # 55 deg in 4.4 s
    assert c.corner_since is not None
    feed(c, ONE_EDGE, 0.5, 20, t0=t)
    assert c.corner_since is None


def test_the_road_to_the_outer_side_ends_a_turn_only_past_corner_done_out_deg():
    p = dataclasses.replace(ANGLE, corner_done_cm=4.0, corner_done_out_cm=6.0)
    c = turn(p, tip=False)
    out = lane(x_cm=-5.0, p=p)                   # both edges, 5 cm to the right turn's outer side
    t = feed(c, out, 0.5, 120)                   # 60 deg
    assert c.corner_since is not None
    feed(c, out, 0.5, 20, t0=t)
    assert c.corner_since is None


@pytest.mark.parametrize("tip, cap", [(False, 150.0), (True, 195.0)])
def test_a_turn_ends_past_its_angle_cap_whatever_the_lane(tip, cap):
    c = turn(tip=tip)
    t = feed(c, LOST, 2.0, int(cap / 2.0) - 1)   # 2 deg short of the cap
    assert c.corner_since is not None
    feed(c, LOST, 2.0, 2, t0=t)
    assert c.corner_since is None


def test_a_car_that_does_not_turn_still_stops_at_corner_max_s():
    # the end of 232852: stuck at full lock, the camera's yaw near 0
    c = turn(dataclasses.replace(ANGLE, corner_max_s=15.0))
    t = feed(c, LOST, 0.0, int(14.9 / DT))
    assert c.corner_since is not None
    feed(c, LOST, 0.0, 5, t0=t)
    assert c.corner_since is None


def test_a_frame_without_a_camera_yaw_adds_the_commands_yaw():
    c = turn()
    t = feed(c, LOST, 1.0, 10)
    assert c.turned_deg == pytest.approx(10.0)
    lock = c.last
    feed(c, LOST, None, 1, t0=t)
    steer = math.radians(car_specs.steer_deg(lock.wheel, ANGLE.max_steer_deg, ANGLE.max_steer_left_deg))
    model = math.degrees(travel_cm_s(lock, ANGLE) / ANGLE.wheelbase_cm * math.tan(steer) * DT)
    assert model > 0.5
    assert c.turned_deg == pytest.approx(10.0 + model)


def test_a_left_turn_counts_its_own_way():
    c = turn(side=-1, tip=False)
    feed(c, LOST, -1.5, 10)
    assert c.turned_deg == pytest.approx(15.0)


def test_the_angle_counts_from_the_frame_after_the_turns_start():
    c = Controller(ANGLE)
    assert c.turned_deg is None                  # no turn
    c = turn(yaw=30.0)                           # that yaw came before the turn
    assert c.turned_deg == 0.0
    feed(c, LOST, 1.0, 3)
    assert c.turned_deg == pytest.approx(3.0)


def test_a_new_turn_starts_from_zero():
    c = turn(tip=False)
    t = feed(c, LOST, 2.0, 80)                   # past corner_max_deg: the turn ends
    assert c.corner_since is None
    c.take_yaw(0.0)
    c.step(ulane(1, corner_cm=ANGLE.corner_turn_cm - 1.0, corner_side=1), t + 10.0)
    assert c.corner_since is not None and c.turned_deg == 0.0


def test_without_the_switch_the_timers_rule():
    p = dataclasses.replace(ANGLE, turn_by_angle=False)
    c = turn(p)
    feed(c, ONE_EDGE, 5.0, int(6.0 / DT))        # "720 deg" in 6 s: a U-turn waits 10 s for one edge
    assert c.corner_since is not None and c.turned_deg is None


# --- the driver hands the camera's yaw on -----------------------------------------------------

def test_the_driver_hands_the_cameras_yaw_to_the_controller():
    from driver.camera import Mount, car_calibration
    from driver.driver import Driver
    from driver.params import Params
    from tests.synth import room_frame, room_panorama, room_rays
    d = Driver(dataclasses.replace(Params(), turn_by_angle=True))
    d.set_calibration(car_calibration(Mount(horizon_row=193.0)))
    seen = []
    take = d.controller.take_yaw
    d.controller.take_yaw = lambda yaw: (seen.append(yaw), take(yaw))
    rays, room = room_rays(None, 193.0), room_panorama(seed=4)
    for i in range(4):
        d.step(room_frame(room, 1.5 * i, rays, noise=2.0, seed=i), 0.07 * i)
    assert seen[0] is None
    assert seen[1:] == pytest.approx([1.5] * 3, abs=0.2)


def test_without_the_switch_the_driver_measures_no_yaw():
    from driver.driver import Driver
    from driver.params import Params
    assert Driver(Params()).yaw is None
