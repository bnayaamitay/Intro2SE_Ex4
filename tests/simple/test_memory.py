"""Stage 3: the path is carried between frames, moved by the car's own commands."""

import dataclasses
import math

import numpy as np
import pytest

from core import car_specs
from core.controls import Command
from driver.controller import travel_cm_s
from driver.params import Params
from driver.simple.memory import PathMemory, driven_cm, move_points
from driver.simple.params import SimpleParams
from driver.simple.path import Path
from driver.turn_plan import lock_radius_cm

P = Params()
SP = SimpleParams()
BACK = P.camera_to_rear_axle_cm


def test_straight_moves_points_back():
    assert move_points(np.array([[1.0, 20.0]]), 50, 5.0, P)[0] == pytest.approx([1.0, 15.0])


def test_reverse_moves_points_forward():
    assert move_points(np.array([[1.0, 20.0]]), 50, -5.0, P)[0] == pytest.approx([1.0, 25.0])


def test_turn_center_stays_put():
    r = P.wheelbase_cm / math.tan(math.radians(P.max_steer_deg))
    moved = move_points(np.array([[r, -BACK], [0.0, 100.0]]), 100, math.pi / 2 * r, P)
    assert moved[0] == pytest.approx([r, -BACK], abs=1e-6)
    assert moved[1, 0] < -80


def test_left_radius_is_wider():
    r = P.wheelbase_cm / math.tan(math.radians(P.max_steer_left_deg))
    assert r == pytest.approx(15.4, abs=0.2)
    moved = move_points(np.array([[-r, -BACK], [0.0, 100.0]]), 0, math.pi / 2 * r, P)
    assert moved[0] == pytest.approx([-r, -BACK], abs=1e-6)
    assert moved[1, 0] > 70


@pytest.mark.parametrize("wheel", [0.0, 30.0, 100.0])
def test_a_measured_yaw_turns_the_points_as_the_same_turn_by_command(wheel):
    xy = np.array([[0.0, 20.0], [-5.0, 12.0], [6.0, -2.0]])
    steer = math.radians(car_specs.steer_deg(wheel, P.max_steer_deg, P.max_steer_left_deg))
    yaw = math.degrees(3.0 / P.wheelbase_cm * math.tan(steer))
    # the wheel is not read: the car turned as the camera saw (here as the command says)
    assert move_points(xy, 50.0, 3.0, P, yaw_deg=yaw) == pytest.approx(move_points(xy, wheel, 3.0, P))


def test_a_car_that_did_not_turn_yet_moves_its_points_straight_back():
    # the wheels answer a command 0.25 s late: at full lock the camera still sees no turn
    out = move_points(np.array([[2.0, 20.0]]), 100.0, 1.5, P, yaw_deg=0.0)
    assert out == pytest.approx(np.array([[2.0, 18.5]]))


def test_on_the_mat_the_memory_moves_by_the_mats_speeds():
    p = dataclasses.replace(P, on_mat=True)
    for wheel in (50.0, 100.0, 0.0):
        cmd = Command(wheel, 6.0)
        steer = car_specs.steer_deg(wheel, p.max_steer_deg, p.max_steer_left_deg)
        assert travel_cm_s(cmd, p) == pytest.approx(car_specs.turn_speed_cm_s(6.0, steer, surface="mat"))
    assert travel_cm_s(Command(50.0, 6.0), p) < 0.9 * travel_cm_s(Command(50.0, 6.0), P)


MAT = dataclasses.replace(P, on_mat=True)


@pytest.mark.parametrize("wheel, side", [(100.0, 1), (0.0, -1)])
@pytest.mark.parametrize("share", [0.45, 1.0, 1.7])
def test_at_full_lock_the_measured_turn_says_how_far_the_car_drove(wheel, side, share):
    # the same throttle turned the car at 14-24 deg/s from run to run; the circle stayed the same
    cmd = Command(wheel, 6.05)
    by_table = travel_cm_s(cmd, MAT) * 0.1
    yaw = side * math.degrees(share * by_table / lock_radius_cm(side, MAT))
    assert driven_cm(cmd, 0.1, MAT, yaw) == pytest.approx(share * by_table)
    back = Command(wheel, -6.05)
    assert driven_cm(back, 0.1, MAT, -yaw) == pytest.approx(-share * by_table)


@pytest.mark.parametrize("wheel, yaw", [(100.0, 0.2),      # the wheels still turn: the car drives on straight
                                        (100.0, -1.4),     # pushed the other way
                                        (100.0, 9.0),      # turned by hand
                                        (100.0, None),     # not measured
                                        (80.0, 1.4)])      # not the full-lock circle
def test_elsewhere_the_command_says_how_far_the_car_drove(wheel, yaw):
    cmd = Command(wheel, 6.05)
    assert driven_cm(cmd, 0.1, MAT, yaw) == pytest.approx(travel_cm_s(cmd, MAT) * 0.1)


def test_a_measured_way_counts_and_not_the_command():
    memory = PathMemory(SP, P)
    memory.store(_straight())
    before = memory.xy.copy()
    memory.advance(Command(50.0, 6.05), 0.1, 0.0, 0.25)
    assert memory.xy == pytest.approx(before - (0.0, 0.25))


def test_the_memory_moves_along_the_circle_the_camera_measured():
    m = PathMemory(SP, MAT)
    m.store(_straight())
    twice = 2.0 * 0.95 * math.degrees(travel_cm_s(Command(100.0, 6.05), MAT) * 0.1 / lock_radius_cm(1, MAT))
    m.advance(Command(100.0, 6.05), 0.1, twice)
    arc = math.radians(twice) * lock_radius_cm(1, MAT)
    assert m.age_cm.max() == pytest.approx(arc)
    assert m.xy == pytest.approx(move_points(_straight().xy, 100.0, arc, MAT, twice))


def _straight(lateral=0.0, y0=8.0, y1=30.0, seen=(8.0, 30.0)):
    ys = np.arange(y0, y1 + 1e-9, 0.5)
    mask = np.zeros(len(ys), bool) if seen[0] is None else (ys >= seen[0] - 1e-9) & (ys <= seen[1] + 1e-9)
    return Path(np.stack([np.full(len(ys), lateral), ys], axis=1), mask)


def _drive(memory, cm):
    cmd = Command(50, 60)
    memory.advance(cmd, cm / travel_cm_s(cmd, P))


def test_memory_ages_and_forgets():
    m = PathMemory(SP, P)
    assert m.lost and m.guide() is None
    m.store(_straight())
    xy, weight, seen = m.carried()
    assert len(xy) > 10 and not seen.any()
    assert xy[:, 1].min() == pytest.approx(8.0) and np.allclose(weight, SP.memory_weight)
    _drive(m, 10.0)
    xy, weight, _ = m.carried()
    assert xy[:, 1].min() == pytest.approx(-2.0)
    assert np.allclose(weight, SP.memory_weight * (1 - 10.0 / SP.memory_cm))
    assert m.guide().offset(np.array([[0.0, 10.0]]))[0] == pytest.approx(0.0, abs=1e-6)
    _drive(m, SP.memory_cm)
    assert m.lost


def test_points_behind_the_rear_axle_are_dropped():
    m = PathMemory(SP, P)
    m.store(_straight())
    _drive(m, 12.0)
    xy, _, _ = m.carried()
    assert xy[:, 1].min() >= -BACK - 1e-9


def test_store_keeps_old_samples_outside_the_seen_range():
    m = PathMemory(SP, P)
    m.store(_straight())
    _drive(m, 1.0)                                 # the old samples are now 1 cm old
    m.store(_straight(lateral=0.5, y0=6.0, y1=30.0, seen=(8.0, 15.0)))
    xy, weight, _ = m.carried()
    new = (xy[:, 1] >= 8.0) & (xy[:, 1] <= 15.0)
    assert np.allclose(xy[new, 0], 0.5) and np.allclose(weight[new], SP.memory_weight)
    old = xy[:, 1] > 15.0
    assert old.any() and np.allclose(xy[old, 0], 0.0)
    assert np.allclose(weight[old], SP.memory_weight * (1 - 1.0 / SP.memory_cm))


def test_unseen_path_stores_nothing_new():
    m = PathMemory(SP, P)
    m.store(_straight(seen=(None, None)))
    assert m.lost


def test_clear():
    m = PathMemory(SP, P)
    m.store(_straight())
    m.clear()
    assert m.lost
