"""Ending a corner turn by the angle the car turned (turn_by_angle): the camera's own yaw
(driver/yaw.py), counted from the turn's start, in place of the seconds the gates counted."""
import dataclasses
import math

import pytest

from core import car_specs
from driver.controller import Controller, travel_cm_s
from driver.lane import Confidence
from driver.params import CAR_PARAMS, Params, load_params
from tests.test_far_point import lane
from tests.test_uturn import LONG, ulane

# LONG: a turn ends on the dashes or both edges; on one edge only after 5 s (a U-turn: 10 s)
ANGLE = dataclasses.replace(LONG, turn_by_angle=True, corner_max_s=100.0, corner_done_one_edge_deg=60.0,
                            uturn_done_one_edge_deg=150.0, corner_done_out_deg=65.0,
                            corner_max_deg=150.0, uturn_max_deg=195.0)
DT = 0.04
ONE_EDGE = ulane(0, conf=Confidence.ONE_EDGE, p=ANGLE)      # the road straight ahead, one edge seen
LOST = lane(conf=Confidence.LOST, p=ANGLE)


def turn(p=ANGLE, side=1, tip=True, yaw=None, c=None):
    """A controller that has just begun a corner turn to side, an island's tip of its side ahead
    (a U-turn) or none; yaw: the camera's yaw handed in before that frame; c: a controller that drove before."""
    c = c or Controller(p)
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
    t = feed(c, ONE_EDGE, 0.4, 360)              # 14.4 s, 144 deg: past uturn_done_one_edge_s (10 s)
    assert c.corner_since is not None
    feed(c, ONE_EDGE, 0.4, 30, t0=t)             # past 150 deg
    assert c.corner_since is None


def test_a_fast_u_turn_ends_on_one_edge_at_its_angle():
    c = turn()
    feed(c, ONE_EDGE, 4.0, 45)                   # 180 deg in 1.8 s
    assert c.corner_since is None


def test_a_right_corner_ends_on_one_edge_past_its_own_angle():
    # a right U-turn whose island tip was missed is a plain right turn: its false one-edge views
    # (62-90 deg) must not end it; on the mat the right corners end on both edges
    p = dataclasses.replace(ANGLE, corner_done_one_edge_right_deg=115.0)
    c = turn(p, tip=False)
    t = feed(c, ONE_EDGE, 0.5, 220)              # 110 deg
    assert c.corner_since is not None
    feed(c, ONE_EDGE, 0.5, 20, t0=t)             # past 115 deg
    assert c.corner_since is None
    left = turn(p, side=-1, tip=False)
    feed(left, ONE_EDGE, -0.5, 130)              # 65 deg: a left corner keeps corner_done_one_edge_deg
    assert left.corner_since is None


def test_a_right_corner_with_nothing_across_the_road_ends_on_one_edge_as_a_left_one():
    # a wide right bend on a white board (run 20261224_122836, and simulated: 154 deg instead of 88): one edge
    # in view all along, the road straight ahead, and the lock went on over the inner line. In a U-turn whose
    # tip was missed the outer line lies across the road; here nothing does
    p = dataclasses.replace(ANGLE, corner_done_one_edge_right_deg=115.0, corner_done_clear_s=0.5)
    c = turn(p, tip=False)
    t = feed(c, ONE_EDGE, 0.5, 110)              # 55 deg, no line across for 4.4 s
    assert c.corner_since is not None
    feed(c, ONE_EDGE, 0.5, 16, t0=t)             # past 60 deg
    assert c.corner_since is None


def test_a_line_across_lately_keeps_a_right_corner_from_ending_on_one_edge():
    p = dataclasses.replace(ANGLE, corner_done_one_edge_right_deg=115.0, corner_done_clear_s=0.5, corner_done_line_cm=14.0)
    across = ulane(0, corner_cm=20.0, conf=Confidence.ONE_EDGE, p=p)     # too far ahead to hold the turn by itself
    c = turn(p, tip=False)
    t = feed(c, across, 0.5, 160)                # 80 deg, the line in view all along
    t = feed(c, ONE_EDGE, 0.5, 11, t0=t)         # out of view for 0.44 s
    assert c.corner_since is not None
    t = feed(c, across, 0.5, 1, t0=t)            # and again
    t = feed(c, ONE_EDGE, 0.5, 11, t0=t)
    assert c.corner_since is not None
    feed(c, ONE_EDGE, 0.5, 6, t0=t)              # gone for 0.5 s and more
    assert c.corner_since is None


def test_a_view_that_shows_nothing_does_not_say_that_nothing_lies_across():
    # past the mat's corner only the floor is in view, and no line on it counts (mat_color). In a U-turn whose tip
    # was missed the outer line may lie across the road all the same
    p = dataclasses.replace(ANGLE, corner_done_one_edge_right_deg=115.0, corner_done_clear_s=0.5, corner_done_line_cm=14.0)
    c = turn(p, tip=False)
    t = feed(c, ulane(0, corner_cm=20.0, conf=Confidence.ONE_EDGE, p=p), 0.5, 130)     # 65 deg
    t = feed(c, LOST, 0.5, 20, t0=t)             # nothing in view for 0.8 s
    t = feed(c, ONE_EDGE, 0.5, 11, t0=t)
    assert c.corner_since is not None
    feed(c, ONE_EDGE, 0.5, 6, t0=t)              # a clear road for 0.5 s and more
    assert c.corner_since is None


def test_a_line_far_across_the_road_does_not_hold_a_right_corner():
    # simulated on real_board, the camera taken to look 1.2 deg farther to the right than it does: one edge in view all
    # along, the road straight ahead at 80 deg, and the next bend's line across it 30-38 cm ahead. The lock went on to
    # 150 deg, off the road
    p = dataclasses.replace(ANGLE, corner_done_one_edge_right_deg=115.0, corner_done_clear_s=0.5, corner_done_line_cm=14.0)
    far, near = (ulane(0, corner_cm=cm, conf=Confidence.ONE_EDGE, p=p) for cm in (32.0, 20.0))
    held = turn(p, tip=False)
    feed(held, far, 0.5, 150)                    # 75 deg
    assert held.corner_since is not None         # without corner_done_clear_cm any line holds it
    p = dataclasses.replace(p, corner_done_clear_cm=25.0)
    c = turn(p, tip=False)
    feed(c, far, 0.5, 150)
    assert c.corner_since is None
    c = turn(p, tip=False)
    feed(c, near, 0.5, 150)                      # a U-turn's outer line does
    assert c.corner_since is not None


def test_the_cars_files_end_a_clear_right_corner_so():
    for name in ("classic_circle", "classic_circle_step1", "classic_circle_step2"):
        p = load_params(CAR_PARAMS.with_name(name + ".json"))
        assert (p.corner_done_clear_s, p.corner_done_one_edge_deg, p.corner_done_one_edge_right_deg) == (0.5, 60.0, 115.0)
    # a line far across: only in the files of steps 11 on (the ones before stay as they were driven)
    far = [load_params(CAR_PARAMS.with_name(f"classic_circle_step{s}.json")).corner_done_clear_cm for s in range(1, 15)]
    assert far == [0.0] * 10 + [25.0] * 4 and Params().corner_done_clear_cm == 0.0


def test_a_u_turn_ends_on_one_edge_at_its_own_angle_with_nothing_across_too():
    p = dataclasses.replace(ANGLE, corner_done_one_edge_right_deg=115.0, corner_done_clear_s=0.5)
    c = turn(p)
    feed(c, ONE_EDGE, 0.5, 280)                  # 140 deg
    assert c.corner_since is not None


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


def test_in_a_u_turn_the_outer_side_counts_only_past_its_one_edge_angle():
    p = dataclasses.replace(ANGLE, corner_done_cm=4.0, corner_done_out_cm=6.0)
    c = turn(p)
    out = lane(x_cm=-5.0, p=p)                   # both edges, 5 cm to the U-turn's outer side
    t = feed(c, out, 1.0, 140)                   # 140 deg: past corner_done_out_deg
    assert c.corner_since is not None
    feed(c, out, 1.0, 15, t0=t)                  # past uturn_done_one_edge_deg
    assert c.corner_since is None


def test_a_u_turns_one_edge_end_needs_the_road_on_its_inner_side():
    # run 161323, 23.4 s: at 155 deg one edge read on the wrong side put the road 3.1 cm to the
    # U-turn's outer side; held, the turn went on to 187 deg and ended on both edges, as the real
    # run did. Good one-edge ends of U-turns had the steering point 0.6-3.5 cm to the inner side.
    p = dataclasses.replace(ANGLE, uturn_done_inner=True)
    outer = ulane(0, x_cm=-3.1, conf=Confidence.ONE_EDGE, p=p)
    c = turn(p)
    t = feed(c, outer, 1.0, 170)                 # 170 deg, the road to the outer side
    assert c.corner_since is not None
    feed(c, ulane(0, x_cm=1.0, conf=Confidence.ONE_EDGE, p=p), 1.0, 5, t0=t)
    assert c.corner_since is None
    off = turn(ANGLE)                            # without it, as before
    feed(off, outer, 1.0, 160)
    assert off.corner_since is None
    plain = turn(p, tip=False)                   # not a U-turn: as before
    feed(plain, outer, 1.0, 70)
    assert plain.corner_since is None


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


def test_a_frame_without_a_camera_yaw_adds_the_turns_own_rate():
    # the commands' yaw read the right lock 0.42-0.85x the camera's at 6.05 %, the left 1.09-1.30x
    # at 7.06 % (2026-12-22/23 runs): the camera's own rate in this turn fills a frame it missed
    c = turn()
    t = feed(c, LOST, 1.0, 20)                   # 25 deg/s by the camera over 0.8 s
    feed(c, LOST, None, 1, t0=t)
    assert c.turned_deg == pytest.approx(21.0)


def test_a_frame_after_a_video_gap_adds_at_most_the_time_the_car_turned():
    # the car session stops the car once its newest frame is 0.5 s old (sim/car_session.py), so
    # across a longer gap the car turned about 0.6 s; the gap's whole time over-counted 32 deg
    # (161323's first U-turn, a 1.5 s outage injected by the review)
    c = turn()
    t = feed(c, LOST, 1.0, 20)                   # 25 deg/s by the camera
    feed(c, LOST, None, 1, t0=t + 1.5)           # no yaw across a 1.54 s step
    assert c.turned_deg == pytest.approx(20.0 + 25.0 * 0.6)


def test_a_camera_outage_filled_by_the_turns_own_rate_keeps_the_angle():
    # a U-turn at 10 deg/s, the camera gone from 3 s (a person in the view): its own rate fills the
    # frames, so one edge does not end it at 10 s, short of its 150 deg
    c = turn()
    t = feed(c, ONE_EDGE, 0.4, int(3.0 / DT))
    feed(c, ONE_EDGE, None, int(8.0 / DT), t0=t)
    assert c.corner_since is not None
    assert c.turned_deg == pytest.approx(110.0)


def test_a_turn_judged_by_the_seconds_stays_so():
    # the commands' guess filled its first second; frames with a camera yaw later do not hand the
    # gates back and forth (the review: 117 changes in 300 frames, missing 3 of 10)
    c = turn()
    t = feed(c, LOST, None, int(1.0 / DT))
    feed(c, ONE_EDGE, 0.1, int(9.6 / DT), t0=t)  # 10.6 s held, 12 deg by the camera
    assert c.corner_since is None                # one edge after uturn_done_one_edge_s (10 s)


def test_a_stuck_lock_leaves_no_rate_for_its_side():
    # stuck at full lock until corner_max_s, its rate near 0 (221846, 221944): the next turn to
    # that side fills its first frames from the commands, not from 0 deg/s
    p = dataclasses.replace(ANGLE, corner_max_s=15.0)
    c = turn(p, tip=False)
    t = feed(c, LOST, 0.0, int(15.2 / DT))
    assert c.corner_since is None
    lock = c.last
    c.take_yaw(0.0)
    c.step(ulane(1, corner_cm=p.corner_turn_cm - 1.0, corner_side=1, p=p), t + 10.0)
    assert c.corner_since is not None
    feed(c, LOST, None, 1, t0=t + 10.0 + DT)
    assert c.turned_deg > 0.5


def test_a_turn_starts_from_the_last_turns_rate_to_its_side():
    c = turn(tip=False)
    t = feed(c, ONE_EDGE, 1.0, 70)               # ends on one edge past 60 deg, at 25 deg/s
    assert c.corner_since is None
    c.take_yaw(0.0)
    c.step(ulane(1, corner_cm=ANGLE.corner_turn_cm - 1.0, corner_side=1, p=ANGLE), t + 10.0)
    assert c.corner_since is not None
    feed(c, LOST, None, 1, t0=t + 10.0 + DT)
    assert c.turned_deg == pytest.approx(1.0)


def test_without_any_camera_yaw_the_commands_yaw_counts():
    c = turn()
    lock = c.last
    feed(c, LOST, None, 1)
    steer = math.radians(car_specs.steer_deg(lock.wheel, ANGLE.max_steer_deg, ANGLE.max_steer_left_deg))
    model = math.degrees(travel_cm_s(lock, ANGLE) / ANGLE.wheelbase_cm * math.tan(steer) * DT)
    assert model > 0.5
    assert c.turned_deg == pytest.approx(model)


def test_a_turn_the_camera_mostly_missed_is_judged_by_the_seconds():
    c = turn()                                   # a U-turn: one edge after uturn_done_one_edge_s (10 s)
    t = feed(c, ONE_EDGE, None, int(6.0 / DT))   # the commands' yaw alone counts far past 150 deg
    assert c.corner_since is not None
    feed(c, ONE_EDGE, None, int(4.5 / DT), t0=t)
    assert c.corner_since is None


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


@pytest.mark.parametrize("on", [True, False])
def test_the_driver_hands_the_cameras_yaw_to_the_paths_memory(on):
    from driver.camera import Mount, car_calibration
    from driver.driver import Driver
    from tests.synth import room_frame, room_panorama, room_rays

    p = dataclasses.replace(Params(), along_path=True, uturn_cue=True, turn_by_angle=True, memory_camera_yaw=on)
    d = Driver(p, "car")
    d.set_calibration(car_calibration(Mount(horizon_row=193.0)))
    got = []
    find = d.path_finder.find
    d.path_finder.find = lambda *a: got.append(a[6]) or find(*a)
    rays, room = room_rays(None, 193.0), room_panorama(seed=4)
    for i in range(4):
        d.step(room_frame(room, 1.5 * i, rays, noise=2.0, seed=i), 0.07 * i)
    if on:
        assert got[0] is None and got[1:] == pytest.approx([1.5] * 3, abs=0.2)
    else:
        assert got == [None] * 4


def test_without_the_switch_the_driver_measures_no_yaw():
    from driver.driver import Driver
    assert Driver(Params()).yaw is None


# --- the road already bends the other way (corner_done_past_deg) ----------------------------

PAST = dataclasses.replace(ANGLE, corner_done_past_deg=60.0, corner_done_out_cm=10.0)


def bent(deg, x_cm=0.0, conf=Confidence.BOTH_EDGES, p=PAST):
    """The road ahead turned deg (+ = right) from where the car points."""
    return dataclasses.replace(lane(x_cm=x_cm, conf=conf, p=p), heading_deg=deg)


@pytest.mark.parametrize("side", [-1, 1])
def test_a_road_that_bends_back_ends_the_turn_once_the_car_has_turned_enough(side):
    # the real mat's second left corner in the simulator: a right U-turn begins right after it,
    # the lane read 25-28 deg to the right, and the left lock ran on for 150 deg off the road
    back = bent(-side * 28.0, x_cm=-side * 1.5)
    c = turn(PAST, side=side, tip=False)
    t = feed(c, back, side * 1.0, 60)            # 60 deg: before corner_done_out_deg
    assert c.corner_since is not None
    feed(c, back, side * 1.0, 10, t0=t)
    assert c.corner_since is None
    off = turn(dataclasses.replace(PAST, corner_done_past_deg=0.0), side=side, tip=False)
    feed(off, back, side * 1.0, 120)
    assert off.corner_since is not None


def test_a_road_still_ahead_in_the_turn_does_not_end_it():
    c = turn(PAST, tip=False)
    feed(c, bent(28.0), 1.0, 100)                # 28 deg more to the right, the turn's own side
    assert c.corner_since is not None


def test_one_edge_alone_must_lie_nearly_straight_ahead():
    c = turn(PAST, side=-1, tip=False)
    feed(c, bent(28.0, conf=Confidence.ONE_EDGE), -1.0, 100)
    assert c.corner_since is not None


def test_a_u_turn_bends_back_only_past_its_one_edge_angle():
    c = turn(PAST)
    t = feed(c, bent(-28.0), 1.0, 145)
    assert c.corner_since is not None
    feed(c, bent(-28.0), 1.0, 10, t0=t)
    assert c.corner_since is None


# --- an S-bend: the next bend goes the other way before this turn has its end (corner_other_way_deg) ---

S_BEND = dataclasses.replace(PAST, corner_other_way_deg=25.0)


def other_way(side, deg=35.0, x_cm=3.0, **kw):
    """One edge line of a road that goes deg to the side away from the turn's."""
    return dataclasses.replace(bent(-side * deg, x_cm=-side * x_cm, conf=Confidence.ONE_EDGE, p=S_BEND), **kw)


@pytest.mark.parametrize("side", [-1, 1])
def test_a_road_that_goes_the_other_way_ends_a_short_turn(side):
    # a left bend of 54 deg with a right one right behind it (the simulator's board:3): one edge in view, 29-49 deg
    # to the right, and the left lock ran on to its cap of 150 deg, off the road
    c = turn(S_BEND, side=side, tip=False)
    t = feed(c, other_way(side), side * 1.0, 40)             # 40 deg: not sooner
    assert c.corner_since is not None
    feed(c, other_way(side), side * 1.0, 3, t0=t)
    assert c.corner_since is None
    off = turn(dataclasses.replace(S_BEND, corner_other_way_deg=0.0), side=side, tip=False)
    feed(off, other_way(side), side * 1.0, 120)
    assert off.corner_since is not None


@pytest.mark.parametrize("seen", [
    dict(deg=20.0),                                          # hardly the other way
    dict(x_cm=1.0),                                          # the way to the steering point goes straight on
    dict(corner_cm=15.0, corner_side=-1),                    # run 20261222_204554: a line across that goes on to the
])                                                           # turn's own side, and one edge misread for 3 frames
def test_a_doubtful_road_the_other_way_does_not_end_a_turn(seen):
    c = turn(S_BEND, side=-1, tip=False)
    feed(c, other_way(-1, **seen), -1.0, 58)                 # (past 60 deg one edge may end it as ever)
    assert c.corner_since is not None


def test_a_glimpse_of_a_road_the_other_way_does_not_end_a_turn():
    c = turn(S_BEND, side=-1, tip=False)
    t = feed(c, LOST, -1.0, 45)
    for _ in range(10):
        t = feed(c, other_way(-1), -1.0, 2, t0=t)            # two frames of it, again and again
        t = feed(c, LOST, -1.0, 1, t0=t)
    assert c.corner_since is not None


def test_a_u_turn_does_not_end_on_a_road_that_goes_the_other_way():
    c = turn(S_BEND)
    feed(c, other_way(1), 1.0, 140)
    assert c.corner_since is not None


# turn_fast_speed: faster on the full-lock circle, slower again before the turn's end
FAST = dataclasses.replace(ANGLE, corner_speed=6.05, speed_max=7.06, turn_fast_speed=8.07,
                           turn_fast_to_deg=35.0, uturn_fast_to_deg=125.0)


@pytest.mark.parametrize("side", [-1, 1])
@pytest.mark.parametrize("tip, to_deg", [(False, 35), (True, 125)])
def test_a_turn_is_fast_until_it_slows_down_for_its_end(tip, to_deg, side):
    c = turn(FAST, side=side, tip=tip, yaw=0.0)
    assert c.last.speed == 8.07                  # at once: the wheel locks before the motor speeds up
    t = feed(c, LOST, side * 1.0, to_deg - 1)
    assert (c.last.wheel, c.last.speed) == (50 + 50 * side, 8.07)
    feed(c, LOST, side * 1.0, 1, t0=t)
    assert (c.last.wheel, c.last.speed) == (50 + 50 * side, 6.05)


def test_a_turn_is_fast_only_while_the_camera_reads_its_angle():
    # a guessed angle would come too late: the last turns' rate is mostly a slow one
    c = turn(FAST, yaw=None)
    assert c.last.speed == 6.05
    t = feed(c, LOST, 1.0, 10)
    assert c.last.speed == 8.07
    feed(c, LOST, None, 1, t0=t)
    assert c.last.speed == 6.05


def test_a_fast_turn_slows_down_as_soon_as_the_road_lies_straight_ahead():
    # a corner taken for a U-turn is over at 90 deg, long before uturn_fast_to_deg
    p = dataclasses.replace(FAST, corner_done_frames=3)
    c = turn(p, tip=True, yaw=0.0)
    t = feed(c, LOST, 1.0, 90)
    assert c.last.speed == 8.07
    feed(c, bent(0.0, p=p), 1.0, 1, t0=t)
    assert c.in_corner and c.last.speed == 6.05


def test_a_turn_judged_by_the_seconds_is_never_fast():
    c = turn(dataclasses.replace(FAST, turn_by_angle=False), yaw=0.0)
    feed(c, LOST, 1.0, 5)
    assert c.last.speed == 6.05


def test_a_fast_speed_below_the_corners_own_changes_nothing():
    c = turn(dataclasses.replace(FAST, turn_fast_speed=5.04), yaw=0.0)
    assert c.last.speed == 6.05
    assert Params().turn_fast_speed == 0.0       # off by default


# corner_end_deg: a lock is told to end as much earlier as the car turns before it answers
AHEAD = dataclasses.replace(FAST, steer_ahead_s=0.25, corner_end_deg=15.0, corner_done_frames=3)


@pytest.mark.parametrize("side", [-1, 1])
def test_a_fast_lock_is_told_to_end_as_much_earlier_as_the_car_is_late(side):
    # 60 deg/s: 0.25 s and the two frames more that must agree are 19.8 deg
    c = turn(AHEAD, side=side, tip=False, yaw=0.0)
    t = feed(c, bent(side * 90.0, p=AHEAD), side * 2.4, 25)
    t = feed(c, bent(side * 36.0, p=AHEAD), side * 2.4, 5, t0=t)
    assert c.in_corner
    feed(c, bent(side * 34.0, p=AHEAD), side * 2.4, 3, t0=t)
    assert not c.in_corner


def test_without_it_the_same_lock_waits_for_the_road_as_ever():
    p = dataclasses.replace(AHEAD, corner_end_deg=0.0)
    c = turn(p, tip=False, yaw=0.0)
    t = feed(c, bent(90.0, p=p), 2.4, 25)
    t = feed(c, bent(34.0, p=p), 2.4, 5, t0=t)
    assert c.in_corner
    feed(c, bent(24.0, p=p), 2.4, 3, t0=t)
    assert not c.in_corner
    assert Params().corner_end_deg == 0.0


def test_a_slow_lock_ends_as_ever():
    # 10 deg/s: 3 deg by its answer, and 15 + 3 is less than corner_done_deg
    c = turn(AHEAD, tip=False, yaw=0.0)
    t = feed(c, bent(90.0, p=AHEAD), 0.4, 150)
    t = feed(c, bent(26.0, p=AHEAD), 0.4, 5, t0=t)
    assert c.in_corner
    feed(c, bent(24.0, p=AHEAD), 0.4, 3, t0=t)
    assert not c.in_corner


def test_a_turn_that_ends_ahead_of_time_is_fast_to_its_end():
    p = dataclasses.replace(AHEAD, turn_fast_to_deg=180.0, uturn_fast_to_deg=200.0)
    c = turn(p, tip=False, yaw=0.0)
    t = feed(c, bent(90.0, p=p), 2.4, 25)
    feed(c, bent(30.0, p=p), 2.4, 2, t0=t)
    assert c.in_corner and c.last.speed == 8.07


# uturn_done_one_edge_then_deg: the car turns on until its wheels answer, and that counts too
THEN = dataclasses.replace(AHEAD, corner_end_deg=3.0, uturn_done_one_edge_then_deg=180.0)


def one_edge(heading, p=THEN):
    """The road ahead at that angle (deg, + right), one edge of it seen, on the inner side of a right turn."""
    return dataclasses.replace(ulane(0, x_cm=1.0, conf=Confidence.ONE_EDGE, p=p), heading_deg=heading)


def test_a_fast_u_turn_may_end_on_one_edge_as_much_earlier_as_the_car_still_turns():
    # step 15's one wide lap (run 20261227_001657, 54.2 s): at 130 deg/s the car turned 40 deg more until its wheels answered,
    # the road read right on one edge from 143 deg on, and the lock went on to 157, waiting for 150
    c = turn(THEN, yaw=0.0)
    t = feed(c, one_edge(60.0), 5.2, 26)         # 135 deg, 43 to come: 178
    assert c.in_corner
    t = feed(c, one_edge(37.0), 5.2, 1, t0=t)
    t = feed(c, one_edge(34.0), 5.2, 1, t0=t)
    assert c.in_corner
    feed(c, one_edge(29.0), 5.2, 1, t0=t)        # the third frame that agrees: 151 deg
    assert not c.in_corner


def test_without_it_the_same_u_turn_waits_for_its_angle():
    p = dataclasses.replace(THEN, uturn_done_one_edge_then_deg=0.0)
    c = turn(p, yaw=0.0)
    t = feed(c, one_edge(60.0, p), 5.2, 26)
    for heading in (37.0, 34.0, 29.0, 23.0):     # the last two are past 150 deg
        t = feed(c, one_edge(heading, p), 5.2, 1, t0=t)
    assert c.in_corner
    feed(c, one_edge(18.0, p), 5.2, 1, t0=t)
    assert not c.in_corner
    assert Params().uturn_done_one_edge_then_deg == 0.0


def test_a_slow_u_turn_waits_for_its_angle_as_ever():
    # 25 deg/s: 8 deg to come at 149 deg turned. The false views of one edge (110-146 deg turned) are from such drives
    c = turn(THEN, yaw=0.0)
    t = feed(c, one_edge(5.0), 1.0, 149)
    assert c.in_corner
    feed(c, one_edge(5.0), 1.0, 3, t0=t)
    assert not c.in_corner


def test_a_corner_that_is_no_u_turn_does_not_end_by_the_u_turns_angle():
    p = dataclasses.replace(THEN, uturn_done_one_edge_then_deg=60.0, corner_done_one_edge_right_deg=115.0)
    c = turn(p, tip=False, yaw=0.0)
    feed(c, one_edge(5.0, p), 1.0, 90)
    assert c.in_corner


# turn_leave_speed: the car speeds up again before its turn is over
LEAVE = dataclasses.replace(AHEAD, turn_fast_to_deg=180.0, uturn_fast_to_deg=200.0,
                            turn_leave_speed=9.24, turn_leave_deg=45.0, uturn_leave_deg=120.0)


@pytest.mark.parametrize("side", [-1, 1])
@pytest.mark.parametrize("tip, from_deg", [(False, 45), (True, 120)])
def test_the_last_part_of_a_turn_is_faster(tip, from_deg, side):
    c = turn(LEAVE, side=side, tip=tip, yaw=0.0)
    t = feed(c, LOST, side * 1.0, from_deg - 1)
    assert (c.last.wheel, c.last.speed) == (50 + 50 * side, 8.07)
    feed(c, LOST, side * 1.0, 1, t0=t)
    assert (c.last.wheel, c.last.speed) == (50 + 50 * side, 9.24)


def test_a_turn_speeds_up_only_while_the_camera_reads_its_angle():
    c = turn(LEAVE, tip=False, yaw=0.0)
    t = feed(c, LOST, 1.0, 60)
    assert c.last.speed == 9.24
    feed(c, LOST, None, 1, t0=t)
    assert c.last.speed == LEAVE.corner_speed


def test_without_a_speed_for_leaving_a_turn_nothing_changes():
    c = turn(dataclasses.replace(LEAVE, turn_leave_speed=0.0), tip=False, yaw=0.0)
    feed(c, LOST, 1.0, 60)
    assert c.last.speed == 8.07
    assert Params().turn_leave_speed == 0.0      # off by default


@pytest.mark.parametrize("first, side, pause_s, cm_s, speeds", [
    (-1, -1, 0.2, 20.0, (6.05, 6.05)),      # the pink mat's second left turn, on the way into its second U-turn
    (-1, -1, 1.0, 9.0, (6.05, 6.05)),       # ...where the car only crept (run 20261225_134705: 0.9 and 1.0 s for 9 and 6 cm)
    (1, -1, 0.2, 20.0, (8.07, 9.24)),       # its first one, after the U-turn before it
    (-1, -1, 1.0, 22.0, (8.07, 9.24))])     # a road in between
def test_the_second_of_two_turns_the_same_way_may_have_a_speed_of_its_own(first, side, pause_s, cm_s, speeds):
    # taped flat to the floor (2026-12-27) the mat let the car drive that turn at 25-29 cm/s, and the U-turn behind it began too
    # late or too early in every lap (runs 20261227_122811 and _123008)
    p = dataclasses.replace(LEAVE, turn_again_speed=6.05, corner_rest_s=0.0)
    c = turn(p, side=first, tip=False, yaw=0.0)
    t = feed(c, LOST, first * 1.0, 80)
    while c.in_corner:
        t = feed(c, ulane(0, p=p), first * 1.0, 1, t0=t)
    c.take_speed(cm_s, cm_s * DT, cm_s)
    t = feed(c, ulane(0, p=p), 0.0, round(pause_s / DT), t0=t)
    c.take_yaw(0.0)
    c.step(ulane(0, corner_cm=p.corner_turn_cm - 1.0, corner_side=side, p=p), t)
    assert c.in_corner and not c.in_uturn and c.corner_side == side
    t = feed(c, LOST, side * 1.0, 20, t0=t + DT)
    now = c.last.speed
    feed(c, LOST, side * 1.0, 50, t0=t)
    assert (now, c.last.speed) == speeds
    assert Params().turn_again_speed == 0.0


@pytest.mark.parametrize("pause_s, speeds", [(0.2, (7.06, 7.06)), (1.0, (8.07, 9.24))])     # at 22 cm/s
def test_a_u_turn_right_after_a_turn_the_other_way_may_be_slower(pause_s, speeds):
    # the pink mat's second U-turn: its circle fills both roads (1.3 cm to spare at 15 cm/s, 0.8 at 24)
    p = dataclasses.replace(LEAVE, uturn_after_turn_speed=7.06, corner_rest_s=0.0)
    c = turn(p, side=-1, tip=False, yaw=0.0)
    t = feed(c, LOST, -1.0, 80)
    while c.in_corner:
        t = feed(c, ulane(0, p=p), -1.0, 1, t0=t)
    c.take_speed(22.0, 22.0 * DT, 22.0)
    t = feed(c, ulane(0, p=p), 0.0, round(pause_s / DT), t0=t)
    c.take_yaw(0.0)
    c.step(ulane(1, corner_cm=p.corner_turn_cm - 1.0, corner_side=1, p=p), t)
    assert c.in_uturn and c.corner_side == 1
    t = feed(c, LOST, 1.0, 20, t0=t + DT)
    now = c.last.speed
    feed(c, LOST, 1.0, 110, t0=t)
    assert (now, c.last.speed) == speeds
    assert Params().uturn_after_turn_speed == 0.0


# corner_min_deg: a fast lock may be over before corner_min_s
def test_a_lock_that_has_turned_far_enough_may_end_before_its_least_time():
    p = dataclasses.replace(AHEAD, corner_min_s=1.0, corner_min_deg=45.0)
    c = turn(p, tip=False, yaw=0.0)
    t = feed(c, bent(0.0, p=p), 2.4, 18)                # 43 deg in 0.72 s, the old road still straight ahead
    assert c.in_corner
    feed(c, bent(0.0, p=p), 2.4, 1, t0=t)
    assert not c.in_corner
    late = turn(dataclasses.replace(p, corner_min_deg=0.0), tip=False, yaw=0.0)
    t = feed(late, bent(0.0, p=p), 2.4, 24)
    assert late.in_corner                               # 0.96 s
    feed(late, bent(0.0, p=p), 2.4, 2, t0=t)
    assert not late.in_corner


def test_a_lock_whose_angle_is_guessed_keeps_its_least_time():
    # without the camera's yaw the angle is the commands' guess, which may be far off
    p = dataclasses.replace(AHEAD, corner_min_s=1.0, corner_min_deg=45.0)
    c = turn(p, tip=False, yaw=None)
    for i in range(1, 25):
        c.take_speed(18.0, 18.0 * 0.04)
        c.take_yaw(None)
        c.step(bent(0.0, p=p), 0.04 * i)
        assert c.in_corner
    assert c._turned >= 45.0


def test_the_road_ahead_is_judged_from_where_the_car_will_be():
    # at the end of the real mat's first U-turn the steering point was 5.5 cm to the inner side with the road 35 deg
    # to it: more than corner_done_cm, and under 2 cm once the car had answered. Waiting for it cost 15 deg
    p = AHEAD
    c = turn(p, tip=False, yaw=0.0)
    t = feed(c, bent(90.0, x_cm=8.0, p=p), 2.4, 25)
    t = feed(c, bent(34.0, x_cm=13.0, p=p), 2.4, 5, t0=t)     # the road beside the car: 5.5 cm even then
    assert c.in_corner
    feed(c, bent(34.0, x_cm=5.5, p=p), 2.4, 3, t0=t)
    assert not c.in_corner
    off = turn(dataclasses.replace(p, corner_end_deg=0.0), tip=False, yaw=0.0)
    t = feed(off, bent(90.0, x_cm=8.0, p=p), 2.4, 25)
    feed(off, bent(24.0, x_cm=5.5, p=p), 2.4, 5, t0=t)
    assert off.in_corner


# corner_done_first_sure: the road seen well once is still there when one of its lines leaves the view
def test_the_frames_after_a_well_seen_road_may_show_one_edge_of_it():
    p = dataclasses.replace(AHEAD, corner_done_first_sure=True, corner_done_one_edge_right_deg=115.0)
    assert p.corner_done_confidence > Confidence.ONE_EDGE

    def ends(p, *seen):
        c = turn(p, tip=False, yaw=0.0)
        t = feed(c, bent(90.0, p=p), 1.6, 45)               # 72 deg: one edge alone does not end it yet
        for deg, conf in seen:
            t = feed(c, bent(deg, conf=conf, p=p), 1.6, 1, t0=t)
        return not c.in_corner

    both, one = Confidence.BOTH_EDGES, Confidence.ONE_EDGE
    assert ends(p, (20.0, both), (18.0, one), (14.0, one))
    assert not ends(p, (20.0, one), (18.0, one), (14.0, one))           # never seen well
    assert not ends(p, (20.0, both), (60.0, one), (14.0, one))          # that edge says something else
    assert not ends(dataclasses.replace(p, corner_done_first_sure=False), (20.0, both), (18.0, one), (14.0, one))
    assert not Params().corner_done_first_sure

    # seen well a moment too early: the edge then shows the same road, as much nearer to straight ahead as the car turned
    early = 29.0                                                    # the turn may end from 28 deg on
    assert ends(p, (early, both), (early - 1.6, one), (early - 3.2, one), (early - 4.8, one))
    assert not ends(p, (early, both), (early - 20.0, one), (early - 21.6, one), (early - 23.2, one))    # another road
    lost = (None, Confidence.LOST)
    assert not ends(p, (early + 20.0, both), *[lost] * 12, *[(early - 1.6 * k, one) for k in range(4)])     # long ago
    off = dataclasses.replace(p, corner_done_first_sure=False)
    assert not ends(off, (early, both), (early - 1.6, one), (early - 3.2, one), (early - 4.8, one))


def test_a_road_seen_well_in_the_last_turn_does_not_count_in_the_next():
    p = dataclasses.replace(AHEAD, corner_done_first_sure=True, corner_done_one_edge_right_deg=115.0)
    c = turn(p, tip=False, yaw=0.0)
    t = feed(c, bent(30.0, p=p), 1.6, 3)
    assert c._sure is not None
    c.corner_since = None
    turn(p, tip=False, yaw=0.0, c=c)
    assert c._sure is None
