"""Faster on a long straight (straight_speed): where the path along the road is seen going straight on far enough."""
import dataclasses
import json

import numpy as np
import pytest

from driver.controller import Controller
from driver.driver import Driver
from driver.lane import Confidence
from driver.params import Params, load_params
from driver.simple.path import Path
from driver.speed import SpeedHold
from driver.turn_plan import runs_straight
from core.controls import Command
from tests.synth import make_bev_chain, render_frame, straight_chain
from tests.test_far_point import lane

FAST = dataclasses.replace(Params(), corner=True, uturn_cue=True, speed_max=12.6, speed_table=[[0.0, 12.6]], cap_dashes=12.6,
                           speed_rise_per_frame=0.61, corner_slow_cm=30.0, corner_speed=9.5,
                           straight_speed=20.0, straight_from_cm=40.0, straight_rise_per_frame=2.0)


def road(to_cm=57.0, seen_to_cm=None, slant=0.0, bend_at_cm=None):
    """The path of a road straight on (slant: cm to the side per cm), turning right at bend_at_cm; this frame's lines show it
    up to seen_to_cm."""
    y = np.arange(-8.0, to_cm + 0.1, 0.5)
    xy = np.stack([slant * y, y], axis=1)
    if bend_at_cm is not None:
        past = np.maximum(0.0, y - bend_at_cm)
        xy = np.stack([past, np.minimum(y, bend_at_cm)], axis=1)
    return Path(xy, xy[:, 1] <= (seen_to_cm if seen_to_cm is not None else to_cm))


def test_a_road_seen_straight_on_that_far_runs_straight():
    assert runs_straight(road(), 40.0)
    assert runs_straight(road(slant=0.15), 40.0)            # the car stands at an angle to it (9 deg)
    assert not runs_straight(None, 40.0)


def test_a_road_that_ends_or_bends_before_does_not():
    # the pink mat's short columns end 25-35 cm ahead of the car, its long straight shows 45-57 until 22 cm before the lock
    # (runs 20261227_122811 and _123336)
    assert not runs_straight(road(to_cm=35.0), 40.0)
    assert not runs_straight(road(bend_at_cm=30.0), 40.0)
    assert not runs_straight(road(seen_to_cm=30.0), 40.0)   # only remembered that far
    y = np.arange(-8.0, 57.0, 0.5)
    gentle = Path(np.stack([0.3 * np.maximum(0.0, y - 20.0), y], axis=1), y < 57.0)
    assert not runs_straight(gentle, 40.0)                  # it is seen that far, but bends by 17 deg from 20 cm on


def test_nor_does_one_that_the_car_does_not_drive_along_yet():
    # right after the pink mat's first corner the next piece is seen straight too, 6-25 deg to the side (run 20261227_123156);
    # back on the road after it was lost, the middle lay 5 cm beside the car (run 20261227_123008)
    assert not runs_straight(road(slant=0.3), 40.0)
    beside = road()
    assert not runs_straight(Path(beside.xy + [5.0, 0.0], beside.seen), 40.0)
    assert runs_straight(Path(beside.xy + [4.0, 0.0], beside.seen), 40.0)


def drive(c, the_lane, n, t0=0.0):
    """n frames of the_lane, 0.04 s apart: the speeds asked for, and the next frame's time."""
    return [c.step(the_lane, t0 + 0.04 * i).speed for i in range(n)], t0 + 0.04 * n


def ahead(straight=True, **kw):
    """The road straight ahead, both edges in view; straight: seen straight on far enough."""
    return dataclasses.replace(lane(0.0, p=FAST, **kw), straight_ahead=straight)


def test_the_car_is_faster_while_the_road_goes_straight_on():
    c = Controller(FAST)
    before, t = drive(c, ahead(False), 30)
    assert before[-1] == pytest.approx(12.6)
    fast, t = drive(c, ahead(), 10, t)
    assert fast[:3] == pytest.approx([12.6] * 3)            # on a short piece a few frames show one too
    assert fast[3:7] == pytest.approx([14.6, 16.6, 18.6, 20.0]) and fast[-1] == pytest.approx(20.0)
    after, t = drive(c, ahead(False), 1, t)
    assert after == pytest.approx([12.6])                   # it slows down at once...
    assert drive(c, ahead(), 1, t)[0] == pytest.approx([14.6])      # ...and one wrong frame costs no more than itself


def test_not_right_after_a_turn():
    # after the pink mat's second U-turn the next piece shows straight at once, the car 2-6 cm beside its middle (run 20261227_123156)
    c = Controller(FAST)
    _, t = drive(c, ahead(False), 30)
    c._corner_end_t = t
    speeds, _ = drive(c, ahead(), 20, t)                    # 0.04 s apart: 0.3 s, and four frames that show it
    assert max(speeds[:10]) <= 12.6 + 1e-6 and speeds[11] > 12.6 and speeds[-1] == pytest.approx(20.0)


def test_after_a_u_turn_only_where_the_road_really_goes_on():
    # the piece between the pink mat's second U-turn and its last corner (22-35 cm) shows 40 cm straight on at first: in the
    # replays of 2026-12-27 the car was fast there in 9 of 28 laps, from 7 cm behind the U-turn until 17 cm before the corner's lock
    def fast_after_cm(turned_deg):
        c = Controller(FAST)
        _, t = drive(c, ahead(False), 30)
        c._laps.begins(1, 5.0)
        c._laps.ends(turned_deg)
        c._corner_end_t, c._since_turn_cm = t, 0.0
        for k in range(1, 60):
            c.take_yaw(0.0)
            c.take_speed(20.0, 0.8, 20.0)
            if c.step(ahead(), t + 0.04 * k).speed > 12.6 + 1e-6:
                return 0.8 * k
    assert fast_after_cm(90.0) == pytest.approx(8.8, abs=0.9)
    assert fast_after_cm(175.0) == pytest.approx(22.4, abs=1.7)


@pytest.mark.parametrize("why", ["a line across", "one edge", "an island", "a line across just now"])
def test_not_when_anything_else_lies_ahead(why):
    c = Controller(FAST)
    _, t = drive(c, ahead(False), 30)
    the_lane = {"a line across": ahead(corner_cm=35.0), "one edge": ahead(conf=Confidence.ONE_EDGE),
                "an island": dataclasses.replace(ahead(), uturn_side=1, uturn_cm=20.0, uturn_seen_cm=5.0),
                "a line across just now": ahead()}[why]
    if why == "a line across just now":
        _, t = drive(c, ahead(corner_cm=28.0), 1, t)
    speeds, _ = drive(c, the_lane, 6, t)
    assert max(speeds) <= 12.6 + 1e-6


def test_off_by_default():
    assert Params().straight_speed == 0.0
    c = Controller(dataclasses.replace(FAST, straight_speed=0.0))
    assert max(drive(c, ahead(), 40)[0]) == pytest.approx(12.6)


@pytest.mark.parametrize("key", ["straight_from_cm", "straight_rise_per_frame"])
def test_its_sizes_are_above_zero(tmp_path, key):
    # a rise below 0 would back the car up on the straight, and 0 cm would call every road straight
    path = tmp_path / "p.json"
    path.write_text(json.dumps({key: -2.0}), encoding="utf-8")
    with pytest.raises(ValueError, match=key):
        load_params(path)


def test_the_driver_says_that_the_road_goes_straight_on():
    p = dataclasses.replace(load_params("params/classic_circle_step14.json"), straight_speed=20.0, mat_color=False)
    for far, straight in ((70.0, True), (34.0, False)):
        d = Driver(p, "car")
        frame = render_frame(make_bev_chain(p, straight_chain(f1=far)), d.birdseye)
        for k in range(6):
            result = d.step(frame, 0.04 * k)
        assert result.lane.straight_ahead == straight


def test_the_fast_straight_teaches_nothing_about_the_battery():
    # the floor's speed reads low there (24 cm/s for 32 on the long straight, run 20261227_122811 against the phone's film), and
    # what was learned from it would make the car too fast in the corner that follows
    p = dataclasses.replace(FAST, speed_hold=True, on_mat=True)
    for asked, learns in ((12.0, True), (20.0, False)):
        hold = SpeedHold(p)
        from driver.speed import CarSpeed
        speed = CarSpeed(p)
        for k in range(100):
            speed.update(Command(50.0, asked), 0.04, None, 0.04 * 15.0)      # far slower than asked for
            hold.learn(0.04 * k, 0.04, speed)
            hold.command(0.04 * k, Command(50.0, asked))
        assert (hold.trim(0) > 0.2) == learns


KNOWN = dataclasses.replace(FAST, lap_road=True, lap_brake_cm=20.0)


def known(cm, straight=True, n=60, p=KNOWN):
    """The speeds on a road that was cm long in the last lap (None = not known), at 1.2 cm a frame: [(cm driven, speed)]."""
    c = Controller(p)
    c._road_cm, c._since_turn_cm = cm, 0.0
    out = []
    for i in range(n):
        c.take_speed(30.0, 1.2, 30.0)
        out.append((1.2 * (i + 1), c.step(ahead(straight), 0.04 * i).speed))
    return out


def test_with_the_lap_memory_only_a_road_known_to_be_long_is_a_fast_one():
    # the line across comes into view 23-30 cm ahead: from 40 cm/s the car cannot slow down in time (run 20261227_143156, 62.5 s)
    assert max(speed for _, speed in known(None)) == pytest.approx(12.6)
    assert max(speed for _, speed in known(19.0)) == pytest.approx(12.6)
    assert max(speed for _, speed in known(60.0)) == pytest.approx(20.0)


def test_the_car_slows_down_before_the_end_of_that_road():
    drive = known(60.0, n=80)
    assert all(speed <= 9.5 for cm, speed in drive if 40.0 <= cm <= 80.0)
    assert drive[29][1] == pytest.approx(20.0)              # (36 cm: not yet)
    assert drive[-1][1] == pytest.approx(12.6)              # the turn did not come: this is not the road of the last lap


def test_where_it_was_not_fast_the_memory_changes_nothing():
    without = dataclasses.replace(KNOWN, lap_road=False, straight_speed=0.0)
    assert known(60.0, straight=False) == known(60.0, straight=False, p=without)


def test_a_road_is_forgotten_with_its_lap():
    for forget in (lambda c: c.forget_motion(Command(50.0, 10.0)), lambda c: c._start_ladder(1.0)):
        c = Controller(KNOWN)
        c.step(ahead(), 0.0)
        c._road_cm = 50.0
        forget(c)
        assert c._road_cm is None


def test_step_17_turns_as_step_14():
    # step 14 drove seven clean laps where step 17 with faster turns left the road (2026-12-27): only the straight is faster
    was, now = (json.load(open(f"params/classic_circle_step{n}.json", encoding="utf-8")) for n in (14, 17))
    new = {key: value for key, value in now.items() if was.get(key) != value}
    # ...and lines are looked for with two thirds of the thresholds: in little light one picture in four is smeared by the car's own
    # motion, and the line in it reaches 0.5 to 0.9 of the old ones (runs 20261227_155613 and _155757: past the first U-turn, off the mat)
    # ...and there the path does not always show the second of two left corners in time: its line across may then begin the lock 0.3 s
    # after the first one, not 0.6 s, which this car drives 12 cm in (run 20261227_163346, 58.6 s: off the mat at the U-turn after it)
    assert new == {"straight_speed": 20.0, "lap_road": True, "lap_brake_cm": 20.0, "turn_commit_wheel": 100.0,
                   "line_diff_threshold": 40.0, "line_far_threshold": 30.0, "corner_rest_s": 0.3,
                   # ...and before a plain wall the camera does not see the car turning (run 20261227_171223, 21.0 s: the first lock of a
                   # drive went over to the rule by seconds, made for turns of 5 s, and ended after 111 deg instead of 90)
                   "yaw_zero_match": 0.5, "yaw_missing_max": 1.0}
    assert set(was) <= set(now)


def test_the_second_left_corner_does_not_wait_out_the_long_rest_for_its_line():
    # run 20261227_163346, 57.96 to 58.56 s: the line across was near enough 0.4 s after the first left lock, and the path was not sure
    first = load_params("params/classic_circle_step17.json")
    for rest_s, begins_s in ((first.corner_rest_s, 0.3), (0.6, 0.6)):
        p = dataclasses.replace(first, corner_rest_s=rest_s)
        c, t = Controller(p), 0.0
        c._corner_end_t, c._corner_end_side = 0.0, -1
        while c.corner_since is None and t < 2.0:
            t += 0.04
            c.step(lane(0.0, corner_cm=17.0, corner_side=-1, p=p), t)
            c.last = Command.stop()                              # (it stands: only the time counts)
        assert c.corner_side == -1 and t == pytest.approx(begins_s, abs=0.05)


def test_a_tight_turn_goes_on_without_its_road_only_from_turn_commit_wheel_on():
    # back on the road after a right corner the wheel is far to the left; then one edge line is in view. Run 20261227_151133,
    # 24.8 s: the car turned on to the left for 0.7 s, and the next corner went to the right
    for commit_wheel, goes_on in ((15.0, True), (100.0, False)):
        p = dataclasses.replace(FAST, turn_commit_wheel=commit_wheel)
        c = Controller(p)
        for i in range(p.recover_frames + 3):
            c.step(lane(x_cm=-5.0, p=p), 0.04 * i)
        assert c.last.wheel < 35.0
        c.step(lane(0.0, conf=Confidence.ONE_EDGE, p=p), 1.0)
        assert c.in_turn_memory is goes_on
