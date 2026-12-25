"""The car's measured speed and the throttle that holds it (driver/speed.py)."""
import dataclasses
import math

import numpy as np
import pytest

from core.controls import Command, byte_to_speed, speed_to_byte
from driver.controller import travel_cm_s
from driver.driver import Driver
from driver.params import CAR_PARAMS, Params, load_params
from driver.speed import ANSWER_S, GAP_MAX_S, LOCK_SETTLED_S, MOTOR_S, SMOOTH_S, TRIM, CarSpeed, SpeedHold
from driver.turn_plan import STEER_LAG_S, lock_radius_cm
from tests.synth import make_bev, render_frame

MAT = dataclasses.replace(Params(), on_mat=True)
DT = 0.04
AHEAD, RIGHT, LEFT = Command(50.0, 8.07), Command(100.0, 8.07), Command(0.0, 8.07)


# --- how fast the car drives ---------------------------------------------------------------

def test_the_speed_follows_the_floor():
    speed = CarSpeed(MAT)
    for _ in range(25):
        assert speed.update(AHEAD, DT, 0.0, 0.5) == 0.5            # what was measured is the way
    assert speed.cm_s == pytest.approx(0.5 / DT, rel=0.02)
    assert speed.seen


def test_a_frame_that_came_right_after_the_last_carries_a_whole_frames_way():
    speed = CarSpeed(MAT)
    for i in range(60):
        speed.update(AHEAD, 0.002 if i % 2 else 0.078, 0.0, 0.5)
    assert speed.cm_s < 0.5 / DT * 1.6                              # not 0.5 cm in 2 ms: 250 cm/s


@pytest.mark.parametrize("cmd, side", [(RIGHT, 1), (LEFT, -1)])
def test_at_full_lock_the_yaw_says_how_fast(cmd, side):
    speed, yaw = CarSpeed(MAT), side * 30.0 * DT                    # 30 deg/s
    ways = [speed.update(cmd, DT, yaw, 0.1) for _ in range(40)]
    assert ways[0] == 0.1                                           # the wheels still turn: the floor's word
    assert ways[-1] == pytest.approx(math.radians(30.0 * DT) * lock_radius_cm(side, MAT))
    assert speed.cm_s == pytest.approx(math.radians(30.0) * lock_radius_cm(side, MAT), rel=0.02)
    assert ways.index(ways[-1]) * DT == pytest.approx(LOCK_SETTLED_S, abs=2 * DT)


def test_a_backing_car_goes_back():
    speed, back = CarSpeed(MAT), Command(100.0, -5.0)
    for _ in range(40):
        way = speed.update(back, DT, -20.0 * DT, None)              # backwards at full right lock it turns left
    assert way < 0 and speed.cm_s < 0


def test_a_frame_that_shows_nothing_keeps_the_speed():
    speed = CarSpeed(MAT)
    for _ in range(25):
        speed.update(AHEAD, DT, 0.0, 0.4)                           # 10 cm/s, where the table says 15
    way = speed.update(AHEAD, DT, 0.0, None)
    assert not speed.seen
    assert way == pytest.approx(0.4, rel=0.05)
    for _ in range(500):
        speed.update(AHEAD, DT, 0.0, None)
    assert speed.cm_s == pytest.approx(travel_cm_s(AHEAD, MAT), rel=0.05)     # and in the end is the command's


def test_a_stopped_car_stands_soon():
    speed = CarSpeed(MAT)
    for _ in range(25):
        speed.update(AHEAD, DT, 0.0, 0.6)
    for _ in range(25):
        speed.update(Command.stop(), DT, 0.0, None)
    assert speed.cm_s < 0.7


def test_after_a_gap_in_the_video_the_car_stood_the_rest():
    speed = CarSpeed(MAT)
    for _ in range(25):
        speed.update(AHEAD, DT, 0.0, 0.4)
    assert speed.update(AHEAD, 3.0, 0.0, 0.4) <= 1.3 * GAP_MAX_S * 10.0
    assert not speed.seen


# --- the throttle that holds it --------------------------------------------------------------

def drive(hold, cmd, share, seconds, start=0.0, seen=True, late_s=0.4, tau_s=0.5):
    """A car that is `share` times as fast as the table, from standing under the hold's throttle for cmd (or
    cmd(t)): its speeds and throttles."""
    speed, t, v, sent, out, gas = CarSpeed(MAT), start, 0.0, [], [], []
    while t < start + seconds:
        ran = hold.command(t, cmd(t) if callable(cmd) else cmd)
        sent.append((t, ran))
        now = [c for at, c in sent if at <= t - late_s]
        v += DT / tau_s * ((share * travel_cm_s(now[-1], MAT) if now else 0.0) - v)
        t += DT
        speed.cm_s, speed.seen = v, seen
        hold.learn(t, DT, speed)
        out.append(v)
        gas.append(ran.speed)
    return np.array(out), np.array(gas)


@pytest.mark.parametrize("cmd", [AHEAD, RIGHT, LEFT])
@pytest.mark.parametrize("share", [0.6, 1.0, 1.4])
def test_a_weak_and_a_strong_car_drive_at_the_speed_asked_for(cmd, share):
    v, gas = drive(SpeedHold(MAT), cmd, share, 40.0)
    assert v[-250:].mean() == pytest.approx(travel_cm_s(cmd, MAT), rel=0.12)
    assert np.sign(gas[-250:].mean() - cmd.speed) == -np.sign(share - 1.0) or share == 1.0
    assert v[-250:].std() < 0.15 * v[-250:].mean()                  # and it does not swing


def test_a_weak_battery_shows_everywhere_and_each_full_lock_adds_its_own():
    hold = SpeedHold(MAT)
    drive(hold, RIGHT, 0.6, 20.0)
    assert hold.trim(1) > hold.trim(0) > 0.2
    assert hold.trim(0) == hold.trim(-1)


def test_it_finds_the_battery_in_the_first_seconds():
    hold = SpeedHold(MAT)
    drive(hold, AHEAD, 1.3, 4.0)
    soon = hold.trim(0)
    drive(hold, AHEAD, 1.3, 40.0, start=4.0)
    assert soon == pytest.approx(hold.trim(0), abs=0.35) and soon < -0.5


def test_it_learns_only_from_a_measured_speed():
    hold = SpeedHold(MAT)
    drive(hold, AHEAD, 0.5, 20.0, seen=False)
    assert hold.trim(0) == 0.0


def test_a_car_held_by_hand_does_not_wind_it_up():
    hold = SpeedHold(MAT)
    drive(hold, AHEAD, 0.0, 60.0)
    assert hold.trim(0) == TRIM[1]


@pytest.mark.parametrize("cmd", [AHEAD, RIGHT, LEFT])
def test_a_car_that_was_held_is_not_too_fast_for_longer_the_longer_it_was_held(cmd):
    too_fast_s = []
    for held_s in (10.0, 40.0):
        hold = SpeedHold(MAT)
        drive(hold, cmd, 0.0, held_s)
        v, _ = drive(hold, cmd, 1.0, 30.0, start=held_s)
        too_fast_s.append((v > 1.1 * travel_cm_s(cmd, MAT)).sum() * DT)
    assert too_fast_s[1] <= too_fast_s[0] + 0.2


def test_a_slow_down_is_not_an_error():
    hold, steady = SpeedHold(MAT), SpeedHold(MAT)
    drive(steady, Command(50.0, 9.0), 1.0, 20.0)                    # a slower and a faster command in turn, every second
    v, _ = drive(hold, lambda t: Command(50.0, 7.5 if int(t) % 2 else 9.0), 1.0, 40.0)
    assert hold.trim(0) == pytest.approx(steady.trim(0), abs=0.35)


@pytest.mark.parametrize("more", [-0.6, 1.0, 1.8])
def test_it_learns_what_the_battery_gives(more):
    """The car drives as the table says for `more` % more throttle."""
    hold, speed, t, v, sent = SpeedHold(MAT), CarSpeed(MAT), 0.0, 0.0, []
    trims = []
    while t < 12.0:
        cmd = Command(100.0, 9.2) if 4.0 < t < 8.0 else Command(50.0, 9.2)
        sent.append((t, hold.command(t, cmd)))
        now = [c for at, c in sent if at <= t - 0.35]
        v += DT / 0.45 * ((travel_cm_s(Command(now[-1].wheel, now[-1].speed + more), MAT) if now else 0.0) - v)
        t += DT
        speed.cm_s, speed.seen = v, True
        hold.learn(t, DT, speed)
        trims.append(hold.trim(0))
    assert abs(trims[round(3.9 / DT)] + more) < 0.5 * abs(more)     # most of it is known before the first corner
    assert trims[-1] == pytest.approx(-more, abs=0.25)


def test_after_someone_else_drove_it_starts_with_no_more_than_the_tables_throttle():
    weak, strong = SpeedHold(MAT), SpeedHold(MAT)
    drive(weak, AHEAD, 0.6, 20.0)
    drive(strong, AHEAD, 1.5, 20.0)
    kept = strong.trim(0)
    weak.restart()
    strong.restart()
    assert weak.trim(0) == 0.0 and strong.trim(0) == kept < 0


def test_a_car_that_starts_again_is_not_a_slow_car():
    hold = SpeedHold(MAT)
    drive(hold, AHEAD, 1.0, 20.0)
    before = hold.trim(0)
    hold.forget()                                                   # it was stopped (the video had gone), and drives on
    drive(hold, AHEAD, 1.0, 3.0, start=25.0)
    assert hold.trim(0) == pytest.approx(before, abs=0.15)


@pytest.mark.parametrize("cmd", [Command.stop(), Command(100.0, 0.0), Command(20.0, -6.0)])
def test_a_stop_and_a_way_back_go_through_as_they_are(cmd):
    hold = SpeedHold(MAT)
    hold.shared = 1.0
    assert hold.command(0.0, cmd) == cmd


@pytest.mark.parametrize("speed", [6.6, 7.06, 7.45, 7.9, 8.07, 8.2, 9.0])
def test_between_two_throttle_bytes_the_car_gets_both_in_turn(speed):
    hold = SpeedHold(MAT)
    out = [hold.command(i * DT, Command(30.0, speed)) for i in range(400)]
    assert np.mean([c.speed for c in out]) == pytest.approx(speed, abs=0.02)
    assert {c.wheel for c in out} == {30.0}
    assert all(c.speed == byte_to_speed(speed_to_byte(c.speed)) for c in out)
    assert len({c.speed for c in out}) <= 2


# --- the speed the car will have until it answers ----------------------------------------------

def forecasts(cmds, start=0.0, hold=None):
    """A car that answers ANSWER_S late, with MOTOR_S: for every command (one a frame) what CarSpeed shows, what the
    hold expects, and the speed the car then really had over the next STEER_LAG_S."""
    hold, speed, v, shown, soon, true = hold or SpeedHold(MAT), CarSpeed(MAT), start, [], [], []
    speed.cm_s = start
    for i in range(len(cmds)):
        late = i - round(ANSWER_S / DT)
        v += DT / MOTOR_S * ((travel_cm_s(cmds[late], MAT) if late >= 0 else start) - v)
        speed.cm_s += DT / SMOOTH_S * (v - speed.cm_s)
        true.append(v)
        shown.append(speed.cm_s)
        soon.append(hold.soon_cm_s(i * DT, DT, speed))
        hold.command(i * DT, cmds[i])
    n = round(STEER_LAG_S / DT)
    return np.array(shown[:-n]), np.array(soon[:-n]), np.convolve(true, np.ones(n) / n, "valid")[1:][:len(cmds) - n]


def test_a_car_that_speeds_up_is_expected_to_be_faster_than_it_shows():
    shown, soon, true = forecasts([Command(50.0, 6.0)] * 50 + [Command(50.0, 9.2)] * 50, start=travel_cm_s(Command(50.0, 6.0), MAT))
    gains = slice(56, 75)
    assert (true - shown)[gains].max() > 3.0                                 # the picture is late by this much...
    assert np.abs(true - soon)[50:].max() < 0.35 * (true - shown).max()      # ...and most of it is foreseen


def test_a_car_that_slows_down_is_expected_to_be_slower():
    shown, soon, true = forecasts([AHEAD] * 50 + [LEFT] * 40, start=travel_cm_s(AHEAD, MAT))
    assert (shown - soon)[58:66].min() > 0.5
    assert np.abs(true - soon)[50:].max() < 0.5 * (shown - true).max()


def test_at_a_steady_speed_the_measured_one_stays():
    shown, soon, _ = forecasts([AHEAD] * 100, start=travel_cm_s(AHEAD, MAT))
    assert soon == pytest.approx(shown, abs=0.05)
    speed, hold = CarSpeed(MAT), SpeedHold(MAT)
    speed.cm_s = 9.0                                                         # whatever the table says of the command
    for i in range(100):
        soon = hold.soon_cm_s(i * DT, DT, speed)
        hold.command(i * DT, AHEAD)
    assert soon == pytest.approx(9.0, abs=0.1)


def test_after_someone_else_drove_the_measured_speed_counts():
    hold, speed = SpeedHold(MAT), CarSpeed(MAT)
    for i in range(20):
        hold.command(i * DT, AHEAD)
    hold.forget()
    speed.cm_s = 12.0
    assert hold.soon_cm_s(20 * DT, DT, speed) == 12.0


# --- in the driver -----------------------------------------------------------------------------

@pytest.mark.parametrize("name", ["classic_circle_step9.json", "classic_circle_step12.json"])
def test_the_driver_measures_its_speed_and_corrects_the_throttle(name, monkeypatch):
    p = load_params(CAR_PARAMS.with_name(name))
    d = Driver(p, "car")
    frame = render_frame(make_bev(p), d.birdseye)
    monkeypatch.setattr(d.floor, "update", lambda *a: 0.6)          # 15 cm/s
    advance, ways = d.path_finder.memory.advance, []
    monkeypatch.setattr(d.path_finder.memory, "advance", lambda *a: (ways.append(a[-1]), advance(*a)))
    d.speed_hold.shared = 1.5                                       # a full battery
    for i in range(60):
        r = d.step(frame, DT * i)
        if i:
            assert r.way_cm == ways[-1] == 0.6
    assert d.controller.speed_cm_s() == d.car_speed.cm_s == pytest.approx(15.0, abs=1.0)
    assert r.command.speed < d.controller.last.speed - 0.5
    d.ran(r.command)
    d.step(frame, DT * 60)
    assert len(d.speed_hold._sent) > 1
    d.ran(Command.stop())                                           # the window stopped the car: these did not run
    d.step(frame, DT * 61)
    assert len(d.speed_hold._sent) == len(d.speed_hold._asked) == 1
    d.forget_motion(Command.stop())
    assert not d.speed_hold._sent and d.car_speed.cm_s == 0.0
