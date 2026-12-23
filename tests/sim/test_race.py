import math, numpy as np, pytest
from core.controls import Command
from driver.params import Params
from sim.params import SimParams
from sim.race import Race
from sim.track import oval_track

QUIET = SimParams(effects=False, steer_offset_max_deg=0.0, speed_noise=0.0)

def test_delays_shift_commands_by_whole_frames():
    seen = []
    r = Race(oval_track(), SimParams(effects=False, command_delay_frames=2, speed_noise=0.0),
             control=lambda res: Command(50, 100 if not seen else 0))
    for _ in range(4):
        info = r.step(); seen.append(info.command.speed)
    assert seen == [0, 0, 100, 0]

@pytest.mark.slow
def test_stopped_car_finishes_at_60_s_with_zero_laps():
    r = Race(oval_track(), QUIET, control=lambda res: Command.stop())
    res = r.run()
    assert res.frames == round(60 * QUIET.fps) and res.laps == 0 and res.progress_laps == 0.0
    assert res.exits == 0 and not res.stuck and math.isfinite(sum(res.confidence_shares.values()))

def test_straight_wheel_leaves_the_oval_and_headless_race_ends():
    r = Race(oval_track(), QUIET, control=lambda res: Command(50, 60))
    res = r.run()
    assert res.stuck and res.first_exit_time < 10 and res.exits == 1
    assert abs(res.frames - (res.first_exit_time + 5.0) * QUIET.fps) <= 3      # 5 s off the road

def test_marshal_mode_puts_the_car_back_and_counts():
    r = Race(oval_track(), QUIET, mode="marshal", control=lambda res: Command(50, 60))
    for _ in range(25 * 15): r.step()
    res = r.result()
    assert res.exits >= 1 and res.off_track_count >= 2 and not r.finished

def at(r, t, s, progress=None):
    x, y, h = t.pose_at(s)
    r.place(x, y, h, progress_cm=progress)
    return r.step()

def test_progress_wraps_forward_at_the_start_line():
    t = oval_track()
    r = Race(t, QUIET, control=lambda res: Command.stop())
    at(r, t, t.length - 1.0, progress=t.length - 1.0)        # just before the line, almost a lap
    info = at(r, t, 1.0)
    assert info.progress_cm == pytest.approx(t.length + 1.0, abs=0.5) and info.laps == 1

def test_reversing_over_the_line_does_not_add_laps():
    t = oval_track()
    r = Race(t, QUIET, control=lambda res: Command.stop())
    at(r, t, t.length - 1.0, progress=t.length - 1.0)
    at(r, t, 1.0)                                            # over the line: lap 1
    at(r, t, t.length - 1.0)                                 # back over it
    info = at(r, t, 1.0)                                     # and over again
    assert info.laps == 1 and len(r.result().lap_times) == 1

def test_same_seed_same_race():
    r1, r2 = Race(oval_track(), SimParams(), seed=3), Race(oval_track(), SimParams(), seed=3)
    for _ in range(50):
        i1, i2 = r1.step(), r2.step()
    assert np.array_equal(i1.frame, i2.frame) and i1.command == i2.command


# --- exits, the penalty and the 5 s limit ---------------------------------------------

from sim.car import CarState


def put(r, t, s, side_cm=0.0):
    """Move the car to track position s, side_cm to the left of the center line (without
    telling the race: the race finds out by itself), and step once."""
    x, y, h = t.pose_at(s % t.length)
    r.car.state = CarState(x - side_cm * math.sin(h), y + side_cm * math.cos(h), h)
    return r.step()


def parked(mode="headless"):
    t = oval_track()
    r = Race(t, QUIET, mode=mode, control=lambda res: Command.stop())
    at(r, t, 50.0, progress=50.0)
    return r, t


def test_one_exit_costs_a_quarter_lap():
    r, t = parked()
    for _ in range(3):
        put(r, t, 50.0, 40.0)
    for _ in range(30):
        put(r, t, 50.0)
    res = r.result()
    assert res.exits == 1 and r.off_since is None and not res.stuck
    assert res.score == pytest.approx(res.progress_laps - 0.25)


def test_touching_the_line_again_within_a_second_is_the_same_exit():
    r, t = parked()
    put(r, t, 50.0, 40.0)
    for _ in range(10):
        put(r, t, 50.0)
    put(r, t, 50.0, 40.0)
    for _ in range(30):
        put(r, t, 50.0)
    assert r.result().exits == 1


def test_the_5_s_clock_does_not_reset_for_a_short_return():
    r, t = parked()
    start = r.index
    put(r, t, 50.0, 40.0)
    while not r.finished:
        for _ in range(10):
            put(r, t, 50.0)                  # back for 0.4 s now and then
        put(r, t, 50.0, 40.0)
    assert r.result().stuck and r.index - start <= 5 * QUIET.fps + 12


def test_marshal_puts_the_car_back_after_5_s_and_goes_on():
    r, t = parked("marshal")
    infos = []
    while not (infos and infos[-1].put_back) and len(infos) < 10 * QUIET.fps:
        infos.append(put(r, t, 50.0, 40.0))          # kept off the road until the marshal comes
    assert infos[-1].put_back and not r.finished and r.result().exits == 1
    assert len(infos) == round(5 * QUIET.fps) + 1         # the first frame off, then 5 s
    info = r.step()                          # the car stays where it was put back
    assert not info.off_track and r.off_since is None      # the put-back ended the exit
    assert abs(info.progress_cm - 50.0) < 1.0


def test_progress_does_not_grow_off_the_road():
    r, t = parked()
    put(r, t, 50.0, 40.0)
    info = put(r, t, 80.0)                   # back on the road further on: a shortcut
    assert info.progress_cm == pytest.approx(50.0, abs=0.5)
    r, t = parked()
    put(r, t, 50.0, 40.0)
    info = put(r, t, 40.0)                   # back behind the exit point
    assert info.progress_cm == pytest.approx(40.0, abs=0.5)


def test_a_shortcut_to_another_part_of_the_track_is_not_back():
    r, t = parked()
    put(r, t, 50.0, 40.0)
    while not r.finished:
        info = put(r, t, 50.0 + t.length / 2)    # on the road, but half a lap away
    assert info.off_track and r.result().stuck


@pytest.mark.parametrize("side", [1.0, -1.0])
def test_riding_the_line_through_a_turn_comes_back(side):
    r, t = parked()
    s = 50.0
    for _ in range(45):                       # 90 cm with the car's middle just over the line
        s += 2.0
        put(r, t, s, side * (t.half_width_at(0) + 1.0))
    for _ in range(30):
        s += 2.0
        put(r, t, s)
    res = r.result()
    assert res.exits == 1 and r.off_since is None and not res.stuck


def test_a_shortcut_across_the_floor_gains_nothing():
    r, t = parked()
    put(r, t, 50.0, 40.0)
    infos = [put(r, t, 110.0) for _ in range(30)]      # back on the road 60 cm further on
    assert all(i.progress_cm == pytest.approx(50.0, abs=0.5) for i in infos)


def test_marshal_put_back_does_not_count_the_same_road_twice():
    r, t = parked("marshal")
    s = 50.0
    put(r, t, s, 40.0)
    for _ in range(6):                        # short returns, driving on, within one exit
        for _ in range(10):
            s += 3.0
            info = put(r, t, s)
        s += 3.0
        info = put(r, t, s, 40.0)
    while not info.put_back:
        info = put(r, t, s, 40.0)
    assert info.progress_cm <= 50.0 + 1.0     # back at the exit point, with its progress


def test_the_put_back_makes_the_driver_forget_its_motion():
    r, t = parked("marshal")
    seen = []
    r.driver.forget_motion = lambda cmd: seen.append(cmd)
    info = put(r, t, 50.0, 40.0)
    while not info.put_back:
        info = put(r, t, 50.0, 40.0)
    assert seen == [Command.stop()]


def test_a_controlled_car_tells_the_driver_what_ran():
    """Manual driving in the window: the driver's memory moves by the manual command."""
    from core.controls import Command
    from sim.car import ManualCommand
    from sim.track import load_track
    race = Race(load_track("oval"), control=lambda result: ManualCommand(55.0, -10.0))
    race.step()
    assert race.driver._ran == Command(55.0, -10.0)      # taken by the next step
