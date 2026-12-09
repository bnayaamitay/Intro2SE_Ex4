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
    assert not res.off_track and math.isfinite(sum(res.confidence_shares.values()))

def test_straight_wheel_leaves_the_oval_and_headless_race_ends():
    r = Race(oval_track(), QUIET, control=lambda res: Command(50, 60))
    res = r.run()
    assert res.off_track and res.off_track_time < 10 and res.frames < 250

def test_marshal_mode_puts_the_car_back_and_counts():
    r = Race(oval_track(), QUIET, mode="marshal", control=lambda res: Command(50, 60))
    for _ in range(25 * 15): r.step()
    res = r.result()
    assert res.off_track_count >= 2 and not r.finished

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
