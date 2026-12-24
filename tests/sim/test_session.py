import csv

import cv2
import pytest

from core.controls import Command
from sim.car import ManualCommand
from sim.params import SimParams
from sim.session import MENU_ITEMS, Action, Held, ManualControl, Session, track_after


def test_speed_rises_while_held_and_stays_when_released():
    m = ManualControl(SimParams())
    for _ in range(10):
        m.update(Held(faster=True))
    assert m.update(Held()).speed == pytest.approx(20.0)


def test_slower_goes_into_reverse_down_to_the_limit():
    m = ManualControl(SimParams(reverse_max_pct=30.0))
    for _ in range(100):
        cmd = m.update(Held(slower=True))
    assert cmd.speed == pytest.approx(-30.0)


def test_faster_stops_at_full_speed():
    m = ManualControl(SimParams())
    for _ in range(100):
        cmd = m.update(Held(faster=True))
    assert cmd.speed == pytest.approx(100.0)


def test_wheel_turns_while_held_and_returns_to_straight():
    m = ManualControl(SimParams())
    for _ in range(5):
        cmd = m.update(Held(right=True))
    assert cmd.wheel == pytest.approx(70.0)
    for _ in range(4):
        cmd = m.update(Held())
    assert cmd.wheel == pytest.approx(54.0)
    for _ in range(3):
        cmd = m.update(Held())
    assert cmd.wheel == pytest.approx(50.0)


def test_wheel_stays_inside_0_to_100():
    m = ManualControl(SimParams())
    for _ in range(30):
        cmd = m.update(Held(left=True))
    assert cmd.wheel == pytest.approx(0.0)


def test_manual_starts_from_the_driver_command():
    m = ManualControl(SimParams())
    m.start_from(Command(70, 25))
    cmd = m.update(Held())
    assert (cmd.wheel, cmd.speed) == (pytest.approx(66.0), pytest.approx(25.0))


def test_stop_keeps_the_wheel():
    m = ManualControl(SimParams())
    m.start_from(Command(70, 25))
    m.stop()
    assert (m.wheel, m.speed) == (70.0, 0.0)


@pytest.mark.parametrize("name, nxt", [("dark_mat", "white_board"), ("white_board", "long:1"),
                                       ("long:3", "long:4"), ("random:1", "random:2"),
                                       ("random:9", "random:10"), ("oval", "long:1")])
def test_track_order(name, nxt):
    assert track_after(name) == nxt


# --- the session -------------------------------------------------------------------

FAST = SimParams(effects=False, race_seconds=2.0)


def session(**kw):
    return Session(sim=kw.pop("sim", FAST), **kw)


def ticks(s, n, held=None):
    for _ in range(n):
        s.tick(held or Held())


def test_auto_drives_with_the_driver_command():
    s = session()
    ticks(s, 10)
    assert s.mode == "auto" and s.wanted == s.last.result.command


def test_manual_takes_over_from_the_driver():
    s = session()
    ticks(s, 10)
    driver_wheel = s.last.result.command.wheel
    s.handle(Action.TOGGLE_MODE)
    s.tick(Held(right=True))
    assert s.mode == "manual" and isinstance(s.wanted, ManualCommand)
    assert s.wanted.wheel == pytest.approx(min(100.0, driver_wheel + 4.0))


def test_pause_and_menu_stop_the_race():
    s = session()
    ticks(s, 3)
    s.handle(Action.TOGGLE_PAUSE)
    assert s.tick(Held()) is None and s.race.index == 3
    s.handle(Action.TOGGLE_PAUSE)
    s.handle(Action.TOGGLE_MENU)
    assert s.tick(Held()) is None and s.race.index == 3


def test_keys_do_nothing_while_the_menu_is_open(tmp_path):
    s = session(out_dir=str(tmp_path))
    ticks(s, 2)
    race = s.race
    s.handle(Action.TOGGLE_MENU)
    for a in (Action.TOGGLE_MODE, Action.RESTART, Action.NEXT_TRACK, Action.TOGGLE_RECORD, Action.TOGGLE_PAUSE):
        s.handle(a)
    assert (s.mode, s.track_name, s.race, s.recording, s.paused) == ("auto", "dark_mat", race, False, False)
    assert s.menu_open


def test_menu_navigation_wraps_and_selects():
    s = session()
    s.handle(Action.TOGGLE_MENU)
    s.handle(Action.MENU_UP)
    assert MENU_ITEMS[s.menu_index] == "Quit"
    s.handle(Action.MENU_DOWN)
    assert s.menu_index == 0
    s.handle(Action.MENU_DOWN)
    s.handle(Action.MENU_DOWN)
    assert MENU_ITEMS[s.menu_index] == "Tracks"
    s.handle(Action.MENU_SELECT)
    assert s.want_tracks and not s.menu_open


def test_tracks_stops_the_race_and_ends_a_recording(tmp_path):
    s = session(out_dir=str(tmp_path), record=True)
    ticks(s, 2)
    s.handle(Action.TRACKS)
    assert s.want_tracks and not s.recording
    assert s.tick(Held()) is None and s.race.index == 2


def test_resume_closes_the_menu():
    s = session()
    s.handle(Action.TOGGLE_MENU)
    s.handle(Action.MENU_SELECT)                # Resume is the first item
    assert not s.menu_open and s.tick(Held()) is not None


def test_restart_and_next_track_start_running():
    s = session()
    s.handle(Action.TOGGLE_MODE)
    ticks(s, 3)
    s.handle(Action.TOGGLE_PAUSE)
    s.handle(Action.RESTART)
    assert not s.paused and s.race.index == 0 and s.mode == "manual" and s.track_name == "dark_mat"
    ticks(s, 60)
    assert s.race_over
    s.handle(Action.NEXT_TRACK)
    assert s.track_name == "white_board" and not s.race_over and s.tick(Held()) is not None


def test_a_settings_file_is_read_once(tmp_path):
    path = tmp_path / "sim.json"
    path.write_text('{"effects": false, "race_seconds": 2.0}', encoding="utf-8")
    s = Session("oval", str(path))
    path.write_text('{"effects": false,', encoding="utf-8")      # half an edit, while the window is open
    s.handle(Action.RESTART)
    s.handle(Action.NEXT_TRACK)
    assert s.sim.race_seconds == 2.0 and not s.sim.effects


def test_pause_ignored_in_menu_and_after_the_race():
    s = session()
    s.handle(Action.TOGGLE_MENU)
    s.handle(Action.TOGGLE_PAUSE)
    s.handle(Action.TOGGLE_MENU)
    assert not s.paused
    ticks(s, 60)
    s.handle(Action.TOGGLE_PAUSE)
    assert not s.paused


def test_race_over_stops_ticking():
    s = session()
    ticks(s, 60)
    assert s.race_over and s.tick(Held()) is None and s.clock == pytest.approx(2.0)


def test_off_track_in_manual_counts_an_exit_and_puts_back_after_5_s():
    s = session(sim=SimParams(effects=False, race_seconds=20.0))
    s.handle(Action.TOGGLE_MODE)
    s.manual.speed = 100.0                                        # 50 cm/s on the measured car
    for _ in range(150):
        s.tick(Held(right=True))
        if s.last.off_track:
            break
    assert s.last.off_track and s.exits == 1 and 0 < s.seconds_to_put_back <= 5.0
    assert s.manual.speed > 0                                     # still yours to drive back
    while s.seconds_to_put_back is not None:
        s.tick(Held())                                            # straight on, away from the road
                                                                  # (at full lock it would circle back)
    assert s.last.put_back and s.manual.speed == 0.0 and s.exits == 1
    assert s.score == pytest.approx(s.race.result().score)


def test_recording_writes_closed_files_with_the_manual_speed(tmp_path):
    s = session(out_dir=str(tmp_path))
    s.handle(Action.TOGGLE_MODE)
    ticks(s, 3, Held(slower=True))
    s.handle(Action.TOGGLE_RECORD)
    ticks(s, 5, Held(slower=True))
    s.handle(Action.QUIT)
    assert s.quit and not s.recording
    names = sorted(p.name for p in tmp_path.iterdir())
    assert len(names) == 3 and any(n.endswith("_original.mp4") for n in names)
    rows = list(csv.DictReader(open(next(tmp_path.glob("*.csv")), encoding="utf-8")))
    assert len(rows) == 5 and float(rows[-1]["speed"]) < 0
    cap = cv2.VideoCapture(str(next(tmp_path.glob("*_overlay.mp4"))))
    assert int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) == 5


def test_close_stops_recording(tmp_path):
    s = session(out_dir=str(tmp_path), record=True)
    ticks(s, 3)
    s.close()
    rows = list(csv.DictReader(open(next(tmp_path.glob("*.csv")), encoding="utf-8")))
    assert len(rows) == 3 and not s.recording


def test_trail_follows_the_car():
    s = session()
    ticks(s, 5)
    assert len(s.trail) == 5 and s.trail[-1] == (s.last.state.x, s.last.state.y)


def test_menu_keys_do_nothing_while_the_menu_is_closed():
    s = session()
    race = s.race
    for a in (Action.MENU_UP, Action.MENU_SELECT, Action.MENU_DOWN, Action.MENU_SELECT):
        s.handle(a)
    assert not s.quit and s.race is race and s.track_name == "dark_mat" and not s.menu_open


def test_resume_after_pause_runs_the_race():
    s = session()
    s.handle(Action.TOGGLE_PAUSE)
    s.handle(Action.TOGGLE_MENU)
    s.handle(Action.MENU_SELECT)                # Resume
    assert not s.paused and s.tick(Held()) is not None


def test_a_new_recording_never_overwrites_the_last_one(tmp_path):
    s = session(out_dir=str(tmp_path), record=True)
    ticks(s, 2)
    s.handle(Action.RESTART)                    # stops the recording
    s.handle(Action.TOGGLE_RECORD)              # a new one, within the same second
    ticks(s, 3)
    s.close()
    csvs = sorted(tmp_path.glob("*.csv"))
    rows = sorted(len(list(csv.DictReader(open(p, encoding="utf-8")))) for p in csvs)
    assert len(csvs) == 2 and rows == [2, 3]


def test_emergency_stop_switches_to_manual_at_rest():
    s = Session(sim=SimParams(effects=False))
    for _ in range(20):
        s.tick(Held())
    s.handle(Action.EMERGENCY_STOP)
    assert s.mode == "manual" and s.manual.speed == 0 and s.manual.wheel == 50


def test_session_tells_the_window_its_kind():
    s = Session(sim=SimParams())
    assert s.has_track and s.fps == SimParams().fps and s.menu_items == MENU_ITEMS


def test_recording_name_is_ascii_for_a_hebrew_title(tmp_path):
    from sim import library
    from sim.track import load_track
    path = library.save(load_track("oval"), "מסלול שלי", tmp_path / "tracks")
    s = session(track=str(path), out_dir=str(tmp_path / "out"), record=True)
    ticks(s, 3)
    s.close()
    names = [p.name for p in (tmp_path / "out").iterdir()]
    assert len(names) == 3 and all(n.isascii() for n in names)


def test_restart_on_a_saved_track_whose_file_was_deleted_keeps_racing(tmp_path):
    from sim import library
    from sim.track import load_track
    path = library.save(load_track("oval"), "Mine", tmp_path)
    s = session(track=str(path))
    ticks(s, 3)
    library.delete(path)
    s.handle(Action.RESTART)
    assert s.race.index == 0 and s.tick(Held()) is not None


def test_switching_to_auto_does_not_replay_what_the_driver_wanted_in_manual():
    s = session(sim=SimParams(effects=False, race_seconds=30.0))
    s.handle(Action.TOGGLE_MODE)
    s.manual.speed = 12.1                              # 25 cm/s; the measured car is slow at full lock
    for k in range(200):
        s.tick(Held(right=True) if k > 40 else Held())
        if s.race.driver.controller.rewinding:
            break
    assert s.race.driver.controller.rewinding          # the driver alone thinks it is lost
    s.handle(Action.TOGGLE_MODE)
    speeds = [s.tick(Held()).result.command.speed for _ in range(5)]
    assert all(v >= 0 for v in speeds), speeds


def test_taking_over_from_a_backing_up_driver_keeps_the_reverse_limit():
    m = ManualControl(SimParams(reverse_max_pct=0.0))     # the real car's manual control
    m.start_from(Command(60, -25))
    assert m.update(Held()).speed == 0.0
    m = ManualControl(SimParams())
    m.start_from(Command(60, -25))
    assert m.update(Held()).speed == -25.0


# --- B: bump the car -------------------------------------------------------------------

import math


def test_push_action_turns_the_car():
    s = session()
    ticks(s, 5)
    turns = []
    for _ in range(6):
        before = s.race.car.state.heading
        s.handle(Action.PUSH)
        turns.append(math.degrees(s.race.car.state.heading - before))
    assert all(40 <= abs(a) <= 120 for a in turns)
    assert any(a > 0 for a in turns) and any(a < 0 for a in turns)      # both ways


def test_push_is_ignored_when_paused():
    s = session()
    ticks(s, 5)
    s.handle(Action.TOGGLE_PAUSE)
    before = s.race.car.state.heading
    s.handle(Action.PUSH)
    assert s.race.car.state.heading == before
