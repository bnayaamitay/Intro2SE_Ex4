"""Choosing the driver: --driver classic (the old one, the default) or simple."""

import csv

import cv2
import pytest

import drive
from core.controls import Command
from driver.choose import DRIVER_NAMES, make_driver
from driver.driver import Driver
from driver.params import Params
from driver.simple.driver import SimpleDriver
from tests.simple.test_simple_driver import BLANK, frame


def test_make_driver_by_name():
    assert DRIVER_NAMES == ("classic", "simple")
    assert isinstance(make_driver("classic", Params()), Driver)
    assert isinstance(make_driver("simple", Params(), "car"), SimpleDriver)


def test_unknown_driver_is_an_error():
    with pytest.raises(ValueError) as err:
        make_driver("fast", Params())
    assert "classic" in str(err.value) and "simple" in str(err.value)


def test_race_uses_the_chosen_driver():
    from sim.race import Race
    from sim.track import load_track
    assert isinstance(Race(load_track("real_mat"), driver="simple").driver, SimpleDriver)
    assert isinstance(Race(load_track("real_mat")).driver, Driver)


def test_sessions_pass_the_driver_on():
    from sim.session import Session
    assert isinstance(Session("real_mat", driver="simple").race.driver, SimpleDriver)


def test_scenario_runs_the_chosen_driver():
    from sim.scenarios import Scenario, run_scenario
    s = run_scenario(Params(), Scenario("real_mat", 0, {}), race_seconds=1.0, driver="simple")
    assert s.progress >= 0.0


def _video(path, n=3):
    img = frame()
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 20, (640, 360))
    for _ in range(n):
        w.write(img)
    w.release()


def _commands(path, n=3):
    with open(path, "w", newline="") as f:
        out = csv.writer(f)
        out.writerow(["time", "frame", "wheel", "speed", "center_offset"])
        for i in range(n):
            out.writerow([i / 20, i, 60.0, 40.0, 0.0])


def test_drive_cli_accepts_driver(tmp_path):
    _video(tmp_path / "clip.mp4")
    assert drive.main(["--video", str(tmp_path / "clip.mp4"), "--driver", "simple", "--camera", "car",
                       "--out-dir", str(tmp_path / "out")]) == 0
    assert (tmp_path / "out" / "clip_overlay.mp4").exists()


def test_drive_cli_replays_recorded_commands(tmp_path):
    _video(tmp_path / "clip.mp4")
    _commands(tmp_path / "rec.csv")
    assert drive.main(["--video", str(tmp_path / "clip.mp4"), "--driver", "simple", "--camera", "car",
                       "--commands", str(tmp_path / "rec.csv"), "--out-dir", str(tmp_path / "out")]) == 0


def test_commands_need_the_simple_driver(tmp_path):
    _video(tmp_path / "clip.mp4")
    _commands(tmp_path / "rec.csv")
    assert drive.main(["--video", str(tmp_path / "clip.mp4"), "--commands", str(tmp_path / "rec.csv"),
                       "--out-dir", str(tmp_path / "out")]) == 2


def test_ran_moves_the_memory_by_the_given_command():
    """A replay tells the driver the command that really moved the car since the last frame."""
    p = Params()
    road, blank = frame(), BLANK
    far = []
    for cmd in (Command(50, 0), Command(50, 60)):
        d = SimpleDriver(p, "car")
        for i in range(5):
            d.step(road, i * 0.05)
        d.ran(cmd)
        r = d.step(blank, 0.25 + 0.2)
        far.append(r.road_bev.left[:, 1].min() if len(r.road_bev.left) else None)   # the far end's row
    assert far[0] is not None and far[1] is not None
    assert far[1] > far[0] + 3 * p.bev_px_per_cm            # moved toward the car by > 3 cm
