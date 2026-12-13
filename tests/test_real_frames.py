"""Regression tests on two real frames from the course videos (640x360 JPGs)."""

import pathlib
import cv2
import numpy as np
import pytest

from driver.driver import Driver
from driver.lane import Confidence
from driver.params import Params

DATA = pathlib.Path(__file__).parent / "data"


def run(name, camera, n=8):
    # imdecode instead of imread: OpenCV cannot open non-ASCII paths on Windows
    frame = cv2.imdecode(np.fromfile(str(DATA / name), np.uint8), cv2.IMREAD_COLOR)
    d = Driver(Params(), camera)
    r = None
    for i in range(n):
        r = d.step(frame, i / 25)
    return r


def test_dark_mat_straight_with_chevrons_in_front():
    # Straight road, chevrons right in front of the car, edges only visible further ahead.
    r = run("mat_straight_chevrons.jpg", "dark_mat")
    assert r.confidence >= Confidence.DASHES
    assert r.lane.road_width_cm == pytest.approx(15, abs=3)      # about 15-16 cm (camera 3 cm high)
    assert abs(r.center_offset) < 0.1


def test_white_board_straight():
    r = run("board_straight.jpg", "white_board")
    assert r.confidence >= Confidence.DASHES
    assert r.lane.road_width_cm == pytest.approx(8.5, abs=2)     # about 9 cm (camera 3 cm high)
    assert abs(r.center_offset) < 0.1
