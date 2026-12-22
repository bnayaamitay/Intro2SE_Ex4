"""A U-turn seen from its island's tip, in the classic driver (#50): the lane names it, the
overlay shows it, and the controller moves out for it."""
import dataclasses

import numpy as np
import pytest

from driver.birdseye import BirdsEye
from driver.driver import Driver
from driver.overlay import TIP_RING, draw_center
from driver.params import Params
from tests.synth import STYLES, corner_chain, make_bev_chain, render_frame

P = dataclasses.replace(Params(), along_path=True, uturn_cue=True)
BE = BirdsEye(P, P.calibration("car"))
DT = 0.05


def frame(chain):
    img = render_frame(make_bev_chain(P, chain), BE)
    img[(img == 150).all(axis=2)] = STYLES["white"][0]        # the sheet goes on past the view
    return img


def drive(d, img, n=4, t0=0.0):
    r = None
    for i in range(n):
        r = d.step(img, t0 + i * DT)
    return r


def uturn(side, start_cm=20.0):
    """180 degrees around an island 6 cm wide (the real mat's), on a 12 cm road."""
    return corner_chain(9.0, 180.0, side, start_cm, after_cm=40.0)


@pytest.mark.parametrize("side", [1, -1])
def test_the_lane_names_a_u_turn_ahead(side):
    r = drive(Driver(P, "car"), frame(uturn(side)))
    assert r.lane.uturn_side == side
    assert r.lane.uturn_cm == pytest.approx(23.0, abs=2.0)      # the island's apex


def test_without_the_switch_the_lane_names_none():
    r = drive(Driver(dataclasses.replace(P, uturn_cue=False), "car"), frame(uturn(1)))
    assert r.lane.uturn_side == 0 and r.lane.uturn_cm is None and r.uturn_image is None


def test_the_overlay_shows_the_tip():
    img = frame(uturn(1))
    r = drive(Driver(P, "car"), img)
    assert r.uturn_image is not None
    ring = (draw_center(img, r) == TIP_RING).all(axis=2)
    assert ring.any()
    assert not (draw_center(img, dataclasses.replace(r, uturn_image=None)) == TIP_RING).all(axis=2).any()


def test_the_tip_goes_once_the_car_turns_to_its_side():
    d = Driver(P, "car")
    img = frame(uturn(1))
    drive(d, img)
    assert d.path_finder.tips.active() is not None
    d.controller.corner_since, d.controller.corner_side = 0.0, 1    # the U-turn's full lock runs
    d.step(img, 4 * DT)
    assert d.path_finder.tips.active() is None
