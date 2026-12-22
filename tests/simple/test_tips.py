"""A U-turn seen from its island's tip: the tips among the points, and their memory (#50)."""

import dataclasses

import cv2
import numpy as np
import pytest

from driver.birdseye import BirdsEye
from driver.params import Params
from driver.simple.params import SimpleParams
from driver.simple.path import cm_to_bev
from driver.simple.points import find_points
from tests.synth import STYLES, corner_chain, make_bev_chain, straight_chain

P = dataclasses.replace(Params(), uturn_cue=True)
SP = SimpleParams()
BE = BirdsEye(P, P.calibration("car"))
ISLAND_CM = 6.0                     # the real mat's islands (2026-12-15)


def _uturn(side, start_cm):
    """A straight, then 180 degrees around an island ISLAND_CM wide: the center line's radius is
    half the island plus half the road (12 cm)."""
    return corner_chain(ISLAND_CM / 2 + 6.0, 180.0, side, start_cm, after_cm=40.0)


def _tips(bev, params=P, valid=None):
    valid = np.ones(bev.shape[:2], bool) if valid is None else valid
    return find_points(bev, valid, params, SP, BE, None).tips


@pytest.mark.parametrize("side", [1, -1])
def test_a_u_turn_ahead_shows_its_islands_tip(side):
    tips = _tips(make_bev_chain(P, _uturn(side, 20.0)))
    assert len(tips) == 1
    assert tips[0].side == side
    # the island's tip: its apex half an island beyond where the turn starts, at the arc's center
    assert tips[0].apex[0] == pytest.approx(side * (ISLAND_CM / 2 + 6.0), abs=1.0)
    assert tips[0].apex[1] == pytest.approx(20.0 + ISLAND_CM / 2, abs=1.0)


def test_a_close_tip_cut_by_the_view_is_still_seen():
    # run 204554, 43.1 s: the tip only ~7 x 6 cm in view, too short to be an edge line
    tips = _tips(make_bev_chain(P, _uturn(1, 11.0)), valid=BE.valid.copy())
    assert [t.side for t in tips] == [1]


def test_a_ring_beside_the_road_is_no_tip():
    # the road sign drawn on the real mat, beyond the outer line (run 204554): a closed ring
    bev = make_bev_chain(P, straight_chain())
    center = tuple(int(round(v)) for v in cm_to_bev(BE, np.array([[-10.0, 20.0]]))[0])
    cv2.circle(bev, center, int(round(2.5 * BE.px_per_cm)), STYLES["white"][1], int(round(0.8 * BE.px_per_cm)))
    assert _tips(bev) == ()


@pytest.mark.parametrize("chain", [straight_chain(), corner_chain(15.0, 90.0, 1, 15.0)],
                         ids=["straight", "corner"])
def test_a_straight_road_or_a_corner_has_no_tip(chain):
    assert _tips(make_bev_chain(P, chain)) == ()


def test_a_u_that_opens_away_from_the_car_is_no_tip():
    # an island's legs running on ahead from a bend near the car: no road goes around it ahead
    a = np.linspace(np.pi, 2 * np.pi, 30)
    bend = np.stack([9.0 + 3.0 * np.cos(a), 12.0 + 3.0 * np.sin(a)], axis=1)
    legs = np.vstack([[[6.0, 25.0]], bend, [[12.0, 25.0]]])
    bev = make_bev_chain(P, straight_chain(-4.0), dashes=False)
    px = np.round(cm_to_bev(BE, legs)).astype(np.int32)
    cv2.polylines(bev, [px], False, STYLES["white"][1], int(round(0.6 * BE.px_per_cm)))
    assert _tips(bev) == ()


def test_a_far_tip_is_not_trusted():
    # beyond 30 cm the far lines blur and merge into loops (isolated frames in the recordings)
    assert _tips(make_bev_chain(P, _uturn(1, 31.0))) == ()


def test_no_tips_with_the_switch_off():
    assert _tips(make_bev_chain(P, _uturn(1, 20.0)), params=Params()) == ()
