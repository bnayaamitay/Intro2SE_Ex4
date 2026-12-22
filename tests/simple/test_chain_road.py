"""The synthetic road drawn along a center chain (tests/synth.py), which can turn 90 degrees
or come back in a U-turn."""

import numpy as np
import pytest

from driver.birdseye import BirdsEye
from driver.params import Params
from driver.simple.params import SimpleParams
from driver.simple.points import DASH, LEFT, RIGHT, find_points
from tests.synth import corner_chain, make_bev_chain, straight_chain

P = Params()
SP = SimpleParams()
BE = BirdsEye(P, P.calibration("car"))


def test_a_straight_chain_road_gives_both_edges_and_dashes():
    bev = make_bev_chain(P, straight_chain(), width_cm=12.0)
    pts = find_points(bev, np.ones(bev.shape[:2], bool), P, SP, BE, None)
    for kind, lateral in ((LEFT, -6.0), (RIGHT, 6.0), (DASH, 0.0)):
        xs = pts.xy[pts.kind == kind, 0]
        assert len(xs) > 5, kind
        assert np.median(xs) == pytest.approx(lateral, abs=0.5), kind


@pytest.mark.parametrize("side", [1, -1])
def test_a_corner_chain_turns_the_given_way(side):
    chain = corner_chain(radius_cm=8.0, angle_deg=90.0, side=side, start_cm=15.0)
    assert np.all(np.hypot(*np.diff(chain, axis=0).T) <= 0.51)
    end_dir = chain[-1] - chain[-5]
    assert np.sign(end_dir[0]) == side and abs(end_dir[1]) < 1e-6
    u = corner_chain(radius_cm=9.0, angle_deg=180.0, side=1, start_cm=15.0)
    assert (u[-1] - u[-5])[1] < 0                        # a U-turn comes back toward the car
