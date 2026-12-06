import math, numpy as np, pytest
from driver.params import Params
from driver.lane import LaneFinder, Confidence
from tests.synth import make_bev

P = Params()
PPC = 4.0

def right_turn(R):                 # center curving right, starting 8 cm ahead
    return lambda f: R - math.sqrt(max(R * R - (f - 8) ** 2, 0.0))

def finder_with_width(w_cm=30.0):
    lf = LaneFinder(P, PPC, P.bev_near_cm)
    lf.width_px = w_cm * PPC
    return lf

def find(lf, img, times=3):
    valid = np.ones(img.shape[:2], bool)
    for _ in range(times):
        est = lf.find(img, valid)
    return est

def test_outer_edge_only_gives_a_center_on_the_true_curve():
    R = 20.0
    est = find(finder_with_width(), make_bev(P, style="white", center_cm=right_turn(R), edges=("left",), dashes=False))
    assert est.confidence == Confidence.ONE_EDGE
    x, f = est.target_cm
    assert x == pytest.approx(right_turn(R)(f), abs=1.0)             # on the true center curve

def test_straight_one_edge_is_unchanged():
    est = find(finder_with_width(), make_bev(P, style="white", edges=("left",), dashes=False))
    assert est.center_offset == pytest.approx(0.0, abs=0.04)
