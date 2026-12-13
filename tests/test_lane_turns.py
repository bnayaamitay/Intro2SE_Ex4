import math, numpy as np, pytest
from tests.traced_world import traced_params as Params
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
    est = find(finder_with_width(), make_bev(P, style="white", center_cm=right_turn(R), edges=("left",), edge_until_cm=27.0, dashes=False))
    assert est.confidence == Confidence.ONE_EDGE
    h = round(P.bev_length_cm * PPC)
    row = h - (25.0 - P.bev_near_cm) * PPC                         # 25 cm ahead of the camera
    xs, rows = est.center_bev[:, 0], est.center_bev[:, 1]
    x_cm = (np.interp(row, rows[::-1], xs[::-1]) - P.bev_width_cm * PPC / 2) / PPC
    assert x_cm == pytest.approx(right_turn(R)(25.0), abs=1.0)     # on the true center curve

def test_straight_one_edge_is_unchanged():
    est = find(finder_with_width(), make_bev(P, style="white", edges=("left",), dashes=False))
    assert est.center_offset == pytest.approx(0.0, abs=0.04)

def test_target_is_at_the_lookahead_distance_on_the_curve():
    R = 20.0
    est = find(finder_with_width(), make_bev(P, style="white", center_cm=right_turn(R), edges=("left",), edge_until_cm=27.0, dashes=False))
    assert math.hypot(*est.target_cm) == pytest.approx(P.steer_lookahead_cm, abs=1.0)

def test_short_curve_targets_its_farthest_point():
    far = Params(steer_lookahead_cm=45.0)                     # farther than the visible road
    lf = LaneFinder(far, PPC, far.bev_near_cm)
    lf.width_px = 30.0 * PPC
    est = find(lf, make_bev(far, style="white", edges=("left", "right"), edge_until_cm=32.0, dashes=False))
    assert est.target_cm is not None and math.hypot(*est.target_cm) <= 33.0
