import numpy as np, pytest
from driver.params import Params
from driver.lane import LaneFinder, Confidence
from tests.synth import make_bev

P = Params()
V = np.ones((400, 320), bool)

def f():
    return LaneFinder(P, 4.0, P.bev_near_cm)

def test_center_moves_smoothly_not_in_one_frame():
    lf = f()
    for _ in range(5): lf.find(make_bev(P), V)
    est = lf.find(make_bev(P, center_cm=lambda c: 4.0), V)       # small real shift
    full = 4.0 * 4.0 / 160
    assert 0.2 * full < est.center_offset < 0.8 * full          # blended, not jumped

def test_sharp_jump_is_not_followed_and_lowers_confidence():
    # The tracker itself rejects big jumps; to reach the jump check we lower its
    # limit so that a 3 cm shift (which tracking does follow) counts as "sharp".
    from dataclasses import replace
    q = replace(P, max_jump_frac=0.05)
    lf = LaneFinder(q, 4.0, q.bev_near_cm)
    for _ in range(5): lf.find(make_bev(q), V)
    est = lf.find(make_bev(q, center_cm=lambda c: 3.0), V)
    assert est.center_offset == pytest.approx(0.0, abs=0.02)      # previous curve kept
    assert est.confidence == Confidence.DASHES                     # lowered by one


def test_big_jump_is_not_followed():
    lf = f()
    for _ in range(5): lf.find(make_bev(P), V)
    est = lf.find(make_bev(P, center_cm=lambda c: 20.0), V)
    assert est.center_offset is None or abs(est.center_offset) < 0.05


def test_road_found_again_after_lost_even_off_center():
    lf = f()
    for _ in range(5): lf.find(make_bev(P), V)
    lf.find(np.zeros((400, 320, 3), np.uint8), V)                  # lost
    est = lf.find(make_bev(P, center_cm=lambda c: -6.0), V)        # car drifted
    assert est.confidence == Confidence.BOTH_EDGES
    assert est.center_offset == pytest.approx(-6.0 * 4.0 / 160, abs=0.03)


def test_no_stale_blend_after_lost():
    lf = f()
    for _ in range(5): lf.find(make_bev(P), V)
    lf.find(np.zeros((400, 320, 3), np.uint8), V)
    est = lf.find(make_bev(P, center_cm=lambda c: 4.0), V)
    assert est.center_offset == pytest.approx(4.0 * 4.0 / 160, abs=0.03)

