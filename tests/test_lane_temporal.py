import numpy as np, pytest
from tests.traced_world import traced_params as Params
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



def test_lane_that_really_moved_is_followed_after_a_few_frames():
    # Review finding: a rejected jump froze the curve until the next LOST frame.
    from dataclasses import replace
    q = replace(P, max_jump_frac=0.05)
    lf = LaneFinder(q, 4.0, q.bev_near_cm)
    for _ in range(5): lf.find(make_bev(q), V)
    moved = make_bev(q, center_cm=lambda c: 3.0)
    offsets = [lf.find(moved, V).center_offset for _ in range(12)]
    assert offsets[0] == pytest.approx(0.0, abs=0.02)              # first frame: not followed
    assert offsets[-1] == pytest.approx(3.0 * 4.0 / 160, abs=0.02)  # later: followed


def test_one_odd_width_does_not_change_the_road_width():
    lf = f()
    for _ in range(5): lf.find(make_bev(P), V)                     # learns ~30 cm
    lf.find(make_bev(P, width_cm=60.0, dash_len_cm=12.0), V)        # one odd frame
    assert lf.width_px / 4.0 == pytest.approx(28.5, rel=0.1)


def test_road_width_follows_a_change_that_lasts():
    lf = f()
    for _ in range(5): lf.find(make_bev(P), V)
    for _ in range(40): lf.find(make_bev(P, width_cm=50.0, dash_len_cm=10.0), V)
    assert lf.width_px / 4.0 == pytest.approx(48.5, rel=0.1)


def test_road_width_follows_a_narrowing_that_lasts():
    lf = f()
    for _ in range(5): lf.find(make_bev(P, width_cm=50.0, dash_len_cm=10.0), V)
    for _ in range(40): est = lf.find(make_bev(P), V)               # 30 cm, a much narrower road
    assert lf.width_px / 4.0 == pytest.approx(28.5, rel=0.1)
    assert est.confidence == Confidence.BOTH_EDGES
