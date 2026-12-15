"""Dashes first: where the dashed center line and one edge are seen in the same rows, the
dashes' distance from that edge replaces half the road width in the rows that have only
the edge, so the center line goes through the dashes and on along the edge."""

import numpy as np, pytest
from tests.traced_world import traced_params as Params
from driver.lane import LaneFinder, Confidence
from tests.synth import make_bev

W_PX, PPC = 320, 4.0


def offset_for(center_cm):
    return center_cm * PPC / (W_PX / 2)


def run(p, img, learn=True):
    f = LaneFinder(p, PPC, p.bev_near_cm)
    valid = np.ones(img.shape[:2], bool)
    if learn:
        for _ in range(5):                                  # learn the road width first
            f.find(make_bev(p), valid)
    for _ in range(3):
        est = f.find(img, valid)
    return est


def off_center_dashes(p, gap_cm=5.0):
    """Only the right edge in view; the dashes are drawn 4 cm left of the road's middle
    (a hand-drawn line)."""
    return make_bev(p, edges=("right",), dash_offset_cm=-4.0, dash_len_cm=4.0, dash_gap_cm=gap_cm)


def test_center_follows_the_dashes_not_the_edge_guess():
    est = run(Params(dash_first_rows=3), off_center_dashes(Params()))
    assert est.center_offset == pytest.approx(offset_for(-4.0), abs=0.02)


def test_off_by_default_mixes_both():
    est = run(Params(), off_center_dashes(Params()))
    assert est.center_offset > offset_for(-4.0) + 0.02         # pulled toward the edge guess


def test_one_edge_without_dashes_still_found():
    p = Params(dash_first_rows=3)
    est = run(p, make_bev(p, edges=("right",), dashes=False))
    assert est.confidence == Confidence.ONE_EDGE
    assert est.center_offset == pytest.approx(0.0, abs=0.05)


def test_dashes_only_far_away_keep_the_edge_rows():
    """Dashes seen only beyond the near window: the near rows from the edge stay, so
    the lane is not lost."""
    p = Params(dash_first_rows=3)
    img = make_bev(p, edges=("right",), dashes=False)
    far = make_bev(p, edges=("right",), dash_offset_cm=-4.0)
    row = int(img.shape[0] - (p.near_window_cm + 10.0 - p.bev_near_cm) * PPC)
    img[:row] = far[:row]                                    # dashes only from ~35 cm on
    est = run(p, img)
    assert est.confidence != Confidence.LOST


def test_a_single_dash_moves_the_whole_line_and_keeps_the_lane():
    """One short dash in view (as on the real mat): the lane is not lost, and the rows
    beyond it follow the edge at the dash's distance."""
    p = Params(dash_first_rows=3)
    est = run(p, make_bev(p, edges=("right",), dash_offset_cm=-4.0, dash_len_cm=6.0, dash_gap_cm=60.0))
    assert est.confidence != Confidence.LOST
    assert est.center_offset == pytest.approx(offset_for(-4.0), abs=0.02)


def test_both_edges_in_view_the_center_follows_the_dashes():
    """Both edges and a hand-drawn dashed line 3 cm off the middle: the center goes
    through the dashes, as in the rows with one edge."""
    p = Params(dash_first_rows=3)
    est = run(p, make_bev(p, dash_offset_cm=-3.0))
    assert est.confidence == Confidence.BOTH_EDGES
    assert est.center_offset == pytest.approx(offset_for(-3.0), abs=0.02)


def test_both_edges_without_dashes_keep_the_middle():
    p = Params(dash_first_rows=3)
    est = run(p, make_bev(p, dashes=False))
    assert est.center_offset == pytest.approx(0.0, abs=0.02)


def test_both_edges_with_the_switch_off_keep_the_middle():
    est = run(Params(), make_bev(Params(), dash_offset_cm=-3.0))
    assert est.center_offset == pytest.approx(0.0, abs=0.02)
