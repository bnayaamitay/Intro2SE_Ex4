"""Which side of a single line is the road: the road's color decides (issue #50). On the real mat
a car at the mat's border sees one black line with the pink road on one side and the gray floor
on the other; by its place in the view alone the line was taken for the wrong edge, and the
center went onto the floor (2026-12-22 run 120538)."""
import numpy as np
import pytest

from driver.lane import Confidence, LaneFinder
from tests.traced_world import traced_params

PPC = 4.0
PINK, FLOOR, LINE = (132, 92, 154), (119, 128, 134), (20, 20, 20)


def finder(**kw):
    p = traced_params(one_edge_color_side=True, **kw)
    return LaneFinder(p, PPC, p.bev_near_cm), p


def blank(p, color):
    h, w = int(p.bev_length_cm * PPC), int(p.bev_width_cm * PPC)
    img = np.zeros((h, w, 3), np.uint8)
    img[:] = color
    return img


def two_edges(p, center_px, width_px=120):
    """The pink road between two black edge lines, on the floor."""
    img = blank(p, FLOOR)
    l, r = int(center_px - width_px / 2), int(center_px + width_px / 2)
    img[:, l:r] = PINK
    img[:, l - 4:l] = LINE
    img[:, r:r + 4] = LINE
    return img


def one_line(p, line_px, road_left: bool):
    """One black line; the pink road on one side of it, the floor on the other."""
    img = blank(p, FLOOR)
    if road_left:
        img[:, :line_px] = PINK
    else:
        img[:, line_px + 4:] = PINK
    img[:, line_px:line_px + 4] = LINE
    return img


def run(f, img, n=1):
    valid = np.ones(img.shape[:2], bool)
    est = None
    for _ in range(n):
        est = f.find(img, valid)
    return est


def learn(f, p, center_px):
    """Both edges for a few frames (the road color is learned), then a frame with no line at
    all (deep in a turn): the lane from before is gone, only the color is kept."""
    est = run(f, two_edges(p, center_px), 5)
    assert est.confidence == Confidence.BOTH_EDGES
    assert run(f, blank(p, FLOOR)).confidence == Confidence.LOST
    return est


def test_road_color_is_learned_from_both_edges():
    f, p = finder()
    learn(f, p, 160)
    assert np.abs(np.asarray(f.road_color) - PINK).max() < 3


def test_line_left_of_the_car_with_the_road_beyond_it_is_the_right_edge():
    f, p = finder()
    learn(f, p, 100)                     # the road was left of the car
    est = run(f, one_line(p, 140, road_left=True))
    assert est.confidence == Confidence.ONE_EDGE
    assert est.target_cm[0] < (140 - 160) / PPC      # the center is left of the line, on the pink


def test_line_right_of_the_car_with_the_road_beyond_it_is_the_left_edge():
    f, p = finder()
    learn(f, p, 220)
    est = run(f, one_line(p, 180, road_left=False))
    assert est.target_cm[0] > (184 - 160) / PPC


def test_road_on_the_near_side_keeps_the_side():
    f, p = finder()
    learn(f, p, 200)
    est = run(f, one_line(p, 140, road_left=False))   # a left edge, the road to its right: as before
    assert est.target_cm[0] > (144 - 160) / PPC


def test_switch_off_keeps_the_old_side():
    p = traced_params()
    f = LaneFinder(p, PPC, p.bev_near_cm)
    learn(f, p, 100)
    est = run(f, one_line(p, 140, road_left=True))
    assert est.target_cm[0] > (140 - 160) / PPC       # the old guess: a left edge, center on the floor


def test_unknown_road_color_changes_nothing():
    f, p = finder()
    est = run(f, one_line(p, 140, road_left=True))
    g = LaneFinder(traced_params(), PPC, p.bev_near_cm)
    old = run(g, one_line(p, 140, road_left=True))
    assert f.road_color is None or est.target_cm == old.target_cm


# --- one edge: a jump of about a road width is the edge read on the wrong side ------------

from driver.lane import keep_side  # noqa: E402


def test_a_jump_of_a_road_width_is_put_back_on_the_old_side():
    # Run 162323, 31.5 s: after a left corner one edge in view, and the center at the steering
    # point jumped from 1.3 to 16.9 cm (12.4 cm road) while the road still went left: the edge
    # was read as the other side's. Moved back by a road width it lies 3.2 cm from the old.
    ppc, w = 8.0, 12.4 * 8.0
    prev = np.array([0.0, 0.0, 200.0 + 1.3 * ppc])
    new = np.array([0.0, 0.0, 200.0 + 16.9 * ppc])
    out = keep_side(new, prev, steer_row=100.0, width_px=w)
    assert np.polyval(out, 100.0) == pytest.approx(200.0 + 4.5 * ppc)


def test_a_small_jump_is_left_alone():
    prev = np.array([0.0, 0.0, 200.0])
    new = np.array([0.0, 0.0, 216.0])
    assert keep_side(new, prev, steer_row=100.0, width_px=99.2) is new


def test_a_half_width_jump_is_left_alone():
    # half a road width either way: neither side is nearer, nothing to say
    prev = np.array([0.0, 0.0, 200.0])
    new = np.array([0.0, 0.0, 250.0])
    assert keep_side(new, prev, steer_row=100.0, width_px=99.2) is new


# --- the driver puts the lane back on its side (seed) ----------------------------------

def test_a_seed_moves_the_next_search_to_the_seeded_center():
    # Run 193052, 39.3-41.4 s: one edge read as the other side's stays so, because the next
    # frame looks for the edges around this frame's (wrong) center. A seed from the driver
    # (the path along the road) starts the next search from the right center
    p = traced_params()
    f = LaneFinder(p, PPC, p.bev_near_cm)
    run(f, two_edges(p, 100), 5)                       # the road it knows: 40-160 px
    line = one_line(p, 160, road_left=False)           # one line at 160, the road to its right
    assert run(f, line).target_cm[0] == pytest.approx((100 - 160) / PPC, abs=2)   # read as its right edge
    h = line.shape[0]
    f.seed(np.array([[220.0, y] for y in range(0, h, 8)]))
    assert len(f.prev_coeffs) == p.poly_degree + 1
    assert run(f, line).target_cm[0] == pytest.approx((220 - 160) / PPC, abs=2)   # now its left edge


def test_a_seed_with_too_few_points_changes_nothing():
    p = traced_params()
    f = LaneFinder(p, PPC, p.bev_near_cm)
    run(f, two_edges(p, 100), 5)
    before = f.prev_coeffs.copy()
    f.seed(np.array([[220.0, 10.0]]))
    assert np.array_equal(f.prev_coeffs, before)
