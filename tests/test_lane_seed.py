"""The driver puts the lane finder back on the road's side (seed, issue #50): each frame looks for
the edges around the last center, so one edge read as the other side's stays so."""
import numpy as np
import pytest

from driver.lane import LaneFinder
from tests.traced_world import traced_params

PPC = 4.0
PINK, FLOOR, LINE = (132, 92, 154), (119, 128, 134), (20, 20, 20)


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
