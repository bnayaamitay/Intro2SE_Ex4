"""The road's width is across the road. Where the road runs slanted in the bird's-eye view,
the dashes half a road from one edge are farther than half a road along the image row:
W/2 * sqrt(1 + slope^2), slope = the edge's x change per row."""
import math

import numpy as np
import pytest

from driver.lane import Confidence, LaneFinder, _Row
from tests.synth import make_bev
from tests.traced_world import traced_params as Params

PPC = 4.0


def slanted(p, side, slope):
    """Only one edge line in view; the road runs slope cm sideways per cm forward (to the
    right), and the sheet goes on beyond the line as on a real mat."""
    return make_bev(p, edges=(side,), outside="surface",
                    center_cm=lambda f: slope * (f - p.bev_near_cm - 5.0))


def run(p, img):
    f = LaneFinder(p, PPC, p.bev_near_cm)
    valid = np.ones(img.shape[:2], bool)
    for _ in range(5):                                       # learn the road width first
        f.find(make_bev(p), valid)
    for _ in range(3):
        est = f.find(img, valid)
    return est


@pytest.mark.parametrize("side, slope", [("left", -1.0), ("right", 1.0)])
def test_dashes_on_a_45_degree_road_are_found(side, slope):
    p = Params()
    assert run(p, slanted(p, side, slope)).confidence == Confidence.DASHES


def edge_rows(side, x0, slope, n=8, step=10):
    rows = []
    for k in range(n):
        r = _Row(380 - step * k)
        setattr(r, side, x0 + slope * (r.y - 380))
        rows.append(r)
    return rows


def finder(**kw):
    p = Params(**kw)
    return LaneFinder(p, PPC, p.bev_near_cm)


def test_dash_distance_is_measured_across_the_road():
    slope, d = -1.0, 40.0                                    # x grows as the rows go up
    rows = edge_rows("right", 250.0, slope)
    for r in rows:
        r.dash = r.right - d * math.hypot(1.0, slope)
        r.rule, r.center = Confidence.DASHES, r.dash
    halves = finder(dash_first_rows=3)._dash_halves(rows, 100.0)
    assert halves["right"] == pytest.approx(d)


def test_crossed_line_finds_the_dashes_across_a_slanted_road():
    """Deep in a turn, one slanted edge line, dashes half a road beyond it (measured
    across the road): the road is moved there."""
    slope, W = -1.0, 100.0
    rows = edge_rows("right", 200.0, slope, n=10)
    for r in rows:
        r.rule, r.center = Confidence.ONE_EDGE, r.right - W / 2
    dash_px = np.zeros((400, 400), bool)
    for r in rows[:5]:
        x = int(round(r.right + W / 2 * math.hypot(1.0, slope)))
        dash_px[r.y, x - 1:x + 2] = True
    finder(one_edge_dash_side=True)._flip_one_edge(rows, dash_px, W)
    assert all(r.flipped for r in rows)
