"""Stage 1: typed points (left edge, right edge, dash), and their center estimates."""

import math

import numpy as np
import pytest

from driver.birdseye import BirdsEye
from driver.params import Params
from driver.simple.params import SimpleParams
from driver.simple.path import Path
from driver.simple.points import DASH, LEFT, RIGHT, _by_place, center_estimates, find_points
from tests.synth import make_bev

P = Params()
SP = SimpleParams()
BE = BirdsEye(P, P.calibration("car"))
R = 30.0


def _road(**kw):
    kw.setdefault("width_cm", 12.0)
    kw.setdefault("line_cm", 0.6)
    kw.setdefault("outside", "surface")
    return make_bev(P, **kw)


def _points(bev, sp=SP, guide=None):
    valid = np.ones(bev.shape[:2], bool)
    return find_points(bev, valid, P, sp, BE, guide)


def _guide(center):
    ys = np.linspace(P.bev_near_cm, 40, 60)
    return Path.from_points(np.stack([[center(y) for y in ys], ys], axis=1), np.ones(len(ys), bool))


def _right_curve(f):
    return R - math.sqrt(max(R * R - f * f, 0.0))


def test_straight_road_gives_both_edges_and_dashes():
    pts = _points(_road())
    for kind, lateral in ((LEFT, -6.0), (RIGHT, 6.0), (DASH, 0.0)):
        xs = pts.xy[pts.kind == kind, 0]
        assert len(xs) > 5, kind
        assert np.median(xs) == pytest.approx(lateral, abs=0.5), kind
    assert np.all(pts.tangent[:, 1] >= 0)


def test_center_estimates_meet_in_the_middle():
    xy, weight = center_estimates(_points(_road()), SP)
    assert len(xy) > 10 and np.all(weight > 0)
    assert np.all(np.abs(xy[:, 0]) <= 0.6)


def test_edge_estimates_move_along_the_normal():
    pts = _points(_road(center_cm=_right_curve), guide=_guide(_right_curve))
    left = pts.kind == LEFT
    xy, _ = center_estimates(pts, SP)
    near = left & (np.abs(pts.xy[:, 1] - 20) < 2)
    assert near.sum() >= 2
    for x, y in xy[near]:
        assert x == pytest.approx(_right_curve(y), abs=0.8)


def test_dash_offset_moves_dash_estimates():
    sp = SimpleParams(dash_offset_cm=0.8)
    pts = _points(_road(dash_offset_cm=0.8), sp)
    xy, _ = center_estimates(pts, sp)
    dash = xy[pts.kind == DASH]
    assert len(dash) > 5
    assert np.all(np.abs(dash[:, 0]) <= 0.4)


def test_one_edge_side_follows_the_guide():
    center = lambda f: -3.0
    pts = _points(_road(center_cm=center, edges=("right",), dashes=False), guide=_guide(center))
    assert len(pts.xy) > 5
    assert np.all(pts.kind == RIGHT)
    xy, _ = center_estimates(pts, SP)
    assert np.all(np.abs(xy[:, 0] + 3.0) <= 0.8)


def test_far_neighbor_edge_is_ignored():
    pts = _points(_road(neighbor_offset_cm=20.0))
    assert len(pts.xy) > 5
    assert np.all(pts.xy[:, 0] <= 12.0)


def test_nothing_in_view_gives_no_points():
    bev = np.full((BE.height_px, BE.width_px, 3), 60, np.uint8)
    pts = _points(bev)
    assert pts.xy.shape == (0, 2) and len(pts.kind) == 0
    xy, weight = center_estimates(pts, SP)
    assert xy.shape == (0, 2) and len(weight) == 0


# The real mat through the car's camera (car_20261215_202257, lens and C): the solid edges come
# out of the line mask in pieces, each shorter than a dash may be, and the dashes are short.
LEFT_PIECES = ((6.6, 9.8), (11.9, 20.0), (22.6, 23.0), (30.6, 31.4), (31.8, 32.6), (33.0, 33.8),
               (34.6, 35.2), (36.0, 36.8), (39.6, 40.4))
RIGHT_PIECES = ((6.6, 11.4), (11.6, 12.1), (12.5, 13.2))


def _in_pieces(bev, lateral_cm, pieces):
    """The road's surface painted over the line at lateral_cm, except on the pieces (forward
    cm from, to)."""
    out = bev.copy()
    surface = bev[int(BE.forward_cm_to_row(15.0)), int(BE.width_px / 2 + (lateral_cm / 2) * BE.px_per_cm)]
    x0 = int(BE.width_px / 2 + (lateral_cm - 1.0) * BE.px_per_cm)
    x1 = int(BE.width_px / 2 + (lateral_cm + 1.0) * BE.px_per_cm) + 1
    for row in range(out.shape[0]):
        f = BE.row_to_forward_cm(row)
        if not any(a <= f <= b for a, b in pieces):
            out[row, x0:x1] = surface
    return out


def _real_mat_road(**kw):
    return _road(line_cm=0.4, dash_len_cm=2.5, dash_gap_cm=3.0, **kw)


def test_edges_seen_in_pieces_are_still_edges():
    bev = _in_pieces(_in_pieces(_real_mat_road(), -6.0, LEFT_PIECES), 6.0, RIGHT_PIECES)
    pts = _points(bev)
    for kind, lateral in ((LEFT, -6.0), (RIGHT, 6.0), (DASH, 0.0)):
        xs = pts.xy[pts.kind == kind, 0]
        assert len(xs) > 5, kind
        assert np.median(xs) == pytest.approx(lateral, abs=0.5), kind
    assert np.all(np.abs(pts.xy[pts.kind == DASH, 0]) < 2.0)


def test_an_edge_in_pieces_beside_the_dashes_is_an_edge():
    bev = _in_pieces(_real_mat_road(edges=("left",)), -6.0, LEFT_PIECES)
    pts = _points(bev)
    left = pts.xy[pts.kind == LEFT, 0]
    assert len(left) > 5 and np.median(left) == pytest.approx(-6.0, abs=0.5)
    assert np.all(np.abs(pts.xy[pts.kind == DASH, 0]) < 2.0)
    assert not np.any(pts.kind == RIGHT)


@pytest.mark.parametrize("lines, kinds", [
    ({-6.0: 8, 0.0: 8, 6.0: 8}, [LEFT, DASH, RIGHT]),
    ({-3.0: 8, 0.0: 8, 6.5: 8}, [DASH, DASH, DASH]),       # 3 cm apart is no half road...
    ({-6.5: 8, 0.0: 8, 3.0: 8}, [DASH, DASH, DASH]),       # ...on either side
    ({-6.0: 8, -3.0: 4, 6.0: 8}, [LEFT, DASH, RIGHT]),     # a few stray points are no line: two edges
])
def test_lines_become_edges_by_their_places_across_the_road(lines, kinds):
    """Dash-shaped points on straight lines at these places (cm across a 12 cm road: how many)."""
    xy = np.concatenate([np.stack([np.full(n, x), 10.0 + 2.0 * np.arange(n)], axis=1) for x, n in lines.items()])
    ahead = np.tile([0.0, 1.0], (len(xy), 1))
    out = _by_place(xy, np.full(len(xy), DASH), ahead, np.full(len(xy), 2.0), None, 12.0)
    assert [set(out[xy[:, 0] == x]) for x in lines] == [{k} for k in kinds]


def test_an_edge_in_pieces_beyond_half_a_road_from_the_guide_is_kept():
    # the real mat's dashes lie ~1 cm right of the road's middle: the left edge is ~7 cm from
    # a guide on the dashes, more than half a road
    bev = _in_pieces(_in_pieces(_real_mat_road(center_cm=lambda f: -1.0, dash_offset_cm=1.0),
                                -7.0, LEFT_PIECES), 5.0, RIGHT_PIECES)
    pts = _points(bev, guide=_guide(lambda f: 0.5))
    left = pts.xy[pts.kind == LEFT, 0]
    assert len(left) > 5 and np.median(left) == pytest.approx(-7.0, abs=0.5)
    assert np.all(np.abs(pts.xy[pts.kind == DASH, 0]) < 2.0)


def test_a_wide_patch_beside_the_road_gives_no_points():
    # The floor beyond the mat's edge differs from the mat as much as a line does; it is
    # many cm wide, a line about 1 cm. In the sim (real_mat, 2026-12-20) its strip at the
    # side of the view gave 75-139 LEFT points a frame at the view's border.
    bev = _road()
    floor_from_px = int(BE.width_px / 2 + (-11.0) * BE.px_per_cm)
    bev[:, :floor_from_px] = (128, 128, 128)
    pts = find_points(bev, BE.valid.copy(), P, SP, BE, None)   # the view narrows near the car
    assert len(pts.xy) > 5
    assert np.all(pts.xy[:, 0] > -8.0)


def test_a_line_across_the_view_is_oriented_one_way_along_it():
    """Its point nearest the car is in its middle: chained from there, its two halves pointed
    opposite ways and one half's estimates went a road width to the wrong side."""
    from driver.simple.points import _orient_along
    xs = np.arange(-15.0, 15.01, 0.5)
    xy = np.stack([xs, np.full(len(xs), 25.0)], axis=1)
    t = np.tile([1.0, 0.0], (len(xs), 1)) * np.where(np.arange(len(xs)) % 3 == 0, -1.0, 1.0)[:, None]
    out, known = _orient_along(xy, t)
    assert known.all()
    assert np.all(out[:, 0] > 0) or np.all(out[:, 0] < 0)


def test_in_a_turn_dashes_count_in_any_direction():
    # In full right lock the guide (the path carried from the last frame) is off, and dashes
    # checked against it were dropped (run 161323: 3.6 dash points a frame in the right U-turn,
    # 35 in the left turns). Here the road is straight and the guide bends hard right.
    bev = _road()
    off = _guide(lambda f: 1.7 * (f - P.bev_near_cm))
    normal = _points(bev, guide=off)
    valid = np.ones(bev.shape[:2], bool)
    turning = find_points(bev, valid, P, SP, BE, off, turning=True)
    assert int((normal.kind == DASH).sum()) < 3
    assert int((turning.kind == DASH).sum()) >= 3


def test_far_dashes_count_in_any_direction_from_dash_any_angle_from_cm():
    # On the way into a right corner the far dashes already turn right; checked against a guide
    # straight ahead they were dropped, and the far point stayed straight (2026-12-22 screenshot
    # from the car). Here the guide is off by 45 deg: only the dashes 15 cm ahead or more count.
    import dataclasses
    bev = _road()
    off = _guide(lambda f: 1.0 * (f - P.bev_near_cm))
    valid = np.ones(bev.shape[:2], bool)
    normal = find_points(bev, valid, P, SP, BE, off)
    far = find_points(bev, valid, dataclasses.replace(P, dash_any_angle_from_cm=15.0), SP, BE, off)
    assert int((normal.kind == DASH).sum()) < 3
    dash = far.xy[far.kind == DASH]
    assert len(dash) >= 3 and dash[:, 1].min() >= 14.0
