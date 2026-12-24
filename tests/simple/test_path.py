"""Stage 2: one path along the road, a chain of center points built by walking from the car."""

import dataclasses
import math

import numpy as np
import pytest

from driver.birdseye import BirdsEye
from driver.params import Params
from driver.simple.params import SimpleParams
from driver.simple.path import Path, bev_to_cm, cm_to_bev, walk_path
from driver.simple.points import LEFT, Points, find_points
from tests.synth import corner_chain, make_bev_chain, straight_chain

P = Params()
SP = SimpleParams()
BE = BirdsEye(P, P.calibration("car"))
NONE = np.zeros((0, 2))


def _circle(r, a1=math.pi, n=200):
    a = np.linspace(0, a1, n)
    return np.stack([r - r * np.cos(a), 10 + r * np.sin(a)], axis=1)


# --- the chain ---------------------------------------------------------------------------------

def test_a_chain_is_resampled_along_its_length():
    path = Path.from_points(np.array([[0.0, 6.0], [0.0, 10.0], [3.0, 14.0]]), np.ones(3, bool))
    assert path.length == pytest.approx(9.0, abs=0.01)
    assert np.allclose(np.hypot(*np.diff(path.xy, axis=0).T), path.length / (len(path.xy) - 1))
    assert path.xy[np.argmin(np.abs(path.s - 4.0))] == pytest.approx([0.0, 10.0], abs=0.01)
    assert path.xy[-1] == pytest.approx([3.0, 14.0])


def test_heading_and_curvature_of_a_circle():
    path = Path.from_points(_circle(10.0), np.ones(200, bool))
    assert path.heading_at(0.0) == pytest.approx(0.0, abs=0.05)              # forward
    assert path.heading_at(10 * math.pi / 2) == pytest.approx(math.pi / 2, abs=0.05)   # right
    assert path.curvature_at(10.0) == pytest.approx(0.1, rel=0.15)           # + = bends right
    assert np.abs(path.curvature_at(path.s)).max() == pytest.approx(0.1, rel=0.15)
    left = Path.from_points(_circle(10.0) * [-1, 1], np.ones(200, bool))
    assert left.curvature_at(10.0) == pytest.approx(-0.1, rel=0.15)


def test_offset_is_signed_by_the_paths_direction():
    path = Path.from_points(_circle(9.0), np.ones(200, bool))           # a right U-turn
    # right of the first leg; the leg that comes back runs toward the car, so its right is
    # toward the U's inside
    assert path.offset(np.array([[2.0, 10.0], [16.0, 10.5], [20.0, 10.5]])) == pytest.approx([2.0, 2.0, -2.0], abs=0.2)


def test_seen_and_reach():
    xy = np.stack([np.zeros(21), np.linspace(6, 26, 21)], axis=1)
    path = Path.from_points(xy, np.r_[np.ones(10, bool), np.zeros(11, bool)])
    assert path.seen_any and path.seen[0] and not path.seen[-1]
    assert path.reach_cm == pytest.approx(26.0, abs=0.01)
    assert not Path.from_points(xy, np.zeros(21, bool)).seen_any


def test_cm_bev_round_trip():
    xy = np.array([[0.0, 10.0], [-5.0, 20.0], [7.5, 33.0]])
    assert np.allclose(bev_to_cm(BE, cm_to_bev(BE, xy)), xy)
    px = cm_to_bev(BE, np.array([[0.0, P.bev_near_cm]]))
    assert px[0] == pytest.approx([BE.width_px / 2, BE.height_px])


# --- the walk ----------------------------------------------------------------------------------

def _walk(chain, carried=NONE, carried_w=None, **kw):
    bev = make_bev_chain(P, chain, **kw)
    pts = find_points(bev, BE.valid.copy(), P, SP, BE, None)
    w = np.ones(len(carried)) if carried_w is None else carried_w
    return walk_path(pts, carried, w, SP), pts


def _error(path, chain, along_cm):
    """The largest distance of the path's points from the true center, over its first along_cm."""
    s = path.xy
    s = s[: int(along_cm / 0.5) + 1]
    d = np.hypot(s[:, None, 0] - chain[None, :, 0], s[:, None, 1] - chain[None, :, 1]).min(axis=1)
    return float(d.max())


def test_walk_a_straight_road():
    chain = straight_chain(1.0)
    path, _ = _walk(chain)
    assert path.length >= 30
    assert _error(path, chain, 30) <= 1.0
    assert path.seen_any


@pytest.mark.parametrize("side", [1, -1])
def test_walk_around_a_90_degree_corner(side):
    chain = corner_chain(radius_cm=7.0, angle_deg=90.0, side=side, start_cm=14.0)
    path, _ = _walk(chain)
    assert path.length >= 22
    assert _error(path, chain, 22) <= 1.5
    assert abs(path.heading_at(path.length - 3.0) - side * math.pi / 2) <= math.radians(25)


def test_walk_a_u_turn_without_joining_the_other_leg():
    chain = corner_chain(radius_cm=9.0, angle_deg=180.0, side=1, start_cm=12.0)
    path, _ = _walk(chain)
    assert path.length >= 30                       # around the U, past its top
    assert _error(path, chain, 30) <= 1.5
    # it never jumps across to the leg that comes back (18 cm to the right)
    first_leg = path.xy[path.s < 6.0]
    assert np.all(np.abs(first_leg[:, 0]) < 1.5)


def test_a_sideways_edge_beyond_a_corner_points_to_the_road():
    """Past a right corner the outer (left) edge runs across the view. Its estimates must land
    on the road's side of it, which the walk's heading tells."""
    chain = corner_chain(radius_cm=7.0, angle_deg=90.0, side=1, start_cm=14.0)
    path, pts = _walk(chain)
    across = (pts.kind == LEFT) & (np.abs(pts.tangent[:, 0]) > 0.9) & (pts.xy[:, 0] > 9.0)
    assert across.any()
    # the outer edge lies left of the road, so left of the path (offset < 0), half a road away
    assert np.median(path.offset(pts.xy[across])) == pytest.approx(-SP.road_width_cm / 2, abs=1.5)


def test_carried_points_alone_make_a_path():
    carried = straight_chain(-2.0, 6.0, 30.0)
    path = walk_path(Points.empty(), carried, np.ones(len(carried)), SP)
    assert path is not None and not path.seen_any
    assert _error(path, carried, 20) <= 0.5


def test_nothing_gives_no_path():
    assert walk_path(Points.empty(), NONE, np.zeros(0), SP) is None


def test_two_remembered_points_give_the_walk_no_direction():
    """They lie across the view here: with their direction the walk set out sideways."""
    chain = straight_chain(0.0, 3.0, 40.0)
    path, _ = _walk(chain, carried=np.array([[-1.0, 8.0], [1.0, 8.0]]))
    assert _error(path, chain, 20) <= 0.5


def test_a_walked_straight_path_stays_straight_to_its_end():
    """Past the last estimates their mean falls behind the walk: it must not curl there (a
    hook of curvature 0.04 at the end read as a turn ahead)."""
    carried = straight_chain(0.0, 3.0, 23.0)
    path = walk_path(Points.empty(), carried, np.ones(len(carried)), SP)
    assert np.abs(path.curvature_at(path.s)).max() < 0.01
    assert abs(path.xy[-1, 0]) < 0.3


def test_the_gap_trim_keeps_the_last_supported_point():
    carried = straight_chain(0.0, 6.0, 20.0)
    path = walk_path(Points.empty(), carried, np.ones(len(carried)), SP)
    assert path.xy[-1, 1] >= 19.0


# --- the walk does not curl back (#50) ---------------------------------------------------

def _total_turn_deg(path):
    seg = np.diff(path.xy, axis=0)
    h = np.unwrap(np.arctan2(seg[:, 0], seg[:, 1]))
    return float(np.degrees(np.abs(np.diff(h)).sum()))


def test_walk_stops_after_turning_max_turn_deg():
    # a loop of radius 8 cm turning 300 degrees: on the real mat (run 142131) the walk curled
    # back like this, past what any road there does (a hairpin is 180 degrees)
    loop = corner_chain(8.0, 300.0, 1, 2.0, after_cm=0.5, f0=0.0)
    free = walk_path(Points.empty(), loop, np.ones(len(loop)), SP)
    assert _total_turn_deg(free) > 220
    sp = dataclasses.replace(SP, max_turn_deg=180.0)
    cut = walk_path(Points.empty(), loop, np.ones(len(loop)), sp)
    assert cut is not None and _total_turn_deg(cut) <= 185


def test_a_hairpin_is_kept_whole():
    hairpin = corner_chain(9.0, 180.0, -1, 4.0, after_cm=10.0, f0=0.0)
    sp = dataclasses.replace(SP, max_turn_deg=180.0)
    a = walk_path(Points.empty(), hairpin, np.ones(len(hairpin)), sp)
    b = walk_path(Points.empty(), hairpin, np.ones(len(hairpin)), SP)
    assert a.length == pytest.approx(b.length, abs=2.0)
