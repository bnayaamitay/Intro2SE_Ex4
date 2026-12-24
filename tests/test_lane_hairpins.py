"""Lane finder in tight turns: road width, false edge pairs, jumps of the center line,
roads that run sideways, and line pieces cut by the side of the view."""

import math

import cv2
import numpy as np
import pytest

from driver.lane import Confidence, LaneFinder, _Row
from tests.traced_world import traced_params as Params
from tests.synth import make_bev

P = Params()
PPC = P.bev_px_per_cm
H, W_IMG = round(P.bev_length_cm * PPC), round(P.bev_width_cm * PPC)
PAPER, INK = (235, 235, 235), (20, 20, 20)


def finder(width_cm=None):
    lf = LaneFinder(P, PPC, P.bev_near_cm)
    if width_cm is not None:
        lf.width_px = width_cm * PPC
    return lf


def px(lateral_cm, forward_cm):
    return int(round(W_IMG / 2 + lateral_cm * PPC)), int(round(H - (forward_cm - P.bev_near_cm) * PPC))


def arc(img, center_cm, radius_cm, a0, a1, color=INK, line_cm=0.8):
    """Draw an arc (angles in degrees, 0 = to the right, 90 = forward) in BEV cm."""
    a = np.radians(np.linspace(a0, a1, 200))
    pts = np.int32([px(center_cm[0] + radius_cm * math.cos(t), center_cm[1] + radius_cm * math.sin(t)) for t in a])
    cv2.polylines(img, [pts], False, color, max(1, round(line_cm * PPC)), cv2.LINE_AA)


def run(lf, img, times=3, valid=None):
    valid = np.ones(img.shape[:2], bool) if valid is None else valid
    est = None
    for _ in range(times):
        est = lf.find(img, valid)
    return est


def test_width_is_measured_across_a_slanted_road():
    # a straight road crossing the view at a slant: a row cuts it longer than its width
    img = make_bev(P, style="white", center_cm=lambda f: -12 + 0.6 * f, width_cm=20.0, line_cm=0.8)
    lf = finder()
    run(lf, img, times=6)
    assert lf.width_px / PPC == pytest.approx(20.0, rel=0.1)


def test_both_crossings_of_one_curved_line_are_not_a_road():
    # only the outer edge of a turn is in view: a curve that crosses some rows twice
    img = np.full((H, W_IMG, 3), PAPER, np.uint8)
    arc(img, (0.0, 30.0), 12.0, -30, 210)
    lf = finder(18.0)
    est = run(lf, img)
    assert est.confidence < Confidence.BOTH_EDGES
    assert lf.width_px / PPC == pytest.approx(18.0, rel=0.05)    # not "measured" on the arc


def test_center_line_is_cut_at_a_sideways_jump():
    lf = finder(30.0)
    rows = [_Row(y=399 - 4 * i, center=160.0 + i, rule=Confidence.DASHES) for i in range(8)]
    rows += [_Row(y=367 - 4 * i, center=230.0, rule=Confidence.ONE_EDGE) for i in range(6)]
    lf._cut_at_jump(rows, lf.width_px)
    assert all(q.center is not None for q in rows[:8])
    assert all(q.center is None for q in rows[8:])


@pytest.mark.parametrize("side", [1, -1])
def test_hairpin_steering_point_is_on_the_road_at_the_lookahead(side):
    # a hairpin of 14 cm radius (road 18 cm wide) starting right in front of the car
    img = np.full((H, W_IMG, 3), PAPER, np.uint8)
    c, r, w = (side * 14.0, 13.0), 14.0, 18.0
    a0, a1 = (60, 185) if side > 0 else (-5, 120)
    arc(img, c, r - w / 2, a0, a1)
    arc(img, c, r + w / 2, a0, a1)
    for a in range(a0 + 5, a1 - 5, 14):                            # the dashed center line
        arc(img, c, r, a, a + 6)
    est = run(finder(w), img, times=4)
    x, f = est.target_cm
    assert math.hypot(x - c[0], f - c[1]) == pytest.approx(r, abs=1.5)
    assert math.hypot(x, f) == pytest.approx(P.steer_lookahead_cm, abs=1.0)


def test_a_road_going_on_sideways_counts_as_curvature():
    # the rows see a nearly straight road; beyond them the march found an arc of radius 15 cm: the
    # car must slow for it (the speed comes from the curvature)
    lf = finder(30.0)
    ys = np.array([H - 30.0, H - 100.0, H - 200.0, H - 300.0])
    coeffs = np.array([0.0, 0.0, W_IMG / 2])
    a = np.linspace(0.0, 1.2, 7)
    beyond = np.stack([W_IMG / 2 + (15.0 - 15.0 * np.cos(a)) * PPC, ys.min() - 15.0 * np.sin(a) * PPC], axis=1)
    straight = lf._estimate(coeffs, ys, Confidence.DASHES, 30.0, H, W_IMG)
    turning = lf._estimate(coeffs, ys, Confidence.DASHES, 30.0, H, W_IMG, beyond)
    assert straight.curvature == pytest.approx(0.0, abs=1e-6)
    assert turning.curvature == pytest.approx(1 / 15.0, rel=0.05)


def test_march_follows_a_road_that_turns_away_from_the_rows():
    # the rows ended 15 cm ahead in a right turn; the march goes on along the road
    c, r, w = (20.0, 13.0), 20.0, 18.0
    edges = np.zeros((H, W_IMG, 3), np.uint8)
    arc(edges, c, r - w / 2, 20, 185, color=(255, 255, 255))
    arc(edges, c, r + w / 2, 20, 185, color=(255, 255, 255))
    edge_px = edges[..., 0] > 0
    start = np.array([px(c[0] + r * math.cos(math.radians(a)), c[1] + r * math.sin(math.radians(a)))
                      for a in np.arange(180, 173, -2)], float)
    p = Params(march_min_tilt=0.0)                                 # here: the stepping itself
    lf = LaneFinder(p, PPC, p.bev_near_cm)
    lf.width_px = w * PPC
    out = lf._march(start, edge_px, np.zeros_like(edge_px), np.ones_like(edge_px), lf.width_px)
    assert len(out) >= 3
    lateral = (out[:, 0] - W_IMG / 2) / PPC
    forward = P.bev_near_cm + (H - out[:, 1]) / PPC
    assert np.allclose(np.hypot(lateral - c[0], forward - c[1]), r, atol=1.5)
    assert math.hypot(lateral[-1], forward[-1]) >= P.steer_lookahead_cm


def test_a_line_cut_by_the_side_of_the_view_is_not_a_dash():
    img = np.full((H, W_IMG, 3), PAPER, np.uint8)
    valid = np.ones((H, W_IMG), bool)
    valid[:, :60] = False                                          # the camera sees x >= 60 only
    cv2.line(img, (60, 200), (70, 230), INK, 3)                    # short piece, touching that side
    cv2.line(img, (160, 200), (163, 230), INK, 3)                  # the same piece in the middle
    lf = finder(18.0)
    from driver.lines import line_mask
    dash = lf._dash_shapes(line_mask(img, valid, P), lf.width_px, valid)
    assert not dash[:, :100].any() and dash[:, 150:180].any()
