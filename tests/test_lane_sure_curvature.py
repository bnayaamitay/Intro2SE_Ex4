import dataclasses
import math

import numpy as np
import pytest

from driver.lane import Confidence, LaneFinder
from tests.synth import make_bev
from driver.params import Params
from tests.traced_world import traced_params

PPC = 4.0
SURE = traced_params(curve_sure_sigmas=2.0)
OLD = traced_params()
# the real car's view (about 50 cm ahead) of a 12.4 cm road drawn by hand, as on the mat
CAR_SURE = dataclasses.replace(Params(), curve_sure_sigmas=2.0)
CAR_OLD = Params()
ROAD = dict(style="white", width_cm=12.4, dash_len_cm=4.0, dash_gap_cm=4.0, line_cm=0.6)
WOBBLE = [0.2, -0.15, 0.25, -0.2, 0.15, -0.25, 0.2, -0.1, 0.25, -0.15]


def hand_drawn(f):                 # each dash a few mm off the straight line
    return WOBBLE[int(max(f, 0.0) // 8.0) % len(WOBBLE)]


def turn(R, side=1):               # center curving right (side +1) or left, from 5 cm ahead
    return lambda f: side * (R - math.sqrt(max(R * R - (f - 5) ** 2, 0.0)))


def finder(p, w_cm=30.0, ppc=PPC):
    lf = LaneFinder(p, ppc, p.bev_near_cm)
    lf.width_px = w_cm * ppc
    return lf


def car_find(p, center, edges=()):
    img = make_bev(p, center_cm=center, edges=edges, **ROAD)
    lf = finder(p, 12.4, p.bev_px_per_cm)
    valid = np.ones(img.shape[:2], bool)
    for _ in range(3):
        est = lf.find(img, valid)
    return est


def test_wobbly_dashes_read_straight():
    old = car_find(CAR_OLD, hand_drawn)
    assert old.confidence == Confidence.DASHES
    assert old.curvature_raw > 0.008                      # the wobble reads as a bend today
    sure = car_find(CAR_SURE, hand_drawn)
    assert sure.curvature < 0.3 * sure.curvature_raw


@pytest.mark.parametrize("edges", [(), ("left", "right")])
def test_real_turn_still_seen(edges):
    est = car_find(CAR_SURE, turn(25.0), edges)
    assert est.curvature > 0.025
    assert est.curvature >= 0.65 * est.curvature_raw


def test_clean_straight_unchanged():
    est = car_find(CAR_SURE, lambda f: 0.0, ("left", "right"))
    assert abs(est.curvature - est.curvature_raw) < 0.002


def test_bend_side():
    assert (car_find(CAR_SURE, turn(25.0, 1)).bend, car_find(CAR_SURE, turn(25.0, -1)).bend) == (1, -1)


@pytest.mark.parametrize("center", [turn(25.0), hand_drawn])
def test_zero_sigmas_is_the_old_curvature(center):
    est = car_find(CAR_OLD, center)
    assert est.curvature == est.curvature_raw


def _curved_fit(lf, h):
    ys = np.array([h - 30.0, h - 100.0, h - 200.0, h - 300.0])
    return np.array([2e-4, 0.0, lf_w(lf) / 2]), ys


def lf_w(lf):
    return round(lf.p.bev_width_cm * PPC)


def test_too_few_points_count_as_straight():
    lf = finder(SURE)
    h, w = round(SURE.bev_length_cm * PPC), lf_w(lf)
    coeffs, ys = _curved_fit(lf, h)
    est = lf._estimate(coeffs, ys, Confidence.DASHES, 30.0, h, w, cov=None)
    assert est.curvature_raw > 0.0
    assert est.curvature_sigma == math.inf
    assert est.curvature == 0.0


def test_march_turn_survives_the_uncertainty():
    lf = finder(SURE)
    h, w = round(SURE.bev_length_cm * PPC), lf_w(lf)
    coeffs, ys = _curved_fit(lf, h)
    # the road goes on sideways beyond the rows: an arc of radius about 15 cm to the right
    angles = np.linspace(0.0, 1.2, 7)
    xs = w / 2 + (15.0 - 15.0 * np.cos(angles)) * PPC
    rows = (h - 300.0) - 15.0 * np.sin(angles) * PPC
    extra = np.stack([xs, rows], axis=1)
    est = lf._estimate(coeffs, ys, Confidence.DASHES, 30.0, h, w, extra, cov=None)
    assert est.curvature > 0.03
    assert est.bend == 1
