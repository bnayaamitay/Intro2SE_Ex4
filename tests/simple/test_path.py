"""Stage 2: one path fitted through the center estimates."""

import math

import numpy as np
import pytest

from driver.birdseye import BirdsEye
from driver.params import Params
from driver.simple.params import SimpleParams
from driver.simple.path import bev_to_cm, cm_to_bev, fit_path

SP = SimpleParams()


def _fit(xy, seen=None, weight=None):
    xy = np.asarray(xy, float)
    n = len(xy)
    weight = np.ones(n) if weight is None else weight
    seen = np.ones(n, bool) if seen is None else seen
    return fit_path(xy, weight, seen, SP)


def _line(lateral, f0, f1, n=30):
    ys = np.linspace(f0, f1, n)
    return np.stack([np.full(n, lateral), ys], axis=1)


def test_fit_a_straight_line():
    path = _fit(_line(2.0, 8, 30))
    assert path.lateral(20) == pytest.approx(2.0, abs=0.05)
    assert path.curvature(20) == pytest.approx(0.0, abs=1e-3)


def test_fit_a_circle():
    ys = np.linspace(8, 25, 30)
    xs = 40 - np.sqrt(40 ** 2 - ys ** 2)
    path = _fit(np.stack([xs, ys], axis=1))
    assert path.curvature(15) == pytest.approx(1 / 40, rel=0.15)
    # a quadratic in forward distance overstates a circle's curvature near the car (up to
    # about 30 % here): the speed errs slow, never fast
    assert 1 / 40 <= path.max_abs_curvature(0, 30) <= 1.35 / 40


def test_outliers_are_dropped_once():
    xy = np.vstack([_line(2.0, 8, 30), [[9.0, 12.0], [9.0, 18.0], [9.0, 24.0]]])
    assert _fit(xy).lateral(20) == pytest.approx(2.0, abs=0.1)


def test_short_span_fits_a_line():
    ys = np.linspace(8, 12, 10)
    path = _fit(np.stack([0.05 * ys ** 2, ys], axis=1))
    assert len(path.coeffs) == 2


def test_too_few_points_is_none():
    assert _fit([[0.0, 8.0], [0.0, 20.0]]) is None


def test_seen_range():
    xy = np.vstack([_line(0.0, 8, 15, 10), _line(0.0, 16, 30, 10)])
    seen = np.r_[np.ones(10, bool), np.zeros(10, bool)]
    path = _fit(xy, seen)
    assert path.seen0 == pytest.approx(8) and path.seen1 == pytest.approx(15)
    assert path.y0 == pytest.approx(8) and path.y1 == pytest.approx(30)
    assert _fit(xy, np.zeros(20, bool)).seen0 is None


def test_samples_go_near_to_far():
    path = _fit(_line(1.0, 8, 30))
    s = path.samples(0.5)
    assert s[0, 1] == pytest.approx(8) and s[-1, 1] == pytest.approx(30)
    assert np.all(np.diff(s[:, 1]) > 0) and np.allclose(s[:, 0], 1.0, atol=0.05)


def test_fit_keeps_the_near_part_of_a_hairpin():
    """A right hairpin of radius 9 cm: straight to forward 12, then a half circle that comes
    back toward the car. A path lateral = f(forward) cannot hold both legs: it must keep the
    near one."""
    straight = _line(0.0, 6, 12, 13)
    a = np.linspace(0, math.pi, 40)
    turn = np.stack([9 - 9 * np.cos(a), 12 + 9 * np.sin(a)], axis=1)
    path = _fit(np.vstack([straight, turn]))
    assert path is not None
    assert path.lateral(10) == pytest.approx(0.0, abs=1.5)


def test_cm_bev_round_trip():
    p = Params()
    be = BirdsEye(p, p.calibration("car"))
    xy = np.array([[0.0, 10.0], [-5.0, 20.0], [7.5, 33.0]])
    assert np.allclose(bev_to_cm(be, cm_to_bev(be, xy)), xy)
    px = cm_to_bev(be, np.array([[0.0, p.bev_near_cm]]))
    assert px[0] == pytest.approx([be.width_px / 2, be.height_px])
