"""Stage 4: pure pursuit on the path, speed from its curvature."""

import math

import numpy as np
import pytest

from core import car_specs
from driver.simple.control import far_point, pct_for_speed, speed_pct, target_point
from driver.simple.params import SimpleParams
from driver.simple.path import Path

SP = SimpleParams()


def _line(y1, lateral=0.0, y0=6.0):
    ys = np.arange(y0, y1 + 1e-9, 0.5)
    return Path(np.stack([np.full(len(ys), lateral), ys], axis=1), np.ones(len(ys), bool))


def _curve(kappa, length=34.0):
    """A circle of curvature kappa from (0, 6), heading forward, bending right."""
    a = np.linspace(0.0, length * kappa, 200)
    xy = np.stack([(1 - np.cos(a)) / kappa, 6.0 + np.sin(a) / kappa], axis=1)
    return Path.from_points(xy, np.ones(200, bool))


def test_target_is_at_lookahead():
    samples = _line(30).samples()
    x, y = target_point(samples, SP.lookahead_cm)
    assert y == pytest.approx(12.0, abs=0.5) and x == pytest.approx(0.0)


def test_target_falls_back_to_the_farthest():
    assert target_point(_line(9).samples(), SP.lookahead_cm) == pytest.approx((0.0, 9.0))


def test_the_target_is_never_behind_the_car():
    # a remembered path moved ahead by the camera delay reaches far behind the camera
    ys = np.linspace(-20.0, 30.0, 101)
    samples = np.stack([np.zeros_like(ys), ys], axis=1)
    x, y = target_point(samples, SP.lookahead_cm)
    assert y == pytest.approx(12.0, abs=0.5)


def test_a_path_only_behind_falls_back_to_its_farthest_point_ahead():
    ys = np.linspace(-20.0, 3.0, 47)
    samples = np.stack([np.zeros_like(ys), ys], axis=1)
    assert target_point(samples, SP.lookahead_cm) == pytest.approx((0.0, 3.0))


def test_no_samples_no_target():
    assert target_point(np.zeros((0, 2)), SP.lookahead_cm) is None


def test_straight_long_path_is_the_cap():
    # 40 cm in reach_s: 80 cm/s, about 76 % on the measured table (2026-12-20); the cap holds
    assert pct_for_speed(40 / SP.reach_s) > SP.max_speed
    assert speed_pct(_line(40), SP) == SP.max_speed
    assert speed_pct(_line(40), SimpleParams(max_speed=100.0)) == pytest.approx(pct_for_speed(40 / SP.reach_s))


def test_tight_curve_is_slow():
    path = _curve(1 / 11)
    tight, gentle = speed_pct(path, SP), speed_pct(_curve(1 / 60), SP)
    kappa = path.max_abs_curvature(0, SP.far_cm)
    assert kappa > 1 / 20
    assert tight == pytest.approx(pct_for_speed(math.sqrt(SP.lateral_accel_cm_s2 / kappa)))
    assert SP.min_speed <= tight < gentle < car_specs.SPEED_TABLE[-1][0]


def test_short_path_is_slow():
    assert speed_pct(_line(8), SP) == pytest.approx(pct_for_speed(8 / SP.reach_s))
    assert speed_pct(_line(6.5), SimpleParams(min_speed=15.0)) == 15.0


def test_pct_for_speed_inverts_the_table():
    assert pct_for_speed(car_specs.speed_cm_s(9)) == pytest.approx(9, abs=0.05)
    assert pct_for_speed(1000.0) == car_specs.SPEED_TABLE[-1][0]


def test_the_steering_arc_limits_the_speed_on_a_straight_path():
    """A short straight fit has no curvature, but the car still drives the pursuit arc to
    the target: that arc's curvature limits the speed too."""
    kappa = 1 / 12
    assert speed_pct(_line(40), SP, arc_kappa=kappa) == pytest.approx(
        max(SP.min_speed, pct_for_speed(math.sqrt(SP.lateral_accel_cm_s2 / kappa))))
    assert speed_pct(_line(40), SP, arc_kappa=0.0) == SP.max_speed


def test_pursuit_curvature_is_the_arc_through_the_rear_axle():
    from driver.params import Params
    from driver.simple.control import pursuit_curvature
    p = Params()
    y = 12.0 + p.camera_to_rear_axle_cm
    assert pursuit_curvature((3.0, 12.0), p) == pytest.approx(2 * 3.0 / (9.0 + y * y))
    assert pursuit_curvature((-3.0, 12.0), p) == pytest.approx(2 * 3.0 / (9.0 + y * y))
    assert pursuit_curvature((0.0, 12.0), p) == 0.0


def test_the_far_point_lies_far_cm_along_the_road():
    path = _line(50)
    assert far_point(path, SP.far_cm) == pytest.approx([0.0, SP.far_cm])
    assert far_point(_line(20), SP.far_cm) == pytest.approx([0.0, 20.0])      # the path's end


def test_a_corner_before_the_far_point_slows_the_car_already():
    """A right corner of radius 7 cm, 20 cm ahead along the road: still straight under the car
    and at the steering point, but the far point sees it."""
    from tests.synth import corner_chain
    chain = corner_chain(radius_cm=7.0, angle_deg=90.0, side=1, start_cm=20.0, f0=6.0, after_cm=20.0)
    path = Path.from_points(chain, np.ones(len(chain), bool))
    assert path.max_abs_curvature(0.0, 10.0) < 0.01
    assert speed_pct(path, SP) == pytest.approx(max(SP.min_speed, pct_for_speed(math.sqrt(SP.lateral_accel_cm_s2 * 7.0))), abs=1.0)
    assert speed_pct(path, SimpleParams(far_cm=15.0)) == SP.max_speed
