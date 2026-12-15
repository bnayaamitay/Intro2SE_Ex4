"""The road width, measured from both edges and kept between frames."""

import math

import numpy as np
import pytest

from driver.simple.params import SimpleParams
from driver.simple.points import LEFT, RIGHT, Points
from driver.simple.width import RoadWidth, measure_width

SP = SimpleParams()


def _edges(xl=-8.0, xr=8.0, left=(5.0, 30.0), right=(5.0, 30.0), turn_deg=0.0):
    """Two straight edges along the forward axis, rotated by turn_deg about (0, 0)."""
    parts = []
    for x, (y0, y1), kind in ((xl, left, LEFT), (xr, right, RIGHT)):
        if x is None:
            continue
        y = np.arange(y0, y1 + 1e-9, 0.5)
        parts.append((np.stack([np.full(len(y), x), y], axis=1), np.full(len(y), kind, np.int8)))
    xy = np.vstack([p[0] for p in parts])
    kind = np.concatenate([p[1] for p in parts])
    a = math.radians(turn_deg)
    rot = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
    tangent = np.tile(rot @ np.array([0.0, 1.0]), (len(xy), 1))
    return Points(xy @ rot.T, kind, tangent)


def test_two_straight_edges_give_their_distance():
    assert measure_width(_edges(), SP) == pytest.approx(16.0, abs=0.1)


def test_slanted_edges_give_the_perpendicular_width():
    assert measure_width(_edges(turn_deg=20.0), SP) == pytest.approx(16.0, abs=0.3)


def test_one_edge_gives_none():
    assert measure_width(_edges(xr=None), SP) is None
    assert measure_width(_edges(left=(5.0, 15.0), right=(13.0, 30.0)), SP) is None   # 2 cm overlap


def test_road_width_moves_by_the_gain():
    w = RoadWidth(SimpleParams())
    w.update(16.0)
    assert w.value == pytest.approx(12.0 + 0.2 * 4.0)
    w.update(None)
    assert w.value == pytest.approx(12.0 + 0.2 * 4.0)


def test_a_wild_width_is_bounded_and_damped():
    w = RoadWidth(SimpleParams())
    w.update(80.0)
    assert w.value == pytest.approx(12.0 + 0.2 * (28.0 - 12.0))


def test_reset_goes_back_to_the_start_width():
    w = RoadWidth(SimpleParams())
    w.update(20.0)
    w.reset()
    assert w.value == SP.road_width_cm
