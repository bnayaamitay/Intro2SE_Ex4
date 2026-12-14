"""A short piece of center line gets a straight line, not a curve: a curve through a
few cm of points bends at its ends (the drawn line hooks, the steering point swings)."""
import numpy as np

from driver.lane import fit_degree
from tests.traced_world import traced_params

PPC = 8.0


def rows(span_cm, n=8):
    return np.linspace(300, 300 - span_cm * PPC, n)


def test_long_piece_keeps_the_curve():
    p = traced_params(poly_line_span_cm=6.0)
    assert fit_degree(rows(12.0), PPC, p) == p.poly_degree


def test_short_piece_gets_a_line():
    p = traced_params(poly_line_span_cm=6.0)
    assert fit_degree(rows(3.0), PPC, p) == 1


def test_off_by_default():
    p = traced_params()
    assert fit_degree(rows(3.0), PPC, p) == p.poly_degree


def test_never_more_than_the_points_allow():
    p = traced_params()
    assert fit_degree(np.array([300.0, 300.0, 290.0]), PPC, p) == 1
