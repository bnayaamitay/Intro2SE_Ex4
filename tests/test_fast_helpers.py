"""The finders' own quick versions of a few NumPy calls give NumPy's answers to the last bit: edges
lie on whole pixels, so a difference in the last bit can turn a tie the other way."""
import numpy as np

from driver.lane import _polyval, _runs
from driver.lines import covariance, nonzero


def test_runs_of_a_row():
    row = np.array([1, 1, 0, 0, 1, 0, 1], bool)
    assert _runs(row) == [(0, 1), (4, 4), (6, 6)]
    assert _runs(np.ones(3, bool)) == [(0, 2)]
    assert _runs(np.zeros(5, bool)) == []


def test_nonzero_is_numpys():
    mask = np.random.default_rng(1).random((40, 30)) < 0.2
    for a, b in zip(nonzero(mask), np.nonzero(mask)):
        assert np.array_equal(a, b)
    assert all(len(a) == 0 for a in nonzero(np.zeros((4, 4), bool)))


def test_covariance_is_numpys():
    ys, xs = np.nonzero(np.random.default_rng(2).random((40, 30)) < 0.2)
    pts = np.stack([xs, ys], axis=1).astype(np.float32)
    assert np.array_equal(covariance(pts), np.cov(pts.T))


def test_polyval_is_numpys():
    for coeffs in np.random.default_rng(3).normal(size=(200, 3)):
        assert _polyval(coeffs.tolist(), 137.0) == np.polyval(coeffs, 137.0)
