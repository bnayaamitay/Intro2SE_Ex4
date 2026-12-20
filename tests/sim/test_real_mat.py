import numpy as np

from core import car_specs
from sim.generate import check_track
from sim.track import load_track, tightest_turn_cm


def test_real_mat_is_real_size():
    t = load_track("real_mat")
    assert tuple(t.sheet_cm) == (100.0, 70.0)
    # traced: the hand-drawn turns average 10-11 cm but have spots of 6-8 cm; not scaled up. The two
    # U-turns are half circles of 9.2-9.4 cm: their islands measure about 6 cm (2026-12-15)
    assert 5.0 <= tightest_turn_cm(t) < car_specs.MIN_TURN_RADIUS_CM


def test_real_mat_road():
    t = load_track("real_mat")
    assert 11.5 <= t.widths.mean() <= 13.5
    assert t.style == "pink_paper" and t.floor == "light_wood" and t.center_line


def test_real_mat_is_one_clean_loop():
    t = load_track("real_mat")
    assert check_track(t, min_radius_cm=0.1, gap_cm=-0.5 * float(t.widths.max()), margin_cm=0.0) == []
    half = t.widths / 2
    w, h = t.sheet_cm
    assert np.all(t.points[:, 0] - half >= 1.0) and np.all(t.points[:, 0] + half <= w - 1.0)
    assert np.all(t.points[:, 1] - half >= 1.0) and np.all(t.points[:, 1] + half <= h - 1.0)
