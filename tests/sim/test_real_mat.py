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
    assert t.style == "pink_paper" and t.floor == "stone_tiles" and t.center_line


def test_real_mat_has_the_cameras_colors():
    """As pink as the car's camera sees it (color_of 0.08-0.19 in 16 drives), so the driver tells the mat from
    its floor in the simulator as on the car (driver/mat.py)."""
    from driver.lines import color_of
    from driver.mat import COLORED
    from sim.draw import FLOORS, render_texture
    for seed in range(4):
        assert np.hypot(*color_of(render_texture(load_track("real_mat"), 4.0, seed).sheet_bgr)) > 1.3 * COLORED
    assert np.hypot(*color_of(FLOORS["stone_tiles"])) < 0.5 * COLORED


def test_real_mat_is_drawn_with_a_black_marker():
    """Whatever the seed: the other sheets' ink is at times blue, red or green."""
    from sim.draw import INKS, MAT_INK, render_texture
    drawn = []
    for seed in range(12):
        tex = render_texture(load_track("real_mat"), 6.0, seed)
        col, row = (int(v) for v in tex.world_to_px(load_track("real_mat").left_line[0]))
        near = tex.image[row - 2: row + 3, col - 2: col + 3].reshape(-1, 3)
        drawn.append(tuple(int(v) for v in near[near.sum(axis=1).argmin()]))
    assert set(drawn) == {MAT_INK} and MAT_INK not in INKS


def test_real_mat_is_one_clean_loop():
    t = load_track("real_mat")
    assert check_track(t, min_radius_cm=0.1, gap_cm=-0.5 * float(t.widths.max()), margin_cm=0.0) == []
    for line in (t.left_line, t.right_line):                 # as drawn, more than 1 cm inside the sheet
        assert np.all(line >= 1.0) and np.all(line <= np.array(t.sheet_cm) - 1.0)
