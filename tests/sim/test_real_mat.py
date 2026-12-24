import dataclasses

import numpy as np
import pytest

from core import car_specs
from driver.params import CAR_PARAMS, load_params
from sim.generate import check_track
from sim.params import sim_for
from sim.race import Race
from sim.track import REAL_BOARDS, load_track, tightest_turn_cm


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


@pytest.mark.parametrize("name, sheet_cm, style, lap_cm, tightest_cm", [
    ("real_mat2", (100.0, 70.0), "pink_paper", 251.0, 6.0),
    ("real_board", (160.0, 60.0), "white_paper", 326.0, 10.0),
    ("real_board2", (100.0, 70.0), "white_paper", 312.0, 7.0)])
def test_the_other_real_boards_are_real_size_on_the_same_floor(name, sheet_cm, style, lap_cm, tightest_cm):
    """The second pink mat (from a photo) and the two white boards (from the phone's videos of the drives on them),
    all of 2026-12-24. The first white board's bends are wider than the car's own circle, and the second one's
    road is narrower than the others, down to 9 cm."""
    t, mat = load_track(name), load_track("real_mat")
    assert t.name == name and tuple(t.sheet_cm) == sheet_cm and t.style == style
    assert (t.floor, t.surface, t.line_cm, t.center_line) == (mat.floor, mat.surface, mat.line_cm, True)
    assert t.length == pytest.approx(lap_cm, abs=2.0)
    assert 10.5 <= np.median(t.widths) <= 14.0 and t.widths.max() < 24.0     # widest where the outer line cuts no corner
    assert tightest_turn_cm(t) == pytest.approx(tightest_cm, abs=1.0)


@pytest.mark.parametrize("name", ["real_board", "real_board2"])
def test_a_real_white_board_is_no_brighter_than_the_camera_sees_it(name):
    """On the drive of 2026-12-24 the floor around the first white board had 0.60-0.63 of its light."""
    from sim.draw import FLOORS, render_texture
    for seed in range(4):
        white = render_texture(load_track(name), 4.0, seed).sheet_bgr
        assert 0.55 < sum(FLOORS["stone_tiles"]) / sum(white) < 0.70 and max(white) - min(white) < 8


@pytest.mark.slow
@pytest.mark.parametrize("name, seed, laps", [("real_board", 2, 0.6), ("real_mat2", 1, 0.8)])
def test_the_real_cars_settings_keep_to_the_road_on_the_other_two(name, seed, laps):
    """The race of the white board that failed (off the road after 42 s, in a right lock of 154 degrees)
    before a right corner could end on one edge with nothing across the road (corner_done_clear_s)."""
    track = load_track(name)
    res = Race(track, sim_for(track, dict(race_seconds=60.0)), load_params(CAR_PARAMS), seed=seed).run()
    assert res.exits == 0 and res.progress_laps > laps, res


@pytest.mark.slow
@pytest.mark.parametrize("start_cm, seed", [(8.0, 4), (166.0, 1)])
def test_the_real_cars_settings_take_the_narrow_white_boards_right_corners(start_cm, seed):
    """Its first right corner, and the one after the island, each raced on its own. While a lock began by the line's
    distance alone (before path_wait) the car left the road there after 9 and 6 s; the real one did so at the first."""
    track = dataclasses.replace(load_track("real_board2"), start_cm=start_cm)
    res = Race(track, sim_for(track, dict(race_seconds=25.0)), load_params(CAR_PARAMS), seed=seed).run()
    assert res.exits == 0 and res.progress_laps > 0.2, res


@pytest.mark.parametrize("name", REAL_BOARDS)
def test_real_mat_is_one_clean_loop(name):
    t = load_track(name)
    problems = check_track(t, min_radius_cm=0.1, gap_cm=-0.5 * float(t.widths.max()), margin_cm=0.0)
    assert [p for p in problems if "sheet" not in p] == []   # (it takes the center for the middle of each width)
    for line in (t.left_line, t.right_line):                 # as drawn, at least 0.9 cm inside the sheet
        assert np.all(line >= 0.9) and np.all(line <= np.array(t.sheet_cm) - 0.9)
