"""The car's place and speed from the grout lines of a tiled floor."""

import math

import numpy as np
import pytest

from tools.tile_odometry import TILE_CM, Unwrap, find_grid, follow, speed_table

PPC, NEAR, W_CM, L_CM = 8.0, 10.0, 40.0, 50.0


def _floor(x0, y0, heading_deg, tile=TILE_CM, grout_cm=0.4):
    """A bird's-eye view of a tiled floor with the car at (x0, y0) on it."""
    h, w = int(L_CM * PPC), int(W_CM * PPC)
    cols, rows = np.meshgrid(np.arange(w), np.arange(h))
    lat = (cols - w / 2) / PPC
    fwd = NEAR + (h - rows) / PPC
    a = math.radians(heading_deg)
    gx = x0 + lat * math.cos(a) + fwd * math.sin(a)
    gy = y0 - lat * math.sin(a) + fwd * math.cos(a)
    near_line = lambda g: np.abs((g + tile / 2) % tile - tile / 2) < grout_cm / 2
    img = np.full((h, w), 200, np.uint8)
    img[near_line(gx) | near_line(gy)] = 120
    return img, np.ones((h, w), bool)


@pytest.mark.parametrize("heading", [0.0, 12.0, -20.0])
def test_the_grid_gives_heading_and_place_modulo_a_tile(heading):
    img, valid = _floor(x0=-7.0, y0=-20.0, heading_deg=heading)
    g = find_grid(img, valid, PPC, NEAR)
    assert math.degrees(g.heading) == pytest.approx(heading, abs=1.0)
    assert (-g.along - (-7.0)) % TILE_CM == pytest.approx(0.0, abs=0.4) or \
        (-g.along - (-7.0)) % TILE_CM == pytest.approx(TILE_CM, abs=0.4)
    assert (-g.across - (-20.0)) % TILE_CM == pytest.approx(0.0, abs=0.4) or \
        (-g.across - (-20.0)) % TILE_CM == pytest.approx(TILE_CM, abs=0.4)


def test_a_plain_floor_has_no_grid():
    img = np.full((400, 320), 200, np.uint8)
    assert find_grid(img, np.ones_like(img, bool), PPC, NEAR) is None


def test_unwrap_keeps_counting_past_each_tile():
    u = Unwrap()
    got = [u.update(t, ((10.0 * t) % TILE_CM)) for t in np.arange(0, 20, 0.5)]
    assert got[-1] == pytest.approx(10.0 * 19.5)


def test_unwrap_keeps_counting_across_a_gap_at_the_last_speed():
    u = Unwrap()
    for t in np.arange(0, 3, 0.1):
        u.update(t, (30.0 * t) % TILE_CM)
    assert u.update(4.4, (30.0 * 4.4) % TILE_CM) == pytest.approx(30.0 * 4.4)


def test_a_fast_drive_is_followed_from_frames():
    # 100 cm/s at 13 frames a second: 7.7 cm a frame, a line from the dashes' 4 cm apart
    # would read as slow; tiles do not.
    times = np.arange(0, 2, 1 / 13)
    grids = [find_grid(*_floor(2.0, -5.0 + 100.0 * t, 5.0), PPC, NEAR) for t in times]
    poses = follow(times, grids)
    seen = [p for p in poses if p.y is not None]
    v = (seen[-1].y - seen[0].y) / (seen[-1].t - seen[0].t)
    assert v == pytest.approx(100.0, rel=0.05)


def test_speed_table_per_command():
    from tools.tile_odometry import Pose
    poses = [Pose(t, 0.0, 20.0 * t, 0.0) for t in np.arange(0, 4, 0.1)]
    cmds = [0 if p.t < 1 else 30 for p in poses]
    table = speed_table(poses, cmds, settle_s=0.5)
    assert table[30][0] == pytest.approx(20.0)


def test_one_wrong_line_does_not_run_away():
    # 2026-12-18, car_20261218_150853: one line read 20 cm off made a speed of 250 cm/s,
    # and every frame after was put a tile further on (x reached +15209 cm)
    u = Unwrap()
    readings = [0.0] * 10 + [20.0] + [0.0] * 30
    got = [u.update(0.08 * i, r) for i, r in enumerate(readings)]
    assert abs(got[-1]) < 1.0


def test_a_stopped_car_carries_no_speed_over_a_gap():
    from tools.tile_odometry import Grid
    times = list(np.arange(0, 10, 0.1))
    cmds = [6 if t < 3 else 0 for t in times]
    ys = [min(t, 3.0) * 10.0 for t in times]                 # 10 cm/s, then stopped at 30 cm
    grids = [Grid(0.0, 0.0, -(y % TILE_CM)) if (t < 2 or t > 8) else None for t, y in zip(times, ys)]
    poses = follow(times, grids, commands=cmds, settle_s=1.0)
    assert poses[-1].y == pytest.approx(30.0, abs=0.5)


def test_a_step_over_a_long_gap_is_not_counted_in_the_speed():
    from tools.tile_odometry import Pose
    poses = [Pose(t, 0.0, 20.0 * t, 0.0) for t in np.arange(0, 2, 0.1)]
    poses.append(Pose(3.0, 0.0, 20.0 * 3.0 + TILE_CM, 0.0))     # landed a tile off after a gap
    poses += [Pose(t, 0.0, 20.0 * t + TILE_CM, 0.0) for t in np.arange(3.1, 4, 0.1)]
    table = speed_table(poses, [30] * len(poses), settle_s=0.0)
    assert table[30][0] == pytest.approx(20.0)


def test_speed_from_lines_passing_is_one_tile_between_passings():
    from tools.tile_odometry import Grid, crossings, speed_by_crossings
    times = list(np.arange(0, 12, 0.08))
    cmds = [0 if t < 1 else 8 for t in times]
    y = lambda t: max(0.0, t - 1) * 20.0                     # 20 cm/s from t = 1
    # the distances read 1.3x too far (a camera angle off): the passings' times are not
    grids = [Grid(0.0, 0.0, 1.3 * (TILE_CM - (y(t) % TILE_CM))) for t in times]
    cross = crossings(times, grids)
    table = speed_by_crossings(cross, times, cmds, settle_s=1.0)
    assert table[8][0] == pytest.approx(20.0, rel=0.02)
    assert table[8][1] >= 3


def test_a_line_wobbling_around_the_mark_passes_once():
    from tools.tile_odometry import Grid, crossings
    ds = [30, 25, 21, 19.5, 20.5, 19.0, 20.4, 18, 14, 11, 40, 33, 26, 19, 12]
    times = [0.08 * i for i in range(len(ds))]
    assert len(crossings(times, [Grid(0.0, None, d) for d in ds])) == 2


def test_a_line_first_seen_just_before_the_mark_after_a_gap_passes():
    # 2026-12-18, car_20261218_155112 at 8 %: a line seen 33 -> 8 cm, nothing for 1.8 s, then
    # the next first seen at 21 cm
    from tools.tile_odometry import Grid, crossings
    seq = [(0.0, 33), (0.3, 26), (0.5, 21), (0.6, 19), (0.9, 9), (2.8, 21), (2.9, 18), (3.2, 12)]
    got = crossings([t for t, _ in seq], [Grid(0.0, None, d) for _, d in seq])
    assert got == pytest.approx([0.55, 2.83], abs=0.02)


def test_a_line_first_seen_past_the_mark_breaks_the_timing():
    # 2026-12-18, car_20261218_161533 at 20 %: passings 1.07 s apart, then a line first seen at
    # 15 cm; timing over it would give two tiles as one
    from tools.tile_odometry import Grid, crossings
    seq = [(4.0, 38), (4.4, 21), (4.43, 18), (4.66, 7), (5.46, 22), (5.53, 16), (5.7, 7),
           (6.5, 23), (6.63, 13), (7.63, 15), (7.7, 13), (8.5, 23), (8.6, 14)]
    got = crossings([t for t, _ in seq], [Grid(0.0, None, d) for _, d in seq])
    timed = [c for c in got if not math.isnan(c)]
    assert len(timed) == 4 and any(math.isnan(c) for c in got)
    assert got.index(timed[-1]) > [i for i, c in enumerate(got) if math.isnan(c)][0]


def test_tiles_across_an_unseen_passing_count_when_the_time_agrees():
    from tools.tile_odometry import speed_by_crossings
    times = list(np.arange(0, 10, 0.08))
    cmds = [30] * len(times)
    nan = float("nan")
    # 0.8 s a tile: one tile timed, then two with one unseen between, then a span that is
    # too long for its count (a passing unseen without a marker): left out
    cross = [2.0, 2.8, nan, 4.4, nan, 7.0]
    v, n = speed_by_crossings(cross, times, cmds, settle_s=1.0)[30]
    assert n == 3
    assert v == pytest.approx(3 * TILE_CM / 2.4)
