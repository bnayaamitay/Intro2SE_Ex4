import pytest
import math
import numpy as np
from sim.generate import generate_unscaled_track, check_track, A0_CM
from sim.track import oval_track

def test_many_seeds_are_drivable():
    for seed in range(40):
        t = generate_unscaled_track(seed)
        assert check_track(t) == [], (seed, check_track(t))
        assert t.sheet_cm == A0_CM

def test_same_seed_same_track_and_seeds_differ():
    a, b, c = generate_unscaled_track(7), generate_unscaled_track(7), generate_unscaled_track(8)
    assert np.array_equal(a.points, b.points) and a.style == b.style
    assert not (len(a.points) == len(c.points) and np.allclose(a.points, c.points))

def turns_both_ways(t):
    d = np.diff(np.vstack([t.points, t.points[:1]]), axis=0)
    cross = d[:-1, 0] * d[1:, 1] - d[:-1, 1] * d[1:, 0]
    return (cross > 1e-3).any() and (cross < -1e-3).any()

def test_widths_and_styles_cover_the_ranges():
    ts = [generate_unscaled_track(s) for s in range(60)]
    widths = np.concatenate([t.widths for t in ts])
    assert widths.min() >= 15 * 0.85 - 1e-6 and widths.max() <= 30 * 1.15 + 1e-6
    share_paper = np.mean([t.style == "white_paper" for t in ts])
    assert 0.6 <= share_paper <= 0.95
    assert sum(turns_both_ways(t) for t in ts) >= 5          # not all ovals: some S-bends

def test_check_track_catches_a_track_off_the_sheet():
    t = oval_track(sheet_cm=(84.1, 118.9), width_cm=20.0)
    t.points = t.points + np.array([30.0, 0.0])
    assert any("sheet" in p for p in check_track(t))


def start_turning(t, s=0.0):
    """Largest heading change (degrees) over the 10 cm before s and the 15 cm after it."""
    out = 0.0
    for a, b in ((-10.0, 0.0), (0.0, 15.0)):
        turn = (t.pose_at(s + b)[2] - t.pose_at(s + a)[2] + math.pi) % (2 * math.pi) - math.pi
        out = max(out, abs(math.degrees(turn)))
    return out

def test_the_start_is_the_straightest_place():
    # like a real track (and the traced ones): the car starts where the road is straightest,
    # not at the entry of a turn
    for seed in range(20):
        t = generate_unscaled_track(seed)
        best = min(start_turning(t, s) for s in np.arange(0, t.length, 1.0))
        # the start sits on a track point (2 cm apart), the search here every 1 cm
        assert start_turning(t) <= best + 3.0, (seed, start_turning(t), best)


# --- turn mix and long tracks ---------------------------------------------------------

from sim.generate import LONG_CM, MIN_RADIUS_CM, _curvature, corner_turns, has_variety
from sim.track import load_track


def test_a0_tracks_are_not_tiny_rings():
    assert min(generate_unscaled_track(s).length for s in range(40)) >= 160


def test_a0_tracks_have_tight_turns():
    # like the traced tracks (13-14 cm), so tuning sees them
    radii = [1 / _curvature(generate_unscaled_track(s).points).max() for s in range(40)]
    assert sum(r < 15 for r in radii) >= 10
    assert min(radii) >= MIN_RADIUS_CM - 0.5


def test_long_tracks_are_long_drivable_and_varied():
    import time
    for seed in range(30):
        started = time.perf_counter()
        t = generate_unscaled_track(seed, "long")
        assert time.perf_counter() - started < 1.0, seed
        assert check_track(t) == [], (seed, check_track(t))
        assert t.sheet_cm == LONG_CM
        assert 1200 <= t.length <= 2500, (seed, t.length)
        assert has_variety(t), seed
    lengths = [generate_unscaled_track(s, "long").length for s in range(30)]
    assert np.median(lengths) >= 1500


def test_long_seed_is_stable_and_not_the_a0_track():
    a, b = load_track("long:7"), load_track("long:7")
    assert np.array_equal(a.points, b.points) and a.name == "long:7"
    assert a.sheet_cm != load_track("random:7").sheet_cm


def test_long_tracks_start_on_the_straightest_place():
    for seed in range(5):
        t = generate_unscaled_track(seed, "long")
        best = min(start_turning(t, s) for s in np.arange(0, t.length, 2.0))
        assert start_turning(t) <= best + 3.0, (seed, start_turning(t), best)


def test_corner_turns_of_an_oval_add_up_to_one_turn():
    t = oval_track()
    assert abs(sum(c[0] for c in corner_turns(t))) == pytest.approx(360, abs=5)
    assert not has_variety(t)                       # no S-bend on an oval


def test_generated_tracks_are_sized_for_the_car():
    from core import car_specs
    from sim.generate import SIZE_FOR_CAR, generate_track
    from sim.track import tightest_turn_cm
    a, b = generate_unscaled_track(5), generate_track(5)
    assert b.length == pytest.approx(a.length * SIZE_FOR_CAR, rel=1e-6)
    assert min(tightest_turn_cm(generate_track(s)) for s in range(20)) >= car_specs.TIGHTEST_TURN_CM * 0.98


def test_existing_kinds_are_unchanged():
    # the A0 shapes changed on 2026-12-15 (along the sheet edge, with dents); pinned again
    from sim.track import load_track
    for name, pts, widths in (("random:7", 24172.944, 4424.75), ("random:2000", 24456.077, 4521.567),
                              ("long:3", 689469.077, 43776.079)):
        t = load_track(name)
        assert (round(float(t.points.sum()), 2), round(float(t.widths.sum()), 2)) == \
            (round(pts, 2), round(widths, 2)), name


def boards(n=40):
    from sim.track import load_track
    return [load_track(f"board:{i}") for i in range(1, n + 1)]


def test_boards_are_drivable_and_real_size():
    # like the real boards: 70 x 100 cm, 13-17 cm roads, turns down to 9.5 cm, 2 cm from the edge
    for t in boards():
        assert check_track(t, 9.5, 4.0, 2.0) == [], (t.name, check_track(t, 9.5, 4.0, 2.0))
        assert t.sheet_cm == (70.0, 100.0)
        assert 13 * 0.85 - 1e-6 <= t.widths.min() and t.widths.max() <= 17 * 1.15 + 1e-6   # base 13-17, +-15 %


def test_boards_mix_pink_and_white_and_center_lines():
    ts = boards()
    assert {t.style for t in ts} == {"pink_paper", "white_paper"}
    assert 12 <= sum(t.style == "pink_paper" for t in ts) <= 28
    assert 22 <= sum(t.center_line for t in ts) <= 38


def test_board_seed_is_stable_and_differs_from_other_kinds():
    from sim.track import load_track
    a, b = load_track("board:7"), load_track("board:7")
    assert np.array_equal(a.points, b.points) and a.style == b.style and a.center_line == b.center_line
    assert a.sheet_cm != load_track("random:7").sheet_cm


# --- A0 and board shapes like the real boards (photos 2026-12-14) ------------------------
# The real boards run along the sheet edge on most sides and wind inward with dents (a C,
# an S, an E): never a round loop in the middle of the sheet.

def near_every_edge(t, slack_cm):
    """True if the road's center line comes within (half the widest road + slack_cm) of all
    four sheet edges."""
    w, h = t.sheet_cm
    reach = float(t.widths.max()) / 2 + slack_cm
    x, y = t.points[:, 0], t.points[:, 1]
    return x.min() <= reach and y.min() <= reach and x.max() >= w - reach and y.max() >= h - reach


@pytest.mark.parametrize("kind", ["a0", "board"])
def test_a0_and_board_tracks_are_not_round(kind):
    ts = [generate_unscaled_track(s, kind) for s in range(40)]
    assert all(has_variety(t) for t in ts), [t.name for t in ts if not has_variety(t)]


@pytest.mark.parametrize("kind", ["a0", "board"])
def test_a0_and_board_tracks_run_along_the_sheet_edges(kind):
    ts = [generate_unscaled_track(s, kind) for s in range(40)]
    assert all(near_every_edge(t, 8.0) for t in ts), [t.name for t in ts if not near_every_edge(t, 8.0)]
