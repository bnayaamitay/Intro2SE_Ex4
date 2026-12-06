import numpy as np
from sim.generate import generate_track, check_track, A0_CM
from sim.track import oval_track

def test_many_seeds_are_drivable():
    for seed in range(40):
        t = generate_track(seed)
        assert check_track(t) == [], (seed, check_track(t))
        assert t.sheet_cm == A0_CM

def test_same_seed_same_track_and_seeds_differ():
    a, b, c = generate_track(7), generate_track(7), generate_track(8)
    assert np.array_equal(a.points, b.points) and a.style == b.style
    assert not (len(a.points) == len(c.points) and np.allclose(a.points, c.points))

def turns_both_ways(t):
    d = np.diff(np.vstack([t.points, t.points[:1]]), axis=0)
    cross = d[:-1, 0] * d[1:, 1] - d[:-1, 1] * d[1:, 0]
    return (cross > 1e-3).any() and (cross < -1e-3).any()

def test_widths_and_styles_cover_the_ranges():
    ts = [generate_track(s) for s in range(60)]
    widths = np.concatenate([t.widths for t in ts])
    assert widths.min() >= 15 * 0.85 - 1e-6 and widths.max() <= 30 * 1.15 + 1e-6
    share_paper = np.mean([t.style == "white_paper" for t in ts])
    assert 0.6 <= share_paper <= 0.95
    assert sum(turns_both_ways(t) for t in ts) >= 5          # not all ovals: some S-bends

def test_check_track_catches_a_track_off_the_sheet():
    t = oval_track(sheet_cm=(84.1, 118.9), width_cm=20.0)
    t.points = t.points + np.array([30.0, 0.0])
    assert any("sheet" in p for p in check_track(t))
