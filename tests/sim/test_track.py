import math, numpy as np, pytest
from sim.track import Track, load_track, oval_track

def square(n=40):
    return np.array([[0, 0], [100, 0], [100, 100], [0, 100]], float)

def test_the_center_line_passes_through_control_points_and_is_evenly_spaced():
    pts = Track.from_control_points("sq", square(), 20.0, "white_paper", (100, 120), "tiles").points
    d = np.linalg.norm(np.diff(np.vstack([pts, pts[:1]]), axis=0), axis=1)
    assert np.allclose(d, 1.0, atol=0.05)
    for c in square():
        assert np.min(np.linalg.norm(pts - c, axis=1)) < 0.6

def test_circle_length_and_pose():
    a = np.linspace(0, 2 * math.pi, 24, endpoint=False)
    t = Track.from_control_points("c", np.c_[50 + 40 * np.cos(a), 60 + 40 * np.sin(a)], 20.0,
                                  "white_paper", (100, 120), "tiles")
    assert t.length == pytest.approx(2 * math.pi * 40, rel=0.01)
    x, y, h = t.pose_at(0.0)
    assert (x, y) == pytest.approx((90, 60), abs=0.5)
    assert math.sin(h) == pytest.approx(1.0, abs=0.02)      # y-down: counter-clockwise in math = moving +y

def test_locate_gives_signed_lateral_offset():
    t = oval_track()
    x, y, h = t.pose_at(50.0)
    right = np.array([-math.sin(h), math.cos(h)])
    i, s, lat = t.locate(np.array([x, y]) + 5 * right)
    assert s == pytest.approx(50.0, abs=1.0) and lat == pytest.approx(5.0, abs=0.2)

def test_locate_with_hint_ignores_a_close_neighbouring_section():
    # hairpin: two straights 30 cm apart; a point on the second one, hint on the first
    ctrl = np.array([[20, 20], [20, 100], [35, 115], [50, 100], [50, 20], [35, 5]], float)
    t = Track.from_control_points("hp", ctrl, 10.0, "white_paper", (80, 130), "tiles")
    i0, s0, _ = t.locate(np.array([20.0, 60.0]))
    i, s, lat = t.locate(np.array([48.0, 60.0]), hint=i0, window_cm=20.0)
    assert abs(s - s0) <= 20.5                      # stayed near the hint, did not jump
    assert abs(lat) > 20                             # and reports the point as far off

def test_json_round_trip(tmp_path):
    t = oval_track(width_cm=25.0)
    t.to_json(tmp_path / "o.json")
    u = Track.from_json(tmp_path / "o.json")
    assert u.name == t.name and u.style == t.style and u.sheet_cm == t.sheet_cm
    assert np.allclose(u.points, t.points) and np.allclose(u.widths, t.widths)

def test_oval_fits_the_sheet():
    t = oval_track(width_cm=30.0)
    w, h = t.sheet_cm
    assert t.points[:, 0].min() >= 15 and t.points[:, 0].max() <= w - 15
    assert t.points[:, 1].min() >= 15 and t.points[:, 1].max() <= h - 15


def test_scaled_track_is_k_times_bigger():
    from sim.track import load_track
    t = load_track("white_board")
    big = t.scaled(1.5)
    assert big.length == pytest.approx(t.length * 1.5, rel=1e-6)
    assert big.widths[0] == pytest.approx(t.widths[0] * 1.5)
    assert big.sheet_cm == pytest.approx((t.sheet_cm[0] * 1.5, t.sheet_cm[1] * 1.5))
    assert big.line_cm == pytest.approx(t.line_cm * 1.5)
    assert t.scaled(1.0) is t


def test_generated_track_round_trips_through_json(tmp_path):
    from sim.track import Track, load_track
    a = load_track("board:5")
    a.center_line = False
    a.to_json(tmp_path / "b.json")
    b = Track.from_json(tmp_path / "b.json")
    assert (b.style, b.floor, b.center_line) == (a.style, a.floor, a.center_line)
    assert np.allclose(b.sheet_cm, a.sheet_cm)
    assert abs(b.length - a.length) < 0.01 * a.length          # resampled at 1 cm: the count may differ
    closed = np.vstack([a.points, a.points[:1]])
    dense = np.concatenate([closed[:-1] + (closed[1:] - closed[:-1]) * f for f in np.linspace(0, 1, 10, endpoint=False)])
    d = np.linalg.norm(b.points[:, None, :] - dense[None, :, :], axis=2).min(axis=1)
    assert d.max() < 0.3                                  # distance to the original line
    near = np.linalg.norm(b.points[:, None, :] - a.points[None, :, :], axis=2).argmin(axis=1)
    assert np.abs(b.widths - a.widths[near]).max() < 0.3


def test_load_track_finds_a_saved_title_and_a_file(tmp_path, monkeypatch):
    from sim import library
    monkeypatch.setattr(library, "TRACKS_HOME", tmp_path)
    path = library.save(load_track("board:4"), "עקומה S", tmp_path)
    assert load_track("עקומה S").name == "עקומה S"
    assert load_track(str(path)).name == "עקומה S"
    with pytest.raises(ValueError, match="saved"):
        load_track("no such title")


def test_the_real_mat_race_starts_on_a_straight():
    # its first control point is in a corner at the mat's edge: the car saw only the floor
    # beyond and never moved (2026-12-20)
    import math
    t = load_track("real_mat")
    h0 = t.pose_at(t.start_cm)[2]
    turn = max(abs(math.remainder(t.pose_at(t.start_cm + d)[2] - h0, 2 * math.pi)) for d in range(0, 41, 2))
    assert math.degrees(turn) < 5.0
