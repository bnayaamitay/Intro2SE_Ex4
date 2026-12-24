"""A track whose lines were traced as they are drawn (Track.left_line and right_line, dashes, marks),
and the surface the car drives on: the real mat (2026-12-24)."""
import dataclasses

import numpy as np
import pytest

from core import car_specs
from core.controls import Command
from sim import library
from sim.car import Car, CarState
from sim.draw import render_texture
from sim.params import SimParams
from sim.race import Race
from sim.track import Track, load_track, oval_track

QUIET = SimParams(effects=False, steer_offset_max_deg=0.0, speed_noise=0.0)


def box_track(**changes) -> Track:
    """A round center line of 20 cm radius between two drawn squares: 60 cm across outside
    (the road's outer corners are far from the center line), 24 cm inside."""
    a = np.linspace(0, 2 * np.pi, 48, endpoint=False)
    t = Track.from_control_points("box", np.c_[40 + 20 * np.cos(a), 40 + 20 * np.sin(a)], 16.0, "white_paper", (80, 80), "tiles")
    square = lambda half: np.array([[40 - half, 40 - half], [40 + half, 40 - half], [40 + half, 40 + half], [40 - half, 40 + half]], float)
    return dataclasses.replace(t, left_line=square(30.0), right_line=square(12.0),
                               dashes=[np.array([[60.0, 38.0], [60.0, 42.0]])],
                               marks=[((40, 40, 200), np.array([[2.0, 2.0], [6.0, 2.0], [4.0, 6.0]]))], **changes)


def spot(track, x, y):
    return track.locate(np.array([x, y]))[0]


def test_without_drawn_lines_the_edges_are_half_the_width_away():
    t = oval_track()
    assert t.edge_cm(5, 1.0) == t.edge_cm(5, -1.0) == t.half_width_at(5)


def test_a_drawn_line_is_as_far_as_it_is_drawn():
    t = box_track()                                          # drives clockwise: left is outside
    side, corner = spot(t, 60, 40), spot(t, 40 + 20 * np.sqrt(0.5), 40 + 20 * np.sqrt(0.5))
    assert t.edge_cm(side, -1.0) == pytest.approx(10.0, abs=0.2)
    assert t.edge_cm(side, 1.0) == pytest.approx(8.0, abs=0.2)
    # the center line's points are 1 cm apart, so the nearest one looks up to 1.4 degrees past the corner
    assert t.edge_cm(corner, -1.0) == pytest.approx(30 * np.sqrt(2) - 20, abs=0.8)
    assert t.edge_cm(corner, 1.0) == pytest.approx(20 - 12 * np.sqrt(2), abs=0.4)


def test_the_car_may_use_the_whole_drawn_corner():
    t = box_track()
    r = Race(t, QUIET, control=lambda res: Command.stop())
    r.place(40 + 24.0, 40 + 24.0, 3 * np.pi / 4)             # 34 cm from the middle: past half the width, inside the drawn corner
    assert not r.step().off_track
    r.place(40 + 29.5, 40 + 29.5, 3 * np.pi / 4)             # over the outer corner
    assert r.step().off_track


def test_drawn_tracks_round_trip_scale_and_load_from_a_file(tmp_path):
    t = box_track(surface="mat")
    path = tmp_path / "box.json"
    t.to_json(path)
    u = Track.from_json(path)
    assert np.allclose(u.left_line, t.left_line) and np.allclose(u.right_line, t.right_line)
    assert len(u.dashes) == 1 and np.allclose(u.dashes[0], t.dashes[0]) and u.surface == "mat"
    assert u.marks[0][0] == (40, 40, 200) and np.allclose(u.marks[0][1], t.marks[0][1])
    assert np.allclose(library.load(path)[0].left_line, t.left_line)
    big = t.scaled(2.0)
    assert np.allclose(big.left_line, 2 * t.left_line) and np.allclose(big.dashes[0], 2 * t.dashes[0])
    assert np.allclose(big.marks[0][1], 2 * t.marks[0][1]) and big.surface == "mat"
    assert big.edge_cm(spot(big, 120, 80), -1.0) == pytest.approx(20.0, abs=0.4)


@pytest.mark.parametrize("field, value, word", [("left_line", [[1, 2], [3]], "left_line"), ("dashes", [[1, 2]], "dashes"),
                                                ("surface", "ice", "surface"), ("marks", [{"bgr": [1, 2]}], "marks")])
def test_a_damaged_drawn_track_is_refused_by_name(tmp_path, field, value, word):
    import json
    box_track().to_json(tmp_path / "bad.json")
    d = json.loads((tmp_path / "bad.json").read_text(encoding="utf-8"))
    d[field] = value
    (tmp_path / "bad.json").write_text(json.dumps(d), encoding="utf-8")
    with pytest.raises(library.TrackFileError, match=word):
        library.load(tmp_path / "bad.json")


def test_the_lines_are_drawn_where_they_were_traced():
    tex = render_texture(box_track(), 8.0, seed=1)
    grey = lambda x, y: int(tex.image[tuple(np.round(tex.world_to_px((x, y))).astype(int)[::-1])].mean())
    assert grey(70, 40) < 90 and grey(69.6, 69.6) < 90 and grey(52, 40) < 90      # outer side, outer corner, inner side
    assert grey(60, 40) < 90 and grey(60, 45) > 180                              # the one dash, and none where none was traced
    assert grey(40 + 28 * np.sqrt(0.5), 40 + 28 * np.sqrt(0.5)) > 180            # nothing at half the width
    assert abs(int(tex.image[tuple(np.round(tex.world_to_px((4, 3))).astype(int)[::-1])][2]) - 200) < 12   # the mark's red


# --- the real mat, and the car on it ---------------------------------------------------------------

def test_the_real_mat_is_drawn_as_traced():
    t = load_track("real_mat")
    assert t.surface == "mat" and 50 <= len(t.dashes) <= 58
    lengths = [np.linalg.norm(d[-1] - d[0]) for d in t.dashes]
    assert 2.5 < np.median(lengths) < 4.5
    out = np.array([t.edge_cm(i, -1.0) for i in range(len(t.points))])
    inn = np.array([t.edge_cm(i, 1.0) for i in range(len(t.points))])
    road = out + inn
    assert 11.0 < np.median(road) < 13.0                      # tape on the mat: 11-13 cm (2026-12-15)
    assert out.max() > np.median(out) + 1.5                   # its outer corners are nearly square
    assert (out > 3.5).all() and (inn > 3.5).all()


def test_the_car_on_the_mat_drives_as_measured():
    # phone videos of five drives, 2026-12-22/23: 7.06 % straight 4.3-6.4 cm/s, full lock at 6.05 % 12-15 deg/s
    def run(wheel, pct, surface):
        c = Car(dataclasses.replace(QUIET), CarState(0, 0, 0), np.random.default_rng(0), surface)
        for _ in range(100):
            c.step(Command(wheel, pct), 0.05)
        h = c.state.heading
        for _ in range(20):
            c.step(Command(wheel, pct), 0.05)
        return c.state.speed, np.degrees(c.state.heading - h)
    straight, _ = run(50, 7.06, "mat")
    assert 4.3 <= straight <= 6.4 and run(50, 7.06, "tiles")[0] == pytest.approx(car_specs.speed_cm_s(7.06), rel=0.02)
    speed, rate = run(100, 6.05, "mat")
    assert 2.4 <= speed <= 3.1 and 12.0 <= rate <= 15.5
    speed, rate = run(0, 6.05, "mat")
    assert 2.5 <= speed <= 3.6 and -16.0 <= rate <= -9.0


@pytest.mark.parametrize("wheel, radius", [(100, 11.8), (0, 16.3)])
def test_full_lock_circles_on_the_mat_are_as_wide_as_measured(wheel, radius):
    c = Car(dataclasses.replace(QUIET), CarState(0, 0, 0), np.random.default_rng(0), "mat")
    for _ in range(100):
        c.step(Command(wheel, 6.05), 0.05)
    a, h = (c.state.x, c.state.y), c.state.heading
    for _ in range(100):
        c.step(Command(wheel, 6.05), 0.05)
    turn = c.state.heading - h
    chord = np.hypot(c.state.x - a[0], c.state.y - a[1])
    assert chord / (2 * abs(np.sin(turn / 2))) == pytest.approx(radius, abs=0.3)


def test_a_race_puts_the_car_on_its_tracks_surface():
    assert Race(load_track("real_mat"), QUIET).car.surface == "mat"
    assert Race(oval_track(), QUIET).car.surface == "tiles"


def test_surfaces_scale_the_table_and_unknown_ones_are_refused():
    assert car_specs.speed_cm_s(7.0, "mat") == pytest.approx(7.0 * car_specs.MAT_SPEED_SHARE)
    assert car_specs.speed_cm_s(-7.0, "mat") == -car_specs.speed_cm_s(7.0, "mat")
    lock = car_specs.turn_speed_cm_s(6.05, car_specs.MAX_STEER_DEG, surface="mat")
    assert lock == pytest.approx(car_specs.speed_cm_s(6.05, "mat") * car_specs.MAT_FULL_LOCK_SHARE[0])
    with pytest.raises(ValueError, match="ice"):
        car_specs.speed_cm_s(5.0, "ice")
