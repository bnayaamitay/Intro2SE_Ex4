import copy
import hashlib

import numpy as np

from sim import library
from sim.draw import BORDER_CM, FLOORS, render_texture
from sim.track import load_track

NEW_FLOORS = ("light_wood", "beige_wood", "grey_wood", "dark_carpet", "light_tiles")


def _on_floor(name: str, floor: str):
    track = copy.copy(load_track(name))
    track.floor = floor
    return track


def _floor_band(tex) -> np.ndarray:
    """The pixels of the top 40 cm of the border: floor only, no sheet."""
    rows = int(40 * tex.ppc)
    return tex.image[:rows].reshape(-1, 3).astype(float)


def test_new_floors_exist():
    for name in NEW_FLOORS:
        assert name in FLOORS


def test_light_wood_matches_the_real_floor():
    band = _floor_band(render_texture(_on_floor("board:2000", "light_wood")))
    assert np.all(np.abs(np.median(band, axis=0) - (112, 116, 112)) <= 8)
    std = band.std(axis=0)
    assert np.all((std >= 6) & (std <= 22))


def test_beige_wood_matches_the_real_floor_in_warm_light():
    # the same floor in car_20261213_143821: the camera's white balance made it beige
    band = _floor_band(render_texture(_on_floor("board:2000", "beige_wood")))
    assert np.all(np.abs(np.median(band, axis=0) - (88, 102, 107)) <= 8)
    std = band.std(axis=0)
    assert np.all((std >= 6) & (std <= 22))


def test_the_stone_tiles_joints_lie_as_around_the_real_mat():
    """Measured in a phone video with the mat as the ruler: every 60 cm, at x -14.3 and y 2.3 on the sheet.
    The one at y 62.3 goes straight on from the bottom of the left U-turn, where the car took it for a road."""
    tex = render_texture(load_track("real_mat"), ppc=10.0)
    dark = tex.image.astype(int).sum(axis=2) < 0.8 * sum(FLOORS["stone_tiles"])
    col, row = (int(v) for v in tex.world_to_px((-30.0, -30.0)))          # only floor along this row and this column
    for seen, joints in ((dark[row], (-14.3, 45.7, 105.7)), (dark[:, col], (-57.7, 2.3, 62.3, 122.3))):
        at = np.flatnonzero(seen) / tex.ppc - BORDER_CM
        assert np.abs(at[:, None] - joints).min(axis=1).max() < 0.4 and np.abs(at[:, None] - joints).min(axis=0).max() < 0.1


def test_each_floor_is_drawn():
    for floor in FLOORS:
        tex = render_texture(_on_floor("board:2000", floor))
        band = _floor_band(tex)
        assert not np.any(np.all(band == 0, axis=1)), floor
        assert np.all(np.abs(np.median(band, axis=0) - FLOORS[floor]) <= 15), floor


def test_existing_floor_pictures_unchanged():
    # recorded on 2026-12-13 before the new floors were added; again on 2026-12-15, when the
    # board and A0 shapes changed on purpose
    for name, md5 in (("board:2000", "f8457fe0f052171916a7c3ddcaf6e719"),
                      ("random:2013", "54a23823a9b31f74255ce2377acdaf01")):
        assert hashlib.md5(render_texture(load_track(name)).image.tobytes()).hexdigest() == md5


def test_library_accepts_new_floor():
    d = {"name": "t", "style": "pink_paper", "floor": "light_wood", "sheet_cm": [100, 70],
         "width_cm": 12.0, "control_points": [[20, 20], [80, 20], [80, 50], [20, 50]]}
    assert library._field_problem(d) is None
    assert BORDER_CM > 40


def test_floor_override():
    plain, moved = load_track("board:2000"), load_track("board:2000@light_wood")
    assert moved.floor == "light_wood" and plain.floor == "wood"
    assert np.array_equal(moved.points, plain.points) and np.array_equal(moved.widths, plain.widths)
    assert moved.style == plain.style


def test_unknown_floor_lists_the_floors():
    import pytest
    with pytest.raises(ValueError, match="light_wood"):
        load_track("board:2000@lava")


def test_at_sign_in_a_saved_title(tmp_path, monkeypatch):
    from sim.track import oval_track
    monkeypatch.setattr(library, "TRACKS_HOME", tmp_path)
    library.save(oval_track(), "Me@home", tmp_path)
    assert load_track("Me@home").name == "Me@home"


def _sheet(tex, track):
    """The sheet's pixels, 1 cm in from its edge (paper, lines and dashes; no floor)."""
    (c0, r0), (c1, r1) = tex.world_to_px(np.array([[1.0, 1.0], [track.sheet_cm[0] - 1, track.sheet_cm[1] - 1]]))
    return tex.image[int(r0):int(r1), int(c0):int(c1)]


def test_another_floor_keeps_the_same_paper():
    for name in ("board:2000", "real_mat", "board:2007"):
        own = load_track(name)
        ref = _sheet(render_texture(own), own)
        for floor in FLOORS:
            moved = load_track(f"{name}@{floor}")
            assert np.array_equal(_sheet(render_texture(moved), moved), ref), (name, floor)


def test_another_floor_is_named_with_it():
    assert load_track("board:2000@light_wood").name == "board:2000@light_wood"
    assert load_track("board:2000@light_wood@tiles").name == "board:2000@tiles"
