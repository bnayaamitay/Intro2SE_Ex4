"""The camera lens: K and distortion, saved and loaded (core/lens.py)."""

import math

import numpy as np
import pytest

from core.lens import Lens, load_lens, save_lens

K = np.array([[600.0, 0.0, 640.0], [0.0, 600.0, 360.0], [0.0, 0.0, 1.0]])
BARREL = np.array([-0.3, 0.1, 0.0, 0.0, 0.0])


def lens(dist=BARREL):
    return Lens((1280, 720), K.copy(), np.asarray(dist, float), 0.4)


def grid():
    xs, ys = np.meshgrid(np.linspace(100, 1180, 9), np.linspace(80, 640, 5))
    return np.stack([xs.ravel(), ys.ravel()], axis=1)


def test_distort_and_undistort_are_inverse():
    px = grid()
    assert np.allclose(lens().undistort(lens().distort(px)), px, atol=0.05)


def test_barrel_distortion_pulls_corners_in():
    corner = np.array([[1180.0, 640.0]])
    raw = lens().distort(corner)[0]
    assert np.hypot(*(raw - (640, 360))) < np.hypot(*(corner[0] - (640, 360)))


def test_scaled_halves_K_and_keeps_dist():
    s = lens().scaled(640, 360)
    assert s.size == (640, 360)
    assert np.allclose(s.K[:2], K[:2] / 2) and np.allclose(s.K[2], K[2])
    assert np.allclose(s.dist, BARREL)


def test_save_and_load_round_trip(tmp_path):
    path = tmp_path / "camera_lens.json"
    save_lens(lens(), path)
    back = load_lens(path)
    assert back.size == (1280, 720) and back.rms_px == pytest.approx(0.4)
    assert np.allclose(back.K, K) and np.allclose(back.dist, BARREL)


def test_missing_file_is_none(tmp_path):
    assert load_lens(tmp_path / "camera_lens.json") is None


def test_damaged_file_names_it(tmp_path):
    path = tmp_path / "camera_lens.json"
    path.write_text('{"size": [1280, 720], "K": "oops"}')
    with pytest.raises(ValueError, match="camera_lens"):
        load_lens(path)


@pytest.mark.parametrize("size, fx, fy", [((0, 720), 600.0, 600.0), ((1280, 720), 0.0, 600.0),
                                           ((1280, 720), 600.0, -600.0)])
def test_a_lens_with_no_size_or_focal_length_is_not_loaded(tmp_path, size, fx, fy):
    from core.lens import lens_to_dict
    import json
    d = lens_to_dict(lens())
    d["size"], d["K"][0][0], d["K"][1][1] = list(size), fx, fy
    path = tmp_path / "camera_lens.json"
    path.write_text(json.dumps(d))
    with pytest.raises(ValueError, match="camera_lens"):
        load_lens(path)


def test_an_unreadable_file_is_a_value_error_naming_it(tmp_path):
    path = tmp_path / "camera_lens.json"
    path.mkdir()                                       # there, but cannot be read as a file
    with pytest.raises(ValueError, match="camera_lens"):
        load_lens(path)


def test_no_distortion_max_radius_is_the_corner():
    assert lens(np.zeros(5)).max_radius == pytest.approx(math.hypot(640, 360) / 600, rel=1e-3)


# --- a lens whose polynomial turns back inside the frame (a fit with thin corners) ---------

FOLDING = np.array([-0.35, 0.15, 0.0, 0.0, -0.03])
KF = np.array([[300.0, 0.0, 640.0], [0.0, 300.0, 360.0], [0.0, 0.0, 1.0]])


def folding():
    return Lens((1280, 720), KF.copy(), FOLDING.copy(), 0.6)


def test_max_radius_stops_before_the_fold():
    r = np.linspace(0.01, 3.0, 3000)
    k1, k2, _, _, k3 = FOLDING
    slope = 1 + 3 * k1 * r**2 + 5 * k2 * r**4 + 7 * k3 * r**6
    fold = r[np.argmax(slope <= 0)]
    assert folding().max_radius <= fold + 1e-3


def test_a_folding_lens_is_found_wrong():
    assert folding().problem() is not None
    assert lens().problem() is None


def test_a_folding_lens_is_not_loaded(tmp_path):
    path = tmp_path / "camera_lens.json"
    save_lens(folding(), path)
    with pytest.raises(ValueError, match="camera_lens"):
        load_lens(path)


def test_points_beyond_the_field_are_pushed_out_not_folded_in():
    l = lens(np.array([-0.3, 0.1, 0.0, 0.0, -0.01]))       # healthy in the frame, turns back at r 2.28
    assert l.problem() is None
    c = np.array([640.0, 360.0])
    edge = l.max_radius * 600.0
    far = c + np.array([[edge * 1.5, 0.0], [edge * 3.0, 0.0], [0.0, edge * 2.0]])
    raw = l.distort(far)
    assert (np.hypot(*(raw - c).T) > np.hypot(640, 360) * 0.95).all()          # at or beyond the frame's edge
    assert np.hypot(*(raw[1] - c)) > np.hypot(*(raw[0] - c))                    # farther stays farther
