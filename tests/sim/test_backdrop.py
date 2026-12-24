import time

import numpy as np
import pytest

from sim.backdrop import Stadium
from sim.params import SimParams, load_sim_params
from sim.race import Race
from sim.track import load_track


def test_view_has_the_requested_columns_and_rows():
    st = Stadium(2800, 180)
    cols = (np.arange(640) + 2500) % 2800                   # wraps around the 360 degrees
    view = st.view(cols, 0.0)
    assert view.shape == (180, 640, 3) and view.dtype == np.uint8


def test_same_time_same_picture_and_it_moves_over_time():
    st = Stadium(2800, 180)
    cols = np.arange(640)
    a, b, c = st.view(cols, 1.0), st.view(cols, 1.0), st.view(cols, 6.0)
    assert np.array_equal(a, b)
    assert (a != c).any(axis=2).mean() > 0.01               # clouds, flags or the crowd moved


def test_view_is_fast():
    st = Stadium(2800, 180)
    cols = np.arange(640)
    t0 = time.perf_counter()
    for k in range(50):
        st.view(cols, k / 25)
    assert (time.perf_counter() - t0) / 50 < 0.003


def test_the_background_does_not_change_what_the_driver_does():
    races = [Race(load_track("dark_mat"), SimParams(backdrop=b), seed=0) for b in ("stadium", "hall")]
    for _ in range(120):
        a, b = (r.step().result for r in races)
        assert a.command == b.command and a.lane.target_cm == b.lane.target_cm


def test_unknown_backdrop_is_a_clean_error(tmp_path):
    (tmp_path / "s.json").write_text('{"backdrop": "moon"}')
    with pytest.raises(ValueError, match="backdrop"):
        load_sim_params(tmp_path / "s.json")


@pytest.mark.parametrize("backdrop", ["stadium", "hall"])
def test_the_scene_turns_as_the_camera_sees_it(backdrop):
    """Each column above the horizon shows the azimuth the pinhole gives it, so the camera's own
    yaw (driver/yaw.py, turn_by_angle) reads the car's turn. Slid evenly across the view, the
    scene read 1.2-1.25x the turn."""
    import math

    from driver.params import Params
    from driver.yaw import CameraYaw
    from sim.camera import Camera
    from sim.car import CarState
    from sim.draw import render_texture
    from sim.race import DRIVER_CAMERA
    track, sim = load_track("real_mat"), SimParams(backdrop=backdrop)
    cam = Camera(sim, render_texture(track, sim.texture_px_per_cm, 1), np.random.default_rng(1))
    x, y, h = track.pose_at(track.start_cm)
    for turn in (1.0, -3.0):
        yaw = CameraYaw(Params().calibration(DRIVER_CAMERA))
        yaw.update(cam.clean(CarState(x, y, h)), 0.07)
        assert yaw.update(cam.clean(CarState(x, y, h + math.radians(turn))), 0.07) == pytest.approx(turn, rel=0.05)
