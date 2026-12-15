"""The car camera's model: horizon row, yaw and lens -> the A4 calibration (driver/camera.py)."""

import math

import numpy as np
import pytest

from core import car_specs
from core.lens import Lens
from driver.camera import Mount, car_calibration, floor_to_pixel, pitch_deg
from driver.params import Params

F, CX, H = car_specs.FOCAL_PX, 320.0, car_specs.CAMERA_HEIGHT_CM


def test_default_mount_without_lens_is_todays_calibration():
    np.testing.assert_allclose(car_calibration().image_points, Params().calibration("car").image_points, atol=1e-9)
    assert car_calibration().lens is None


def test_with_a_lens_the_camera_stands_at_its_height_seen_through_the_lens():
    # a ruler on the floor through the measured lens, and a photo beside a ruler: 3.1 cm (the
    # 3.0 cm of today's pinhole was measured in the picture the lens bends)
    assert car_specs.LENS_CAMERA_HEIGHT_CM == pytest.approx(3.1)
    K = np.array([[576.0, 0, 645.0], [0, 576.0, 351.0], [0, 0, 1]])
    lens = Lens((1280, 720), K, np.zeros(5), 0.3)
    np.testing.assert_allclose(car_calibration(lens=lens).image_points,
                               car_calibration(lens=lens, h_cm=3.1).image_points, atol=1e-9)
    np.testing.assert_allclose(car_calibration().image_points, car_calibration(h_cm=3.0).image_points,
                               atol=1e-9)


def test_yaw_right_moves_the_road_to_the_left():
    u, _ = floor_to_pixel(0.0, 1000.0, Mount(yaw_deg=2.0), F, CX, H)
    assert u == pytest.approx(CX - F * math.tan(math.radians(2.0)), abs=0.5)


def test_horizon_moves_far_points_down():
    _, v = floor_to_pixel(0.0, 1000.0, Mount(horizon_row=205.0), F, CX, H)
    assert v == pytest.approx(205.0, abs=1.0)


def test_with_a_lens_its_focal_length_and_centre_are_used():
    K = np.array([[700.0, 0, 660.0], [0, 700.0, 350.0], [0, 0, 1]])
    lens = Lens((1280, 720), K, np.zeros(5), 0.3)
    cal = car_calibration(lens=lens)
    near_left, near_right = cal.image_points[0], cal.image_points[1]
    assert (near_left[0] + near_right[0]) / 2 == pytest.approx(330.0, abs=0.05)    # centre 660 / 2
    assert near_right[0] - near_left[0] == pytest.approx(350.0 * 21.0 / 20.0, abs=0.1)
    assert cal.lens.size == (640, 360)


def test_pitch_is_shown_from_the_horizon_row():
    assert pitch_deg(Mount(horizon_row=180.0)) == pytest.approx(0.0)
    assert pitch_deg(Mount(horizon_row=180.0 + F * math.tan(math.radians(2.0)))) == pytest.approx(2.0, abs=1e-6)


def test_a_camera_file_round_trips(tmp_path):
    from driver.camera import load_camera, save_camera
    K = np.array([[610.0, 0, 640.0], [0, 610.0, 360.0], [0, 0, 1]])
    lens = Lens((1280, 720), K, np.array([-0.3, 0.1, 0, 0, 0]), 0.4)
    path = tmp_path / "car_x_camera.json"
    save_camera(path, Mount(horizon_row=204.5, yaw_deg=-1.25), lens)
    mount, back = load_camera(path)
    assert mount == Mount(horizon_row=204.5, yaw_deg=-1.25)
    assert np.allclose(back.K, K) and back.size == (1280, 720)
    save_camera(path, Mount(), None)
    assert load_camera(path) == (Mount(), None)
