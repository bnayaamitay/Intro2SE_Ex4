"""Speed per command from a recording: dashes followed in the bird's-eye view."""

import numpy as np
import pytest

from tools.speed_from_video import dash_shift_cm, speed_per_command


def test_shift_of_moved_dashes():
    prev = np.array([[0.0, 10.0], [0.3, 20.0], [-0.2, 30.0]])
    assert dash_shift_cm(prev, prev + [0.0, 0.5]) == pytest.approx(0.5)


def test_no_shift_without_matches():
    assert dash_shift_cm(np.array([[0.0, 10.0], [0.0, 20.0]]), np.zeros((0, 2))) is None


def test_speed_per_command_sums_distance():
    times = np.arange(10) * 0.1
    assert speed_per_command(times, [30] * 10, [None] + [0.3] * 9) == {30: pytest.approx(3.0)}


def test_frames_without_a_reading_are_left_out():
    times = np.arange(10) * 0.1
    shifts = [None, 0.3, None, 0.3, None, 0.3, None, 0.3, None, 0.3]
    assert speed_per_command(times, [30] * 10, shifts) == {30: pytest.approx(3.0)}


def test_frames_right_after_a_change_are_left_out():
    # the car answers late: just after the command changes it still moves at the old speed
    times = np.arange(20) * 0.1
    commands = [30] * 10 + [50] * 10
    shifts = [None] + [0.3] * 9 + [0.3] * 5 + [2.0] * 5
    assert speed_per_command(times, commands, shifts, settle_s=0.45)[50] == pytest.approx(20.0)


def test_the_recordings_camera_file_is_used(tmp_path):
    from driver.camera import Mount, car_calibration, save_camera
    from driver.params import Params
    from tools.speed_from_video import calibration_for
    video = tmp_path / "car_20261216_100000_original.mp4"
    save_camera(tmp_path / "car_20261216_100000_camera.json", Mount(196.0, -3.0), None)
    cal, note = calibration_for(str(video), None, Params(), "car")
    np.testing.assert_allclose(cal.image_points, car_calibration(Mount(196.0, -3.0)).image_points)
    assert "camera_json" in note.replace(".", "_") or "camera.json" in note


def test_without_a_camera_file_the_default_calibration_is_used(tmp_path):
    from driver.params import Params
    from tools.speed_from_video import calibration_for
    cal, note = calibration_for(str(tmp_path / "car_x_original.mp4"), None, Params(), "car")
    np.testing.assert_allclose(cal.image_points, Params().calibration("car").image_points)
    assert "no camera file" in note
