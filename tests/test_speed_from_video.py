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


# --- straight frames only, the seconds behind each speed, and the response to a change ------

def test_frames_while_turning_are_left_out():
    # in a turn the dashes slide sideways and turn: the forward shift is not the speed
    times = np.arange(10) * 0.1
    wheels = [50] * 5 + [90] * 5
    shifts = [None] + [0.3] * 4 + [0.1] * 5
    assert speed_per_command(times, [30] * 10, shifts, wheels=wheels, max_wheel_off=10) == {30: pytest.approx(3.0)}


def test_speed_table_gives_the_seconds_behind_each_speed():
    from tools.speed_from_video import speed_table
    times = np.arange(11) * 0.1
    table = speed_table(times, [30] * 11, [None] + [0.3] * 10)
    assert table[30][0] == pytest.approx(3.0) and table[30][1] == pytest.approx(1.0)


def _step_run(v1=20.0, tau=0.5, delay=0.2, fps=25, before_s=2.0, after_s=4.0):
    """0 % for before_s, then 50 %: the speed rises as 1 - exp(-t / tau) after a pure delay."""
    dt = 1 / fps
    times = np.arange(0, before_s + after_s, dt)
    commands = [0.0 if t < before_s - 1e-9 else 50.0 for t in times]
    speeds = [0.0 if t < before_s + delay else v1 * (1 - np.exp(-(t - before_s - delay) / tau)) for t in times]
    shifts = [None] + [v * dt for v in speeds[1:]]
    return times, commands, shifts


def test_the_response_to_a_change_gives_its_delay_and_build_up():
    from tools.speed_from_video import responses
    times, commands, shifts = _step_run()
    r, = responses(times, commands, shifts, {0: 0.0, 50: 20.0}, smooth=1)
    assert (r.from_pct, r.to_pct) == (0, 50)
    assert r.t10 == pytest.approx(0.2 + 0.5 * np.log(1 / 0.9), abs=0.05)   # the delay, and a little rise
    assert r.t63 == pytest.approx(0.2 + 0.5, abs=0.05)                       # delay + time constant
    assert r.t90 == pytest.approx(0.2 + 0.5 * np.log(10), abs=0.05)


def test_a_change_that_never_gets_there_has_no_times():
    from tools.speed_from_video import responses
    times, commands, shifts = _step_run(after_s=0.4)
    r, = responses(times, commands, shifts, {0: 0.0, 50: 20.0}, smooth=1)
    assert r.t90 is None


def test_slowing_down_is_a_response_too():
    from tools.speed_from_video import responses
    times, commands, shifts = _step_run()
    down = [50.0 if c == 0.0 else 0.0 for c in commands]
    v = [None] + [(20.0 * 0.04 - s) for s in shifts[1:]]          # 20 cm/s falling to 0
    r, = responses(times, down, v, {0: 0.0, 50: 20.0}, smooth=1)
    assert (r.from_pct, r.to_pct) == (50, 0) and r.t63 == pytest.approx(0.7, abs=0.05)


def test_a_change_to_a_speed_not_measured_gives_no_response():
    from tools.speed_from_video import responses
    times, commands, shifts = _step_run()
    assert responses(times, commands, shifts, {0: 0.0}, smooth=1) == []
