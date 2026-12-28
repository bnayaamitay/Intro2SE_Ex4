"""The car's yaw from the room above the horizon (driver/yaw.py), on synthetic frames: a
textured room drawn at known headings through the pinhole and through the car's lens."""
import dataclasses

import numpy as np
import pytest

from core import car_specs
from core.controls import Command
from core.lens import load_lens
from driver.camera import Mount, car_calibration
from driver.driver import Driver
from driver.params import load_params
from driver.yaw import CameraYaw, camera_model
from tests.synth import room_frame, room_panorama, room_rays

HORIZON = 193.0          # the mount measured on the car (2026-12-22 recordings: 192.7)


@pytest.fixture(scope="module", params=["pinhole", "lens"])
def camera(request):
    """(calibration, rays, room) of one camera."""
    lens = None
    if request.param == "lens":
        lens = load_lens()
        if lens is None:
            pytest.skip("no measured lens (core/camera_lens.json)")
    cal = car_calibration(Mount(horizon_row=HORIZON), lens)
    return cal, room_rays(cal.lens, HORIZON), room_panorama(seed=3)


def _yaw(cal, rays, room, a_deg, b_deg, dt=0.07, **frame_kw):
    """The yaw read between a frame at heading a_deg and one at b_deg."""
    yaw = CameraYaw(cal)
    assert yaw.update(room_frame(room, a_deg, rays, noise=2.0, seed=1, **frame_kw), dt) is None
    return yaw.update(room_frame(room, b_deg, rays, noise=2.0, seed=2, **frame_kw), dt)


def test_the_camera_model_is_the_calibrations():
    """The horizon row is where the A4 sheet's sides meet; without a lens the focal length comes
    from the sheet's near edge."""
    K, dist, horizon = camera_model(car_calibration(Mount(horizon_row=HORIZON)))
    assert horizon == pytest.approx(HORIZON, abs=0.3)
    assert K[0, 0] == pytest.approx(car_specs.FOCAL_PX, rel=0.01)
    assert not np.any(dist)
    lens = load_lens()
    if lens is not None:
        cal = car_calibration(Mount(horizon_row=HORIZON), lens)
        K, dist, horizon = camera_model(cal)
        assert horizon == pytest.approx(HORIZON, abs=0.3)
        assert np.allclose(K, cal.lens.K) and np.allclose(dist, cal.lens.dist)


@pytest.mark.parametrize("turn", [-5.0, -2.0, -0.5, 0.5, 2.0, 5.0])
def test_a_turn_reads_its_angle(camera, turn):
    """+ is a turn to the right: the room slides left."""
    cal, rays, room = camera
    assert _yaw(cal, rays, room, 10.0, 10.0 + turn) == pytest.approx(turn, abs=0.2)


def test_a_standing_car_has_not_turned(camera):
    cal, rays, room = camera
    assert abs(_yaw(cal, rays, room, 200.0, 200.0)) < 0.1


def test_the_floor_does_not_count(camera):
    """Below the horizon the view changes all the time (the road): it must not move the yaw."""
    cal, rays, room = camera
    rng = np.random.default_rng(5)
    yaw = CameraYaw(cal)
    yaw.update(room_frame(room, 90.0, rays, floor=rng.integers(0, 255, (360, 640)), noise=2.0, seed=1), 0.07)
    turned = yaw.update(room_frame(room, 91.0, rays, floor=rng.integers(0, 255, (360, 640)), noise=2.0, seed=2),
                        0.07)
    assert turned == pytest.approx(1.0, abs=0.2)


def test_a_plain_room_gives_no_yaw(camera):
    """The synthetic road frames (tests/synth.py render_frame) show a plain gray room; with video
    noise alone the match must not count."""
    cal, rays, _ = camera
    plain = np.full((500, 3600), 150, np.uint8)
    assert _yaw(cal, rays, plain, 0.0, 2.0) is None


def test_a_turn_faster_than_the_car_can_is_no_yaw(camera):
    """12 deg within one camera frame (1/30 s) is 360 deg/s: a mismatch, not the car (its full
    lock: 10-45 deg/s forward, up to 175 deg/s in reverse)."""
    cal, rays, room = camera
    assert _yaw(cal, rays, room, 0.0, 12.0, dt=0.02) is None
    assert _yaw(cal, rays, room, 0.0, 12.0, dt=0.1) == pytest.approx(12.0, abs=0.3)


def test_a_frame_that_came_early_still_reads_its_turn(camera):
    """The frame's time is when it arrived: 2 ms after the last one it still carries a whole camera
    frame's turn (run 221944: 0.40 deg in 0.002 s)."""
    cal, rays, room = camera
    assert _yaw(cal, rays, room, 0.0, 0.5, dt=0.002) == pytest.approx(0.5, abs=0.2)


def test_a_frame_after_a_video_gap_still_reads_the_turn(camera):
    """The car stands once its newest frame is 0.5 s old (sim/car_session.py), so the band reads the
    turn across a gap; past 2 s Auto ends (LONG_OUTAGE_S) and the frame gives no yaw."""
    cal, rays, room = camera
    yaw = CameraYaw(cal)
    yaw.update(room_frame(room, 0.0, rays, noise=2.0, seed=1), 0.07)
    assert yaw.update(room_frame(room, 9.0, rays, noise=2.0, seed=2), 1.5) == pytest.approx(9.0, abs=0.2)
    assert yaw.update(room_frame(room, 12.0, rays, noise=2.0, seed=3), 2.5) is None
    assert yaw.update(room_frame(room, 13.0, rays, noise=2.0, seed=4), 0.07) == pytest.approx(1.0, abs=0.2)


def test_a_failed_match_gives_no_yaw(camera, monkeypatch):
    """phaseCorrelate's peak can come back as NaN, or its shift blow up near a response of 0."""
    import driver.yaw
    cal, rays, room = camera
    for out in (((float("nan"), 0.0), float("nan")), ((float("nan"), 0.0), 0.9), ((-565.0, 340.0), -0.0)):
        monkeypatch.setattr(driver.yaw.cv2, "phaseCorrelate", lambda *a, out=out: out)
        assert _yaw(cal, rays, room, 0.0, 1.0) is None


@pytest.mark.parametrize("horizon", [185.0, 193.0, 200.0])
def test_the_band_lies_inside_the_frame(horizon):
    """For the car's mounts (horizon rows 189.7-194.4 measured) and beyond, through the lens too."""
    from driver.yaw import band_maps
    for lens in (None, load_lens()):
        K, dist, row = camera_model(car_calibration(Mount(horizon_row=horizon), lens))
        mx, my = band_maps(K, dist, row, 0.2)
        assert mx.min() >= 0 and mx.max() <= 639 and my.min() >= 0 and my.max() <= 359


def test_reset_forgets_the_last_frame(camera):
    cal, rays, room = camera
    yaw = CameraYaw(cal)
    yaw.update(room_frame(room, 0.0, rays), 0.07)
    yaw.reset()
    assert yaw.update(room_frame(room, 3.0, rays), 0.07) is None


def test_the_band_kept_for_the_next_frame_is_not_windowed(camera):
    """cv2.phaseCorrelate windows its inputs in place when the band needs no padding (0.28 deg a
    pixel: 250 x 72); the band kept for the next match must stay as it was."""
    cal, rays, room = camera
    yaw = CameraYaw(cal, deg_px=0.28)
    yaw.update(room_frame(room, 0.0, rays), 0.07)
    frame = room_frame(room, 1.0, rays)
    yaw.update(frame, 0.07)
    fresh = CameraYaw(cal, deg_px=0.28)
    fresh.update(frame, 0.07)                    # a first frame: kept, no match
    assert np.array_equal(yaw._prev, fresh._prev)


@pytest.mark.parametrize("deg, match, wheel, zero_match, counts", [
    (0.1, 0.3, 100.0, 0.5, False), (0.1, 0.3, 0.0, 0.5, False),     # at full lock, before a plain wall
    (0.1, 0.9, 100.0, 0.5, True),                                   # the car stands: a good match says so
    (3.0, 0.3, 100.0, 0.5, True),                                   # it turns
    (0.1, 0.3, 50.0, 0.5, True),                                    # straight on it does not turn, whatever the match
    (0.1, 0.3, 100.0, 0.0, True)])                                  # (the switch is off)
def test_at_full_lock_a_weak_match_does_not_say_that_the_car_stands(deg, match, wheel, zero_match, counts, monkeypatch):
    # 19 drives of 2026-12-26/27: false ones matched at 0.20 to 0.42, a car that stood at 0.82 to 1.0
    d = Driver(dataclasses.replace(load_params("params/classic_circle_step17.json"), yaw_zero_match=zero_match), "car")
    d.yaw.response = match
    monkeypatch.setattr(d.yaw, "update", lambda frame, dt=None: deg)
    frame = np.full((360, 640, 3), 128, np.uint8)
    seen = []
    for i in range(12):
        seen.append(d.step(frame, 0.04 * i, draw=False).yaw_deg)
        d.ran(Command(wheel, 11.3))
    assert seen[3] == deg                                           # the wheels have not answered yet
    assert seen[-1] == (deg if counts else None)
