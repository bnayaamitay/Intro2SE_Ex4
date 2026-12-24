"""The simulated camera through the car's measured lens and mount (SimParams.lens, cam_yaw_deg)."""
import dataclasses

import cv2
import numpy as np
import pytest

from core import car_specs
from core.lens import load_lens
from driver.birdseye import BirdsEye
from driver.camera import Mount, car_calibration, floor_to_pixel, pinhole
from driver.params import Params
from sim.camera import Camera
from sim.car import CarState
from sim.draw import Texture
from sim.params import SimParams, load_sim_params, real_car_params
from sim.race import Race
from sim.track import load_track

CLEAN = dict(effects=False)


def floor_with(points_cm, ppc=16.0, size_cm=80.0):
    """A white floor with a black dot of 1 cm at each (x, y); the world's middle at (0, 0)."""
    n = int(size_cm * ppc)
    tex = Texture(np.full((n, n, 3), 255, np.uint8), ppc, (-size_cm / 2, -size_cm / 2), (255, 255, 255))
    for x, y in points_cm:
        c, r = tex.world_to_px((x, y))
        cv2.circle(tex.image, (int(round(c)), int(round(r))), int(0.5 * ppc), (0, 0, 0), -1)
    return tex


def look(sim, right_cm, ahead_cm):
    """Where the camera of a car at the origin, heading +x, sees a dot at (right, ahead) of the camera."""
    x = car_specs.CAMERA_TO_REAR_AXLE_CM + ahead_cm
    frame, bare = (Camera(sim, floor_with(dots), np.random.default_rng(0)).clean(CarState(0.0, 0.0, 0.0))
                   for dots in ([(x, right_cm)], []))
    dark = cv2.cvtColor(cv2.absdiff(frame, bare), cv2.COLOR_BGR2GRAY).astype(float)
    dark[dark < 60] = 0
    rows, cols = np.nonzero(dark)
    w = dark[rows, cols]
    return (cols * w).sum() / w.sum(), (rows * w).sum() / w.sum()


@pytest.mark.parametrize("right, ahead", [(0.0, 12.0), (-6.0, 12.0), (7.0, 15.0), (3.0, 25.0)])
@pytest.mark.parametrize("yaw, roll", [(0.0, 0.0), (2.0, 0.0), (0.0, 1.3), (1.0, -3.0)])
def test_a_floor_point_is_where_the_drivers_model_says(right, ahead, yaw, roll):
    sim = real_car_params(cam_yaw_deg=yaw, cam_roll_deg=roll, horizon_row=196.0, **CLEAN)
    lens = load_lens()
    fx, fy, cx, cy = pinhole(lens)
    flat = floor_to_pixel(right, ahead, Mount(196.0, yaw, roll), fx, cx, sim.cam_height_cm, fy, cy)
    want = lens.scaled(640, 360).distort(np.array([flat]))[0]
    assert np.hypot(*(np.array(look(sim, right, ahead)) - want)) < 1.0


def test_the_drivers_birds_eye_view_of_it_is_true():
    dots = [(-5.0, 12.0), (5.0, 12.0), (-5.0, 25.0), (5.0, 25.0)]
    sim = real_car_params(**CLEAN)
    tex = floor_with([(car_specs.CAMERA_TO_REAR_AXLE_CM + z, x) for x, z in dots])
    frame = Camera(sim, tex, np.random.default_rng(0)).clean(CarState(0.0, 0.0, 0.0))
    p = Params()
    be = BirdsEye(p, car_calibration(Mount(sim.horizon_row, sim.cam_yaw_deg, sim.cam_roll_deg), load_lens(), sim.cam_height_cm))
    dark = 255.0 - cv2.cvtColor(be.warp(frame)[0], cv2.COLOR_BGR2GRAY).astype(float)
    for x, z in dots:
        c, r = be.width_px / 2 + x * be.px_per_cm, be.forward_cm_to_row(z)
        r0, c0 = int(r) - 10, int(c) - 10
        part = dark[r0:r0 + 21, c0:c0 + 21]
        rows, cols = np.nonzero(part > 60)
        assert abs(cols.mean() + c0 - c) < 0.3 * be.px_per_cm and abs(rows.mean() + r0 - r) < 0.6 * be.px_per_cm


def test_without_the_lens_the_picture_is_the_pinholes():
    a, b = SimParams(**CLEAN), dataclasses.replace(SimParams(**CLEAN), lens=False, cam_yaw_deg=0.0)
    tex = floor_with([(15.0, 3.0)])
    s = CarState(0.0, 0.0, 0.3)
    assert np.array_equal(Camera(a, tex, np.random.default_rng(0)).clean(s), Camera(b, tex, np.random.default_rng(0)).clean(s))
    assert SimParams().lens is False


def test_the_race_gives_the_driver_the_lens_and_the_mount():
    r = Race(load_track("real_mat"), real_car_params(cam_yaw_deg=1.5, cam_roll_deg=-2.0, horizon_row=195.0, **CLEAN))
    want = car_calibration(Mount(195.0, 1.5, -2.0), load_lens(), r.sim.cam_height_cm)
    assert r.driver.birdseye.near_cm == BirdsEye(Params(), want).near_cm
    probe = np.random.default_rng(0).integers(0, 255, (360, 640, 3), dtype=np.uint8)
    assert np.array_equal(r.driver.birdseye.warp(probe)[0], BirdsEye(Params(), want).warp(probe)[0])


def test_the_real_cars_settings():
    sim = real_car_params(video_delay_frames=3)
    assert sim.lens and sim.cam_height_cm == car_specs.LENS_CAMERA_HEIGHT_CM and sim.video_delay_frames == 3
    assert sim.cam_roll_deg == car_specs.CAMERA_ROLL_DEG       # it leans as the real one


def test_the_shaken_picture_leans_as_the_still_one():
    """render() turns the picture once, by the lean and the bounce together."""
    sim = dataclasses.replace(real_car_params(cam_roll_deg=3.0), bounce_pitch_deg=0.0, bounce_roll_deg=0.0,
                              noise_std=0.0, motion_blur=0.0, vignette=0.0, brightness_jitter=0.0, exposure=1.0, jpeg_quality=100)
    tex, s = floor_with([(15.0, 3.0), (20.0, -4.0)]), CarState(0.0, 0.0, 0.0)
    shaken = Camera(sim, tex, np.random.default_rng(0)).render(s)
    still = {roll: Camera(dataclasses.replace(sim, effects=False, cam_roll_deg=roll), tex, np.random.default_rng(0)).clean(s)
             for roll in (3.0, 0.0)}
    off = {roll: int((cv2.absdiff(shaken, img)[230:].max(axis=2) > 60).sum()) for roll, img in still.items()}
    assert off[3.0] == 0 and off[0.0] > 50


def test_a_file_may_turn_the_camera_to_the_left(tmp_path):
    (tmp_path / "s.json").write_text('{"lens": true, "cam_yaw_deg": -1.9}', encoding="utf-8")
    sim = load_sim_params(tmp_path / "s.json")
    assert sim.lens is True and sim.cam_yaw_deg == -1.9


def test_a_window_on_the_real_mat_uses_the_real_car_and_on_others_the_defaults():
    from sim.session import Session
    assert Session("real_mat").sim == real_car_params() and Session("oval").sim == SimParams()
    assert Session("real_mat", SimParams(fps=10.0)).sim == SimParams(fps=10.0)
