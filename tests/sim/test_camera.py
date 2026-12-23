import numpy as np, pytest
from driver.driver import Driver
from driver.lane import Confidence
from driver.params import Params
from sim.camera import Camera
from sim.car import CarState
from sim.draw import render_texture
from sim.params import SimParams
from sim.track import Track

def straight(width=30.0):
    """A stadium: left straight x = 100 from y = 400 up to y = 100, then around."""
    up = np.c_[np.full(300, 100.0), np.linspace(400, 100, 300, endpoint=False)]
    a = np.linspace(np.pi, 2 * np.pi, 314, endpoint=False)
    top = np.c_[200 + 100 * np.cos(a), 100 + 100 * np.sin(a)]
    down = np.c_[np.full(300, 300.0), np.linspace(100, 400, 300, endpoint=False)]
    bottom = np.c_[200 + 100 * np.cos(a - np.pi), 400 + 100 * np.sin(a - np.pi)]
    pts = np.vstack([up, top, down, bottom])
    return Track("long", pts, np.full(len(pts), width), "white_paper", (400, 600), "tiles")

def drive_straight(lateral_cm, width=30.0):
    t = straight(width)
    cam = Camera(SimParams(effects=False), render_texture(t, 4.0, 0), np.random.default_rng(0))
    d = Driver(Params())                                           # the car camera, as simulated
    state = CarState(100.0 + lateral_cm, 400.0, -np.pi / 2)        # heading -y, on the left straight
    for k in range(5):
        r = d.step(cam.clean(state), k / 25)
    return r

def test_driver_sees_a_centred_straight_road():
    r = drive_straight(0.0)
    assert r.confidence != Confidence.LOST
    assert abs(r.center_offset) < 0.03
    assert r.lane.road_width_cm == pytest.approx(30.0, rel=0.08)

def test_driver_sees_the_car_shifted_right():
    r = drive_straight(5.0)                         # car 5 cm right of centre -> lane centre to the left
    assert r.center_offset < -0.05

def test_frame_shape_and_effects_change_pixels_deterministically():
    t = straight()
    tex = render_texture(t, 4.0, 0)
    s = CarState(100.0, 400.0, -np.pi / 2, speed=100.0)
    a = Camera(SimParams(), tex, np.random.default_rng(1)).render(s)
    b = Camera(SimParams(), tex, np.random.default_rng(1)).render(s)
    c = Camera(SimParams(), tex, np.random.default_rng(1)).clean(s)
    assert a.shape == (360, 640, 3) and a.dtype == np.uint8
    assert np.array_equal(a, b) and not np.array_equal(a, c)

def test_looking_off_the_texture_shows_floor_not_black():
    t = straight()
    tex = render_texture(t, 4.0, 0)
    far_away = CarState(-200.0, -200.0, -np.pi * 3 / 4)        # beyond the texture corner, facing out
    f = Camera(SimParams(effects=False), tex, np.random.default_rng(0)).clean(far_away)
    below = f[int(SimParams().horizon_row) + 15:, :].reshape(-1, 3)    # clear of the soft horizon
    assert np.all(np.abs(below.astype(int) - np.array(tex.floor_bgr)).max(axis=1) <= 40)

def test_render_is_fast_enough():
    import time
    t = straight(); tex = render_texture(t, 4.0, 0)
    cam = Camera(SimParams(), tex, np.random.default_rng(0))
    s = CarState(100.0, 400.0, -np.pi / 2, speed=80.0)
    cam.render(s)
    t0 = time.perf_counter()
    for _ in range(20): cam.render(s)
    assert (time.perf_counter() - t0) / 20 < 0.015              # spec target 5 ms; lenient for CI noise


def bouncing_camera(**kw):
    return Camera(SimParams(**kw), render_texture(straight(), 4.0, 0), np.random.default_rng(0))


def test_a_stopped_car_does_not_shake():
    cam = bouncing_camera()
    for _ in range(50):
        pitch, roll = cam.bounce(0.0)
    assert (pitch, roll) == (0.0, 0.0)


def test_bounce_is_smooth_not_a_new_random_tilt_every_frame():
    cam = bouncing_camera(bounce_pitch_deg=1.0, bounce_roll_deg=1.0)
    full = cam.p.max_speed_cm_s
    pitch = np.array([cam.bounce(full)[0] for _ in range(2000)])
    assert np.std(pitch) == pytest.approx(1.0, rel=0.2)             # the set size at full speed
    assert np.std(np.diff(pitch)) < 0.9 * np.std(pitch)              # neighbours are alike


def test_bounce_grows_with_speed():
    slow, fast = bouncing_camera(), bouncing_camera()
    s = [slow.bounce(0.2 * slow.p.max_speed_cm_s)[1] for _ in range(1000)]
    f = [fast.bounce(fast.p.max_speed_cm_s)[1] for _ in range(1000)]
    assert np.std(s) < 0.5 * np.std(f)


def test_driving_shake_is_like_the_real_videos():
    # frame-to-frame vertical jump of the picture above the horizon, as measured on the
    # reference FPV videos: median 0.1-0.3 px, 90% of frames up to 1.3-2.0 px
    import cv2
    from sim.race import Race
    from sim.track import load_track
    from sim.params import old_car_driver, old_speed_params
    # the old car, as the driver's closed-loop tests: the classic driver's speeds are still %
    # on the old table, and on the tile-measured one (2026-12-20) it drives at 29 cm/s, not 16
    race = Race(load_track("dark_mat"), old_speed_params(), params=old_car_driver(), seed=0)
    jumps, prev = [], None
    for k in range(200):
        g = cv2.cvtColor(race.step().frame, cv2.COLOR_BGR2GRAY)[20:170].astype(np.float32)
        if prev is not None and k > 10:
            jumps.append(abs(cv2.phaseCorrelate(prev, g)[0][1]))
        prev = g
    assert np.median(jumps) <= 0.4 and np.percentile(jumps, 90) <= 2.0


def test_no_two_frames_in_a_row_get_the_same_noise():
    """A noise picture drawn twice in a row is a still pattern above the horizon, where the
    camera's own yaw (driver/yaw.py) reads the car's turn: it locked onto it (in the hall, 6 of 240
    frames of a turn on the spot read near 0 deg)."""
    cam = Camera(SimParams(), render_texture(straight(), 4.0, 0), np.random.default_rng(0))
    picks = [cam._noise_index() for _ in range(400)]
    assert all(a != b for a, b in zip(picks, picks[1:]))
    assert set(picks) == set(range(len(cam.noise)))
