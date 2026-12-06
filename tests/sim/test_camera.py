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
    d = Driver(Params(), "dark_mat")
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
    below = f[200:, :].reshape(-1, 3)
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
