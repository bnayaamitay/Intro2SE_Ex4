import math, time, cv2, numpy as np, pytest
from tests.traced_world import traced_params as Params
from driver.birdseye import BirdsEye
from driver.driver import Driver
from driver.overlay import draw
from driver.lane import Confidence
from tests.synth import make_bev, render_frame

P = Params()

def frame(**kw):
    return render_frame(make_bev(P, **kw), BirdsEye(P, P.calibration()))

def drive(d, img, n=10):
    r = None
    for i in range(n):
        r = d.step(img, i / 25)
    return r

def test_straight_road_drives_straight():
    r = drive(Driver(P), frame())
    assert r.confidence == Confidence.BOTH_EDGES
    assert r.command.wheel == pytest.approx(50, abs=2) and r.command.speed > 0

def test_right_curve_steers_right():
    R = 50.0
    r = drive(Driver(P), frame(center_cm=lambda f: R - math.sqrt(max(R * R - (f - 8) ** 2, 0))))
    assert r.command.wheel > 52

@pytest.mark.parametrize("size", [(848, 478), (1920, 1080), (360, 640)])
def test_any_input_size(size):
    big = cv2.resize(frame(), size)
    r = drive(Driver(P), big)
    assert r.confidence != Confidence.LOST
    xs, ys = r.center_image[:, 0], r.center_image[:, 1]
    assert 0 <= xs.min() and xs.max() < size[0] and 0 <= ys.min() and ys.max() < size[1]
    out = draw(big, r)
    assert out.shape == big.shape and not np.shares_memory(out, big)

def test_overlay_draws_yellow_center():
    img = frame(); r = drive(Driver(P), img)
    out = draw(img, r)
    yellow = (out[:, :, 0] < 60) & (out[:, :, 1] > 200) & (out[:, :, 2] > 200)
    assert yellow.sum() > 100

def test_real_time_budget():
    d, img = Driver(P), cv2.resize(frame(), (1920, 1080))
    drive(d, img, 5)
    t0 = time.perf_counter(); drive(d, img, 50)
    assert (time.perf_counter() - t0) / 50 < 0.040      # 25 frames per second

@pytest.mark.parametrize("size", [(640, 360), (1920, 1080)])
@pytest.mark.parametrize("curve", [None, lambda f: 50.0 - math.sqrt(max(50.0 ** 2 - (f - 8) ** 2, 0))])
def test_target_image_lies_on_the_center_line(size, curve):
    img = cv2.resize(frame(center_cm=curve) if curve else frame(), size)
    r = drive(Driver(P), img)
    assert r.target_image is not None
    x, y = r.target_image
    assert 0 <= x < size[0] and 0 <= y < size[1]
    gap = np.hypot(*(r.center_image - np.array([x, y])).T).min()
    assert gap < 0.015 * size[0]

def test_no_target_image_when_the_lane_is_lost():
    r = drive(Driver(P), np.zeros((360, 640, 3), np.uint8))
    assert r.confidence == Confidence.LOST and r.target_image is None

def test_no_target_image_when_the_steering_point_is_outside_the_frame(monkeypatch):
    from dataclasses import replace
    d = Driver(P)
    real = d.lane_finder.find
    monkeypatch.setattr(d.lane_finder, "find", lambda bev, valid: replace(real(bev, valid), target_cm=(60.0, 18.0)))
    r = d.step(frame(), 0.0)
    assert r.confidence != Confidence.LOST and r.target_image is None
    draw(frame(), r)


def test_driver_passes_can_reverse():
    assert Driver(P, can_reverse=False).controller.can_reverse is False
    assert Driver(P).controller.can_reverse is True
