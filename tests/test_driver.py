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


def test_reverse_cannot_be_switched_off():
    with pytest.raises(TypeError):
        Driver(P, can_reverse=False)


# --- the road the classic driver believes in (drawn like the simple driver's) -----------------

_R = 50.0
_ROADS = {
    "straight": dict(),
    "right": dict(center_cm=lambda f: _R - math.sqrt(max(_R * _R - (f - 8) ** 2, 0))),
    "left": dict(center_cm=lambda f: -(_R - math.sqrt(max(_R * _R - (f - 8) ** 2, 0)))),
    "offset": dict(center_cm=lambda f: 4.0),
}
# the classic driver's commands on these roads before it gave its road to the overlay (2026-12-16):
# drawing the road must not change the driving
_COMMANDS = {
    "straight": [50.0] * 8,
    "right": [52.28350754108986, 52.35451103386655, 52.39000456893458, 52.40774924769217,
              52.416621060385964, 52.42105683450042, 52.423274688429416, 52.424383607103024],
    "left": [43.59071329114296, 43.426448436223886, 43.344342469937715, 43.303296197371445,
             43.282774750634026, 43.27251445113842, 43.267384407545165, 43.26481941231041],
    "offset": [60.88863504033125] * 8,
}


@pytest.mark.parametrize("name", list(_ROADS))
def test_the_road_drawing_does_not_change_the_commands(name):
    d, img = Driver(P), frame(**_ROADS[name])
    cmds = [d.step(img, i / 25).command for i in range(8)]
    assert [c.wheel for c in cmds] == pytest.approx(_COMMANDS[name], abs=1e-6)
    assert [c.speed for c in cmds] == [3.0 * (i + 1) for i in range(8)]


def test_the_classic_driver_gives_the_road_it_believes_in():
    d = Driver(P)
    r = drive(d, frame(width_cm=30.0))
    road, bev = r.road, r.road_bev
    assert road is not None and bev is not None
    assert road.state == r.confidence.name == "BOTH_EDGES"
    assert len(road.left) == len(road.right) == len(road.seen) >= 2 and road.seen.all()
    assert (road.left[:, 0] < road.right[:, 0]).all()
    ppc, mid = d.birdseye.px_per_cm, d.birdseye.width_px / 2
    assert (bev.left[:, 0] - mid) / ppc == pytest.approx(np.full(len(bev.left), -15.0), abs=2.0)
    assert (bev.right[:, 0] - mid) / ppc == pytest.approx(np.full(len(bev.right), 15.0), abs=2.0)


def test_the_classic_driver_with_no_road_gives_an_empty_road():
    r = drive(Driver(P), np.zeros((360, 640, 3), np.uint8))
    assert r.road is not None and len(r.road.left) == 0 and r.road.state == "LOST"


def test_the_classic_drivers_road_is_drawn_as_a_band():
    from dataclasses import replace
    from driver.overlay import draw_center
    img = frame()
    r = drive(Driver(P), img)
    with_road, without = draw_center(img, r), draw_center(img, replace(r, road=None))
    assert (with_road != without).any(axis=2).sum() > 2000

@pytest.mark.parametrize("size", [(640, 360), (1920, 1080)])
def test_far_image_lies_on_the_center_line_beyond_the_target(size):
    img = cv2.resize(frame(), size)
    r = drive(Driver(P), img)
    assert r.far_image is not None and r.target_image is not None
    x, y = r.far_image
    assert y < r.target_image[1]                           # farther ahead: higher in the frame
    gap = np.hypot(*(r.center_image - np.array([x, y])).T).min()
    assert gap < 0.015 * size[0]

def test_no_far_image_when_the_lane_is_lost():
    r = drive(Driver(P), np.zeros((360, 640, 3), np.uint8))
    assert r.far_image is None

def test_road_band_stays_in_front_of_the_camera():
    # a center line running sideways along the bottom of the view (in a full-lock turn): its band
    # must not reach behind the camera, where the projection flips it up into the sky
    from dataclasses import replace
    d = Driver(P)
    est = d.lane_finder.find(*d.birdseye.warp(cv2.resize(frame(), (640, 360))))
    hpx, wpx = d.birdseye.height_px, d.birdseye.width_px
    sideways = np.stack([np.linspace(wpx * 0.3, wpx * 0.9, 30), np.full(30, hpx - 2.0)], axis=1)
    band = d._road_bev(replace(est, center_bev=sideways))
    for side in (band.left, band.right):
        assert side[:, 1].max() <= hpx and side[:, 1].min() >= 0


def test_a_dark_road_lowers_the_line_thresholds():
    # The hallway (run 190629): the frame came out dark, the pink road summed ~313 against ~474
    # in the room before, and the black lines differed from it by ~165, under the 180 needed.
    import dataclasses
    from driver.lines import line_mask
    p = dataclasses.replace(Params(), line_far_threshold=0.0)
    bev = np.full((40, 40, 3), (95, 82, 136), np.uint8)
    bev[:, 18:22] = (55, 40, 53)                         # a dark line, 165 from the road
    valid = np.ones((40, 40), bool)
    assert not line_mask(bev, valid, p)[:, 19].any()
    assert line_mask(bev, valid, dataclasses.replace(p, line_ref_brightness=450.0))[5:35, 19].all()
    bright = np.full((40, 40, 3), (147, 119, 208), np.uint8)
    bright[:, 18:22] = (120, 100, 170)                   # 84 from a bright road: no line either way
    assert not line_mask(bright, valid, dataclasses.replace(p, line_ref_brightness=450.0))[:, 19].any()
