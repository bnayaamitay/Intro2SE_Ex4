"""The simple driver: the four stages and the ladder, frame by frame."""

import math

import numpy as np
import pytest

from core import car_specs
from core.controls import Command
from driver.birdseye import BirdsEye
from driver.lane import Confidence
from driver.params import Params
from driver.simple.driver import SimpleDriver
from driver.simple.params import SimpleParams
from driver.simple.points import LEFT
from tests.synth import STYLES, make_bev, render_frame

P = Params()
SP = SimpleParams()
BE = BirdsEye(P, P.calibration("car"))
DT = 0.05


def frame(**kw):
    """A camera frame of a synthetic road. Beyond the drawn scene render_frame shows a gray
    room, whose border would look like a line across the far end of the view: on the real
    floor the mat goes on, so the room takes the floor's color here."""
    kw.setdefault("width_cm", 12.0)
    kw.setdefault("line_cm", 0.6)
    kw.setdefault("outside", "surface")
    img = render_frame(make_bev(P, **kw), BE)
    img[(img == 150).all(axis=2)] = STYLES["dark"][0]
    return img


BLANK = frame(edges=(), dashes=False)


def drive(d, img, n=10, t0=0.0):
    r = None
    for i in range(n):
        r = d.step(img, t0 + i * DT)
    return r


def test_straight_road_drives_straight_and_fast():
    r = drive(SimpleDriver(P, "car"), frame())
    assert r.command.wheel == pytest.approx(50, abs=3)
    assert r.command.speed == pytest.approx(SimpleParams().max_speed)       # the cap
    assert r.road.state == "SEEN" and r.confidence == Confidence.BOTH_EDGES
    assert r.center_offset == pytest.approx(0.0, abs=0.05)


def test_curve_steers_toward_it():
    R = 30.0
    r = drive(SimpleDriver(P, "car"), frame(center_cm=lambda f: R - math.sqrt(max(R * R - f * f, 0.0))))
    assert r.command.wheel > 55


def test_memory_carries_a_blank_frame():
    d = SimpleDriver(P, "car")
    before = drive(d, frame(), 5)
    r = d.step(BLANK, 5 * DT)
    assert r.road.state == "MEMORY" and r.confidence == Confidence.LOST
    assert r.command.speed > 0 and r.command.wheel == pytest.approx(before.command.wheel, abs=5)
    assert len(r.road.left) > 0 and not r.road.seen.any()


def test_lost_long_enough_starts_the_ladder():
    d = SimpleDriver(P, "car")
    drive(d, frame(), 10)
    for i in range(200):
        r = d.step(BLANK, (10 + i) * DT)
        if r.command.speed < 0:
            break
    assert r.command.speed < 0 and r.road.state == "REWIND"


def test_black_frame_stops_and_draws_nothing():
    r = SimpleDriver(P, "car").step(np.zeros((360, 640, 3), np.uint8), 0.0)
    assert r.command == Command.stop() and r.road.state == "LOST"
    assert len(r.road.left) == 0 and r.target_image is None and r.center_offset is None


def test_road_view_borders_are_a_road_width_apart():
    r = drive(SimpleDriver(P, "car"), frame())
    gap = np.hypot(*(r.road_bev.right - r.road_bev.left).T)
    assert len(gap) > 10
    assert np.allclose(gap, SP.road_width_cm * P.bev_px_per_cm, atol=2)
    assert r.road_bev.seen.mean() > 0.9          # the nearest sliver may come from the memory
    assert {"left", "right", "dash"} <= set(r.road.points)
    assert len(r.road.points["dash"]) > 0


def test_forget_motion_clears_the_memory():
    d = SimpleDriver(P, "car")
    drive(d, frame(), 5)
    d.forget_motion(Command.stop())
    r = d.step(BLANK, 1.0)
    assert r.road.state == "LOST" and r.command == Command.stop()


def test_any_input_size():
    big = np.ascontiguousarray(np.kron(frame(), np.ones((3, 3, 1), np.uint8)))   # 1920 x 1080
    r = drive(SimpleDriver(P, "car"), big)
    xs, ys = r.road.left[:, 0], r.road.left[:, 1]
    assert r.road.state == "SEEN" and xs.max() > 640
    x, y = r.target_image
    assert 0 <= x < 1920 and 0 <= y < 1080


# --- turns: a road bending with radius R (+ right, - left), the car on its center ------------

def _arc_frame(r_signed):
    """A camera frame of a 12 cm road whose center is a circle of radius |r_signed| through
    the car's rear axle, tangent to the car (+ bends right)."""
    import cv2
    from driver.simple.path import cm_to_bev
    side, r = (1 if r_signed > 0 else -1), abs(r_signed)
    back = P.camera_to_rear_axle_cm
    surface, line = STYLES["dark"][0], STYLES["dark"][1]
    img = np.zeros((BE.height_px, BE.width_px, 3), np.uint8)
    img[:] = surface
    thick = max(1, round(0.6 * BE.px_per_cm))

    def arc(radius, a0, a1):
        a = np.linspace(a0, a1, 400)
        xy = np.stack([side * (r - radius * np.cos(a)), -back + radius * np.sin(a)], axis=1)
        return np.round(cm_to_bev(BE, xy)).astype(np.int32).reshape(-1, 1, 2)

    for radius in (r - 6.0, r + 6.0):
        cv2.polylines(img, [arc(radius, -0.3, math.pi * 0.9)], False, line, thick, cv2.LINE_AA)
    out = render_frame(img, BE)
    out[(out == 150).all(axis=2)] = surface
    return out


def _wheel_for_radius(r_signed):
    lock = P.max_steer_deg if r_signed > 0 else P.max_steer_left_deg
    deg = math.degrees(math.atan(P.wheelbase_cm / abs(r_signed)))
    return min(100.0, max(0.0, 50 + math.copysign(50 * deg / lock, r_signed)))


@pytest.mark.parametrize("r", [15.0, 20.0, 26.0, -20.0, -26.0])
def test_a_turn_seen_fresh_steers_into_it(r):
    """The outer edge of a turn crosses the car's line far ahead: it is still one edge, on
    one side (a fresh frame: no memory)."""
    cmd = SimpleDriver(P, "car").step(_arc_frame(r), 0.0).command
    assert cmd.wheel == pytest.approx(_wheel_for_radius(r), abs=15)


@pytest.mark.parametrize("r", [15.0, 20.0, -20.0])
def test_a_turn_after_a_straight_steers_into_it(r):
    """The memory still holds the straight road before the turn."""
    from driver.simple.path import Path
    d = SimpleDriver(P, "car")
    ys = np.arange(6.5, 30.0 + 1e-9, 0.5)
    d.memory.store(Path(np.stack([np.zeros(len(ys)), ys], axis=1), np.ones(len(ys), bool)))
    cmd = d.step(_arc_frame(r), 0.0).command
    assert cmd.wheel == pytest.approx(_wheel_for_radius(r), abs=15)


@pytest.mark.parametrize("r", [12.0, 15.0, -15.5])
def test_a_tight_turn_seen_fresh_is_not_fast(r):
    """No faster than the turn's own radius allows (the speed from sqrt(a * R)), even when
    the fit over a short view is straight."""
    from driver.simple.control import pct_for_speed
    sp = SimpleParams()
    cmd = SimpleDriver(P, "car", sp).step(_arc_frame(r), 0.0).command
    limit = max(sp.min_speed, pct_for_speed(math.sqrt(sp.lateral_accel_cm_s2 * abs(r))))
    assert cmd.speed <= limit + 3


# --- the road width, measured ---------------------------------------------------------------

def test_width_learned_from_both_edges():
    d = SimpleDriver(P, "car")
    drive(d, frame(width_cm=16.0, dashes=False), n=30)
    assert d.width.value == pytest.approx(16.0, abs=1.0)


def test_a_learned_width_centers_one_edge():
    """With the fixed 12 cm the left edge alone puts the center about 2 cm left."""
    d = SimpleDriver(P, "car")
    drive(d, frame(width_cm=16.0, dashes=False), n=30)
    d.step(frame(width_cm=16.0, edges=("left",), dashes=False), 30 * DT)
    assert abs(d._last_path.offset(np.array([[0.0, 12.0]]))[0]) <= 1.0


def test_width_stays_without_both_edges():
    d = SimpleDriver(P, "car")
    drive(d, frame(width_cm=16.0, edges=("left",), dashes=False), n=30)
    assert d.width.value == SP.road_width_cm


def test_width_learned_on_a_wide_road():
    d = SimpleDriver(P, "car")
    drive(d, frame(width_cm=22.0, dashes=False), n=60)
    assert d.width.value == pytest.approx(22.0, abs=1.5)


def test_forget_motion_keeps_the_width():
    d = SimpleDriver(P, "car")
    drive(d, frame(width_cm=16.0, dashes=False), n=30)
    w = d.width.value
    d.forget_motion(Command.stop())
    assert d.width.value == w


def test_the_path_is_moved_ahead_by_the_measured_camera_delay():
    from core.car_specs import CAMERA_DELAY_S
    from driver.simple.params import SimpleParams
    assert SimpleParams().delay_s == CAMERA_DELAY_S


def test_set_calibration_moves_where_the_road_is_seen():
    from driver.camera import Mount, car_calibration
    d = SimpleDriver(P, "car")
    row = lambda: d.birdseye.image_to_bev(np.array([[320.0, 250.0]]))[0, 1]
    before = d.birdseye.row_to_forward_cm(row())
    d.set_calibration(car_calibration(Mount(horizon_row=209.0)))
    assert d.birdseye.row_to_forward_cm(row()) > before + 1.0     # a lower horizon: the same row is farther


def test_a_new_calibration_forgets_the_measured_width():
    d = SimpleDriver(Params(), "car")
    for _ in range(d.sp.width_window):
        d.width.update(9.0)
    assert d.width.value == pytest.approx(9.0)
    d.set_calibration(Params().calibration("car"))       # widths seen through the old view
    assert d.width.value == pytest.approx(d.sp.road_width_cm)


# --- the path along the road and the far point -----------------------------------------------

@pytest.mark.parametrize("side", [1, -1])
def test_a_corner_ahead_turns_toward_it_and_shows_the_far_point(side):
    from driver.overlay import FAR_DOT, draw_center
    from tests.synth import corner_chain, make_bev_chain
    chain = corner_chain(radius_cm=7.0, angle_deg=90.0, side=side, start_cm=12.0)
    img = render_frame(make_bev_chain(P, chain, style="dark"), BE)
    r = SimpleDriver(P, "car").step(img, 0.0)
    assert np.sign(r.command.wheel - 50) == side
    assert r.command.speed < SimpleParams().max_speed         # the far point sees the corner
    assert r.far_image is not None
    drawn = draw_center(img, r)
    x, y = (int(round(v)) for v in r.far_image)
    assert tuple(drawn[y, x]) == FAR_DOT


def test_the_road_color_holds_when_the_view_bottom_shows_the_floor():
    """Past a corner at the mat's edge the bottom middle of the view, where the road color is
    taken, shows the floor (sim real_mat, 2026-12-20): the whole mat then differed from that
    'road' and no line was found there. The color kept from earlier frames still finds the
    left edge along its whole length."""
    bev = make_bev(P, style="white", width_cm=12.0, line_cm=0.6, outside="surface", center_cm=lambda f: -4.0)
    floor = bev.copy()
    rows = int(round(BE.height_px * P.surface_patch_frac)) + 4
    floor[-rows:, BE.width_px * 3 // 8 - 2:] = (128, 128, 128)       # floor over the color patch, near
    d = SimpleDriver(P, "car")
    drive(d, render_frame(bev, BE), n=5)
    d.step(render_frame(floor, BE), 5 * DT)
    fresh = SimpleDriver(P, "car")
    fresh.step(render_frame(floor, BE), 0.0)
    kept_left = (d.last_points.kind == LEFT).sum()
    assert kept_left > 2 * (fresh.last_points.kind == LEFT).sum()      # a fresh driver sees little of it


def test_the_road_color_follows_a_real_change_of_surface():
    """From the dark mat onto the white sheet: the new color is far from the kept one, but it
    stays, so after about a second it is taken (else the whole sheet reads as line)."""
    from driver.simple.perception import SURFACE_SWITCH_FRAMES
    d = SimpleDriver(P, "car")
    drive(d, frame(), n=5)
    white = render_frame(make_bev(P, style="white", width_cm=12.0, line_cm=0.6, outside="surface"), BE)
    white[(white == 150).all(axis=2)] = STYLES["white"][0]           # the room: the sheet goes on
    drive(d, white, n=SURFACE_SWITCH_FRAMES + 2, t0=1.0)
    assert np.abs(d._surface - np.array(STYLES["white"][0])).mean() < 20
    assert (d.last_points.kind == LEFT).sum() > 5
