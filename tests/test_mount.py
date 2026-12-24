"""C: the camera's mount (horizon row and yaw) from a straight road's vanishing point."""

import math

import numpy as np
import pytest

from core import car_specs
from driver.birdseye import BirdsEye
from driver.camera import Mount, car_calibration
from driver.mount import MountCalibration, line_core, road_points, vanishing_point
from driver.params import Params
from driver.simple.points import DASH
from tests.synth import STYLES, make_bev, render_frame

P = Params()
F = car_specs.FOCAL_PX


def road_frame(mount=Mount(), width_cm=12.0, **kw):
    """A straight 12 cm road seen by a camera on this mount (the driver assumes the default)."""
    be = BirdsEye(P, car_calibration(mount))
    img = render_frame(make_bev(P, width_cm=width_cm, line_cm=0.6, outside="surface", **kw), be)
    img[(img == 150).all(axis=2)] = STYLES["dark"][0]
    return img


def measure(frames, seconds=1.0, dt=0.05, all_dashes=False):
    """Feed each frame's points, seen through the default calibration, as the car session does.
    all_dashes: every point labelled a dash, as the points are on the real mat at times."""
    from dataclasses import replace
    be = BirdsEye(P, P.calibration("car"))
    cal = MountCalibration(be, P)
    t = 0.0
    for img in frames:
        pts = road_points(img, be, P)
        if all_dashes:
            pts = replace(pts, kind=np.full_like(pts.kind, DASH))
        cal.add(pts, t)
        t += dt
    assert cal.done(t + seconds)
    return cal.result()


def line(p0, p1, n=20):
    return np.linspace(p0, p1, n)


def test_lines_through_one_point_give_that_point():
    vp = np.array([330.0, 205.0])
    lines = [line(vp + (-200, 150), vp + (-20, 15)), line(vp + (150, 150), vp + (15, 15)), line(vp + (5, 150), vp + (0.5, 15))]
    assert vanishing_point(lines) == pytest.approx(tuple(vp), abs=1e-6)


def test_one_line_is_not_enough():
    assert vanishing_point([line((100.0, 350.0), (300.0, 210.0))]) is None


def test_a_short_line_does_not_count():
    vp = np.array([330.0, 205.0])
    lines = [line(vp + (-200, 150), vp + (-20, 15)), line(vp + (30, 50), vp + (24, 40))]   # 10 rows only
    assert vanishing_point(lines) is None


def test_a_straight_road_seen_with_a_lower_horizon_is_measured():
    r = measure([road_frame(Mount(horizon_row=206.0))] * 20)
    assert r.ok, r.reason
    assert r.mount.horizon_row == pytest.approx(206.0, abs=1.0)
    assert r.mount.yaw_deg == pytest.approx(0.0, abs=0.3)


def test_a_yawed_camera_is_measured():
    r = measure([road_frame(Mount(yaw_deg=2.0))] * 20)
    assert r.ok, r.reason
    assert r.mount.yaw_deg == pytest.approx(2.0, abs=0.3)
    assert r.mount.horizon_row == pytest.approx(car_specs.HORIZON_ROW, abs=1.0)


def test_the_lean_the_camera_is_known_to_have_is_kept_and_does_not_shift_the_rest():
    """C cannot see the lean in the road's lines; it finds the horizon and the yaw of the camera that leans so."""
    true = Mount(horizon_row=206.0, yaw_deg=4.0, roll_deg=3.0)
    known = Mount(roll_deg=3.0)
    be = BirdsEye(P, car_calibration(known))
    cal = MountCalibration(be, P, mount=known)
    img = road_frame(true)
    for k in range(20):
        cal.add(road_points(img, be, P), k * 0.05)
    r = cal.result()
    assert r.ok, r.reason
    assert r.mount.roll_deg == 3.0
    assert r.mount.horizon_row == pytest.approx(206.0, abs=0.6)       # 1.1 rows off with the lean left out
    assert r.mount.yaw_deg == pytest.approx(4.0, abs=0.3)


def test_a_mount_beyond_3_degrees_is_refused():
    r = measure([road_frame(Mount(horizon_row=car_specs.HORIZON_ROW + F * math.tan(math.radians(4.0))))] * 20)
    assert not r.ok and "3" in r.reason
    assert r.mount == Mount()


@pytest.mark.parametrize("row, ok", [(195.0, True), (201.0, False)])
def test_a_horizon_far_from_the_cameras_usual_row_is_refused(row, ok):
    """A road that narrows ahead looks like a camera that points higher. On the second white board C gave 197.5, 200.3 and
    201.2, on 52 other drives 187-196: a line 15 cm ahead then seems to be 18 cm ahead."""
    be = BirdsEye(P, P.calibration("car"))
    cal = MountCalibration(be, P, usual_row=192.5)
    for k in range(25):
        cal.add(road_points(road_frame(Mount(horizon_row=row)), be, P), k * 0.05)
    assert cal.result().ok == ok


def test_a_moving_vanishing_point_is_refused():
    frames = [road_frame(Mount(horizon_row=h)) for h in (199.0, 207.0)] * 10
    r = measure(frames)
    assert not r.ok and "still" in r.reason


def test_no_road_is_refused():
    r = measure([road_frame(edges=(), dashes=False)] * 20)
    assert not r.ok and "line" in r.reason


def test_a_road_too_wide_after_calibration_is_refused():
    r = measure([road_frame(Mount(horizon_row=203.0), width_cm=20.0)] * 20)
    assert not r.ok and "wide" in r.reason


def test_not_done_before_its_second():
    be = BirdsEye(P, P.calibration("car"))
    cal = MountCalibration(be, P)
    cal.add(road_points(road_frame(), be, P), 0.0)
    assert not cal.done(0.5) and cal.done(1.0)


def test_lines_are_told_apart_by_place_not_by_label():
    r = measure([road_frame(Mount(horizon_row=205.0, yaw_deg=-1.0))] * 20, all_dashes=True)
    assert r.ok, r.reason
    assert r.mount.horizon_row == pytest.approx(205.0, abs=1.0)
    assert r.mount.yaw_deg == pytest.approx(-1.0, abs=0.3)


def test_a_road_too_wide_is_refused_whatever_the_labels():
    r = measure([road_frame(Mount(horizon_row=203.0), width_cm=20.0)] * 20, all_dashes=True)
    assert not r.ok and "wide" in r.reason



def test_points_off_a_line_are_left_out_of_it():
    # on the track on 2026-12-16 a patch of carpet next to the mat joined the right edge's
    # group near the car and made the road 19 cm wide and its lines 5 degrees apart
    fwd = np.linspace(7.0, 56.0, 60)
    edge = np.column_stack([6.0 + 0.01 * fwd, fwd])
    blob = np.array([[x, y] for x in np.linspace(8.5, 12.5, 9) for y in np.linspace(7.0, 14.0, 8)])
    kept = line_core(np.vstack([edge, blob]))
    assert len(kept) == len(edge)
    assert np.abs(kept[:, 0] - (6.0 + 0.01 * kept[:, 1])).max() < 1e-9


def test_a_line_with_few_points_is_kept_whole():
    g = np.array([[1.0, 7.0], [1.2, 20.0], [5.0, 30.0]])
    assert len(line_core(g)) == 3


def test_a_camera_turned_up_to_6_degrees_is_measured():
    # the real camera on its magnet looks ~3.3 degrees to the left (recordings of 2026-12-15)
    r = measure([road_frame(Mount(yaw_deg=-4.5))] * 20)
    assert r.ok, r.reason
    assert r.mount.yaw_deg == pytest.approx(-4.5, abs=0.3)


def test_a_camera_turned_beyond_6_degrees_is_refused():
    r = measure([road_frame(Mount(yaw_deg=7.0))] * 20)
    assert not r.ok and "6" in r.reason
