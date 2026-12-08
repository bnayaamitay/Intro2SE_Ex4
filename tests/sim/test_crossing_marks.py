"""Markings painted across the road (crossing stripes, chevrons, the start line) must
not pass for road edges. With the camera 3 cm above the floor, the edges of a wide
road are out of view near the car, so near the car these markings may be all the
camera sees."""

import math

import numpy as np
import pytest

from driver.driver import Driver
from driver.params import Params
from sim import draw
from sim.camera import Camera
from sim.car import CarState
from sim.params import SimParams
from sim.track import Track

WIDTH_CM = 32.0          # the dark mat's road
MARK_Y = 250.0           # the marking is here, on the left straight (x = 100, driven toward -y)


def stadium(width=WIDTH_CM):
    up = np.c_[np.full(300, 100.0), np.linspace(400, 100, 300, endpoint=False)]
    a = np.linspace(np.pi, 2 * np.pi, 314, endpoint=False)
    top = np.c_[200 + 100 * np.cos(a), 100 + 100 * np.sin(a)]
    down = np.c_[np.full(300, 300.0), np.linspace(100, 400, 300, endpoint=False)]
    bottom = np.c_[200 + 100 * np.cos(a - np.pi), 400 + 100 * np.sin(a - np.pi)]
    pts = np.vstack([up, top, down, bottom])
    k = int(np.argmin(np.abs(pts[:300, 1] - MARK_Y)))
    pts = np.roll(pts, -k, axis=0)                   # index 0 = the marking (the start line is drawn there)
    return Track("long", pts, np.full(len(pts), width), "dark_mat", (420, 620), "tiles")


def texture_with(mark, monkeypatch):
    track = stadium()
    painters = {"crossing": draw._crossing, "chevrons": draw._chevrons, "start": draw._start_line}
    for name in ("_crossing", "_chevrons", "_start_line"):          # only the marking under test
        monkeypatch.setattr(draw, name, lambda *a, **k: None)
    tex = draw.render_texture(track, 8.0, 0)
    _, right = draw._frame(track)
    pen = draw._Pen(tex)
    if mark == "start":
        painters[mark](pen, track, right)
    elif mark != "none":
        painters[mark](pen, track, 0, right)
    return tex


FOLLOWED = ("a driver that has not learned the road width yet (as at the start) takes pieces of the "
            "marking for road edges: chevrons join the dashed line into one long blob, the start "
            "line's squares pair up as a narrow road. Dropping blobs that run across the road removed "
            "real edges in the white board's S turns (12/20 laps instead of 20/20). Issue #23.")


@pytest.mark.parametrize("angle_deg", [-10.0, 10.0])
@pytest.mark.parametrize("mark", ["none", "crossing"] + [
    pytest.param(m, marks=pytest.mark.xfail(strict=True, reason=FOLLOWED)) for m in ("chevrons", "start")])
def test_markings_across_the_road_are_not_followed(mark, angle_deg, monkeypatch):
    sim = SimParams(effects=False)
    cam = Camera(sim, texture_with(mark, monkeypatch), np.random.default_rng(0))
    d = Driver(Params())
    heading = -math.pi / 2 + math.radians(angle_deg)
    worst = 0.0
    for k, y in enumerate(np.arange(MARK_Y + 45.0, MARK_Y - 5.0, -1.0)):   # drive over the marking
        state = CarState(100.0, float(y), heading)
        r = d.step(cam.clean(state), k / sim.fps)
        if r.lane.target_cm is None:
            continue                                  # lost for a frame: the controller coasts
        fwd = np.array([math.cos(heading), math.sin(heading)])
        right = np.array([-fwd[1], fwd[0]])
        cam_xy = np.array([100.0, y]) + fwd * sim.camera_to_rear_axle_cm
        lat, ahead = r.lane.target_cm
        target = cam_xy + fwd * ahead + right * lat
        worst = max(worst, abs(target[0] - 100.0))   # distance from the road's center line
    assert worst < 6.0, f"the steering point left the center line by {worst:.1f} cm"
