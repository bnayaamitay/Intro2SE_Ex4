"""The road seen as a path along it, frame by frame: the width measured and kept, the road's color
kept, the path carried through a frame with no line."""

import numpy as np
import pytest

from core.controls import Command
from driver.birdseye import BirdsEye
from driver.params import Params
from driver.simple.params import SimpleParams
from driver.simple.perception import SURFACE_SWITCH_FRAMES, PathFinder
from driver.simple.points import LEFT
from tests.synth import STYLES, make_bev, render_frame

P = Params()
SP = SimpleParams()
BE = BirdsEye(P, P.calibration("car"))
DT = 0.05
STAND = Command.stop()


def frame(**kw):
    """A camera frame of a synthetic road. Beyond the drawn scene render_frame shows a gray
    room, whose border would look like a line across the far end of the view: on the real
    floor the mat goes on, so the room takes the floor's color here."""
    kw.setdefault("width_cm", 12.0)
    kw.setdefault("line_cm", 0.6)
    kw.setdefault("outside", "surface")
    img = render_frame(make_bev(P, **kw), BE)
    img[(img == 150).all(axis=2)] = STYLES[kw.get("style", "dark")][0]
    return img


BLANK = frame(edges=(), dashes=False)


def look(f, img, n=1):
    """The standing car sees the frame n times; the last path."""
    path = None
    for _ in range(n):
        path = f.find(*BE.warp(img), BE, STAND, DT)
    return path


def test_the_path_is_carried_through_a_blank_frame():
    f = PathFinder(P, SP)
    seen = look(f, frame(), 5)
    path = look(f, BLANK)
    assert seen.seen_any and path is not None and not path.seen_any
    assert abs(path.offset(np.array([[0.0, 12.0]]))[0]) < 0.5


def test_forget_clears_the_memory():
    f = PathFinder(P, SP)
    look(f, frame(), 5)
    f.forget()
    assert look(f, BLANK) is None


# --- the road width, measured ---------------------------------------------------------------

def test_width_learned_from_both_edges():
    f = PathFinder(P, SP)
    look(f, frame(width_cm=16.0, dashes=False), 30)
    assert f.width.value == pytest.approx(16.0, abs=1.0)


def test_a_learned_width_centers_one_edge():
    """With the fixed 12 cm the left edge alone puts the center about 2 cm left."""
    f = PathFinder(P, SP)
    look(f, frame(width_cm=16.0, dashes=False), 30)
    path = look(f, frame(width_cm=16.0, edges=("left",), dashes=False))
    assert abs(path.offset(np.array([[0.0, 12.0]]))[0]) <= 1.0


def test_width_stays_without_both_edges():
    f = PathFinder(P, SP)
    look(f, frame(width_cm=16.0, edges=("left",), dashes=False), 30)
    assert f.width.value == SP.road_width_cm


def test_width_learned_on_a_wide_road():
    f = PathFinder(P, SP)
    look(f, frame(width_cm=22.0, dashes=False), 60)
    assert f.width.value == pytest.approx(22.0, abs=1.5)


def test_forget_keeps_the_width_and_a_new_view_drops_it():
    f = PathFinder(P, SP)
    look(f, frame(width_cm=16.0, dashes=False), 30)
    kept = f.width.value
    f.forget()                                   # someone else drove the car: the same road
    assert f.width.value == kept != SP.road_width_cm
    f.new_view()                                 # a new calibration: it was measured through the old view
    assert f.width.value == SP.road_width_cm


# --- the road's color, kept between frames ----------------------------------------------------

def test_the_road_color_holds_when_the_view_bottom_shows_the_floor():
    """Past a corner at the mat's edge the bottom middle of the view, where the road color is
    taken, shows the floor (sim real_mat, 2026-12-20): the whole mat then differed from that
    'road' and no line was found there. The color kept from earlier frames still finds the
    left edge along its whole length."""
    bev = make_bev(P, style="white", width_cm=12.0, line_cm=0.6, outside="surface", center_cm=lambda f: -4.0)
    floor = bev.copy()
    rows = int(round(BE.height_px * P.surface_patch_frac)) + 4
    floor[-rows:, BE.width_px * 3 // 8 - 2:] = (128, 128, 128)       # floor over the color patch, near
    f, fresh = PathFinder(P, SP), PathFinder(P, SP)
    look(f, render_frame(bev, BE), 5)
    look(f, render_frame(floor, BE))
    look(fresh, render_frame(floor, BE))
    kept_left = (f.last_points.kind == LEFT).sum()
    assert kept_left > 2 * (fresh.last_points.kind == LEFT).sum()      # a fresh one sees little of it


def test_the_road_color_follows_a_real_change_of_surface():
    """From the dark mat onto the white sheet: the new color is far from the kept one, but it
    stays, so after about a second it is taken (else the whole sheet reads as line)."""
    f = PathFinder(P, SP)
    look(f, frame(), 5)
    look(f, frame(style="white"), SURFACE_SWITCH_FRAMES + 2)
    assert np.abs(f.surface - np.array(STYLES["white"][0])).mean() < 20
    assert (f.last_points.kind == LEFT).sum() > 5
