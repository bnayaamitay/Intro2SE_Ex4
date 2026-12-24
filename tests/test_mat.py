"""Lines count only on the mat, told by its color (driver/mat.py, Params.mat_color).

Run 20261224_112719, 256.4 s: deep in the right U-turn the camera looked over the mat's corner at the
floor. The joint between two tiles lay straight ahead, broken into short pieces: a dashed road, straight
on. The turn ended after 98 of its 160 degrees, and the car left the mat along the joint."""

import dataclasses

import cv2
import numpy as np
import pytest

from core.controls import Command
from driver.birdseye import BirdsEye
from driver.driver import Driver
from driver.lane import Confidence
from driver.lines import color_of, find_lines, line_mask
from driver.mat import LEARN_FRAMES, ODD_FRAMES, MatColor
from driver.params import CAR_PARAMS, Params, load_params
from tests.synth import render_frame

P = dataclasses.replace(Params(), mat_color=True)
W, H, PPC, NEAR = round(P.bev_width_cm * P.bev_px_per_cm), round(P.bev_length_cm * P.bev_px_per_cm), P.bev_px_per_cm, P.bev_near_cm
VALID = np.ones((H, W), bool)
# the run's own colors (B, G, R)
PINK, FLOOR, LINE, JOINT = (166, 151, 231), (121, 134, 144), (60, 50, 60), (70, 78, 82)
DT = 0.04


def px(*points_cm):
    return np.int32([(W / 2 + x * PPC, H - 1 - (y - NEAR) * PPC) for x, y in points_cm])


def line(img, color, cm, *points_cm):
    cv2.polylines(img, [px(*points_cm)], False, color, max(1, round(cm * PPC)))


def straight_road(sheet=PINK, ink=LINE, around=FLOOR, lateral=0.0):
    """A straight road 12 cm wide on a sheet that ends 4 cm beyond its lines."""
    img = np.full((H, W, 3), around, np.uint8)
    cv2.fillPoly(img, [px((lateral - 10, 0), (lateral - 10, 60), (lateral + 10, 60), (lateral + 10, 0))], sheet)
    for x in (-6, 6):
        line(img, ink, 0.6, (lateral + x, 0), (lateral + x, 60))
    for y in range(5, 60, 6):
        line(img, ink, 0.6, (lateral, y), (lateral, y + 3))
    return img


def mat_corner(sheet=PINK, ink=LINE, floor=FLOOR, joint=JOINT):
    """What the camera saw at 256.4 s: the mat ends 10 cm ahead, its road's outer line curves across;
    beyond it a joint of the tiles goes straight on in pieces, and another one lies across."""
    img = np.full((H, W, 3), floor, np.uint8)
    cv2.fillPoly(img, [px((-8, 0), (-8, 10.5), (20, 9.5), (20, 0))], sheet)
    line(img, ink, 0.6, (-5.5, 0), (-5.0, 7.0), (-3.0, 8.4), (0.0, 8.7), (6.0, 8.4), (20.0, 8.0))
    for y in np.arange(11.0, 50, 4.0):
        line(img, joint, 0.25, (0.75, y), (0.75, y + 2.0))
    line(img, joint, 0.3, (-20, 21), (0.6, 18))
    return img


def beyond(cm):
    """The pixels farther than this."""
    m = np.zeros((H, W), bool)
    m[: H - 1 - int((cm - NEAR) * PPC)] = True
    return m


def learned(img=None, p=P):
    """A MatColor that has seen this road (default: the pink one) with both edges."""
    m, img = MatColor(p), straight_road() if img is None else img
    see(m, img, LEARN_FRAMES)
    return m


def see(m, img, frames, confidence=Confidence.BOTH_EDGES):
    """So many frames of this picture, the road as surely seen as told; the last frame's lines."""
    for _ in range(frames):
        got = m.lines(img, VALID)
        m.learn(confidence)
    return got


# --- the lines -----------------------------------------------------------------------------------

def test_a_line_on_the_floor_is_no_line_of_the_road():
    img, off = mat_corner(), beyond(11.5)
    before = line_mask(img, VALID, P, np.float64(PINK))
    after = find_lines(img, VALID, P, np.float64(PINK), color_of(PINK))[0]
    assert before[off].any()                                      # the joints are as dark as a line
    assert not after[off].any()
    assert after[~off].sum() >= 0.97 * before[~off & (img == LINE).all(axis=2)].sum()


@pytest.mark.parametrize("floor_from_cm", [0.0, 20.0])
def test_a_road_line_that_touches_the_floor_stays(floor_from_cm):
    """Far ahead the floor differs from the mat as much as a faint line does (line_far_threshold): there it is
    one piece with the road line at the mat's border. So it is in all of the view when the light is odd."""
    img = np.full((H, W, 3), FLOOR, np.uint8)
    img[~beyond(floor_from_cm)] = PINK
    cv2.fillPoly(img, [px((-8, 0), (-8, 60), (6, 60), (6, 0))], PINK)
    line(img, LINE, 0.6, (6.3, 0), (6.3, 60))                      # right at the border: no pink beyond it
    line(img, LINE, 0.6, (-6, 0), (-6, 60))
    ink = (img == LINE).all(axis=2)
    p = dataclasses.replace(P, line_diff_threshold=45.0)
    inside = (slice(4, H - 4), slice(-60, -4))
    before = line_mask(img, VALID, p, np.float64(PINK))
    assert before[inside][beyond(floor_from_cm)[inside]].all()     # the floor is in the mask
    after = find_lines(img, VALID, p, np.float64(PINK), color_of(PINK))[0]
    assert after[4:-4][ink[4:-4]].mean() > 0.98
    assert not after[inside].any()


def test_what_stands_on_the_floor_is_no_line():
    """A chair's leg, seen from above as a dark stripe that runs away from the car."""
    img = mat_corner()
    cv2.fillPoly(img, [px((8, 16), (10, 60), (16, 60), (11, 15))], (30, 38, 52))
    assert not find_lines(img, VALID, P, np.float64(PINK), color_of(PINK))[0][beyond(11.5)].any()


def test_lines_of_any_color_on_a_mat_of_any_color():
    for sheet, ink in (((200, 120, 60), (240, 240, 240)), ((60, 160, 70), (20, 20, 20)), (PINK, (245, 245, 245))):
        img = straight_road(sheet, ink)
        got = find_lines(img, VALID, P, np.float64(sheet), color_of(sheet))[0]
        ink_px = cv2.erode((img == ink).all(axis=2).astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
        assert got[ink_px][: -8 * W].mean() > 0.95


# --- learning the color ----------------------------------------------------------------------------

def test_the_color_is_learned_where_both_edges_are_seen():
    m = MatColor(P)
    see(m, straight_road(), 2 * LEARN_FRAMES, Confidence.DASHES)   # a dashed line or one edge may be the floor's
    assert m.color is None
    see(m, straight_road(), LEARN_FRAMES - 1)
    see(m, straight_road(), 5, Confidence.ONE_EDGE)                # says nothing, for or against
    assert m.color is None
    see(m, straight_road(), 1)
    assert m.color == pytest.approx(color_of(PINK), abs=0.01)
    assert m.lines(straight_road(), VALID) is not None


@pytest.mark.parametrize("sheet, ink", [((235, 235, 235), (20, 20, 20)), ((60, 50, 45), (235, 235, 235)), (FLOOR, LINE)])
def test_a_road_without_a_color_of_its_own_changes_nothing(sheet, ink):
    """White, black or grey: its color cannot tell it from the floor."""
    m = learned(straight_road(sheet, ink, around=(70, 110, 160)))
    assert m.lines(straight_road(sheet, ink), VALID) is None


@pytest.mark.parametrize("sheet, tint", [((60, 50, 45), (74, 69, 49)), ((235, 235, 235), (180, 200, 235))])
def test_a_colored_light_on_a_road_without_a_color_teaches_nothing(sheet, tint):
    """The dark mat of 2026-11-08: in 8 of its 21 frames with both edges the patch was tinted, five of them in
    a row. Taken for the mat's color, it left the driver without a line in 60 % of that video's frames."""
    assert np.hypot(*color_of(tint)) > 0.04
    tint = np.float64(sheet) + 1.5 * (np.float64(tint) - np.float64(sheet))
    m = MatColor(P)
    for _ in range(6):
        see(m, straight_road(sheet, (235, 235, 235) if sheet[0] < 128 else (20, 20, 20)), 10)
        see(m, straight_road(tuple(int(v) for v in tint)), 12)
    assert m.color is None


def test_colors_that_do_not_agree_teach_nothing():
    m = MatColor(P)
    for _ in range(LEARN_FRAMES):
        see(m, straight_road(), 1)
        see(m, straight_road((200, 130, 70)), 1)
    assert m.color is None


def test_the_kept_color_follows_the_light():
    """From the lamps' warm light into the window's cold one, a little in every frame."""
    m, cold = learned(), (231, 130, 180)
    assert (color_of(cold) - color_of(PINK)) @ color_of(PINK) < -0.5 * color_of(PINK) @ color_of(PINK)   # not SAME
    ink = ink_of(straight_road())
    for k in range(101):
        got = see(m, straight_road(tuple(int(a + (b - a) * k / 100) for a, b in zip(PINK, cold))), 1)
        assert got[0][ink].mean() > 0.95
    assert m.color == pytest.approx(color_of(cold), abs=0.03)


def test_a_glance_at_the_floor_teaches_nothing():
    m = learned()
    pink = m.color.copy()
    see(m, mat_corner(), 2 * LEARN_FRAMES)
    assert np.allclose(m.color, pink, atol=0.02)


WOOD, PALE = (70, 111, 160), (195, 184, 245)        # the simulator's wood, and the light pink of its board:2000


def ink_of(road):
    """The inside of its lines, without the view's border (find_lines)."""
    ink = cv2.erode((road == LINE).all(axis=2).astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    ink[-8:] = False
    return ink


@pytest.mark.parametrize("sheet", [PINK, PALE])
def test_a_floor_with_a_color_of_its_own_is_not_taken_for_the_mat(sheet):
    """Brown wood has more of a pale pink than the pale pink mat itself. Ten frames with the floor in front of the
    car, and its color was the kept one: back on the road no line counted any more, and none ever would."""
    road = straight_road(sheet, around=WOOD)
    m = learned(road)
    pink = m.color.copy()
    see(m, mat_corner(sheet, floor=WOOD, joint=(40, 65, 95)), 10, Confidence.LOST)
    assert np.allclose(m.color, pink, atol=0.005)
    assert np.allclose(m.road, sheet, atol=5)                  # the mat is still in view, beside the car
    see(m, np.full((H, W, 3), WOOD, np.uint8), 10, Confidence.LOST)
    assert np.allclose(m.color, pink, atol=0.005)
    assert see(m, road, 1)[0][ink_of(road)].mean() > 0.95


@pytest.mark.parametrize("sheet", [(190, 160, 255), (250, 160, 255)])
def test_a_light_that_changed_while_the_car_looked_away_still_shows_the_lines(sheet):
    """Along a lap the mat's color gets up to 2.5 times as strong (18 drives), and the kept one cannot follow it
    with the floor in front of the car. Then the mat is stronger than it was, or even of another hue."""
    m = learned(straight_road((140, 130, 170)))                # pale, in a dim light
    see(m, np.full((H, W, 3), FLOOR, np.uint8), 20, Confidence.LOST)
    road = straight_road(sheet)
    got = see(m, road, 1)[0]
    assert np.allclose(m.road, sheet, atol=5)                  # the lines are looked for in the light of now
    assert got[ink_of(road)].mean() > 0.95
    assert got[cv2.erode((road == sheet).all(axis=2).astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)].mean() < 0.02


def test_something_red_in_front_of_the_car_leaves_the_color_as_it_was():
    """A shoe, or fingers over the lens: the pink's hue, several times as strong. The kept color rose with it within
    two frames, and from then on the mat had too little of it: no line counted any more."""
    m = learned()
    pink = m.color.copy()
    see(m, np.full((H, W, 3), (40, 40, 200), np.uint8), 5, Confidence.LOST)
    assert np.allclose(m.color, pink, atol=0.005)
    assert see(m, straight_road(), 1)[0][ink_of(straight_road())].mean() > 0.95


@pytest.mark.parametrize("before, now", [((160, 115, 235), (140, 130, 170)), ((140, 130, 170), (130, 60, 230))])
def test_a_mat_in_a_light_too_different_is_learned_again(before, now):
    """Less than half as strong as the kept color, or more than twice, for longer than a hand passes by."""
    m = learned(straight_road(before))
    see(m, np.full((H, W, 3), FLOOR, np.uint8), 20, Confidence.LOST)
    assert see(m, straight_road(now), ODD_FRAMES - 1, Confidence.LOST) is not None
    assert see(m, straight_road(now), 1, Confidence.LOST) is None      # not known: each finder looks for itself
    see(m, straight_road(now), LEARN_FRAMES)
    assert m.color == pytest.approx(color_of(now), abs=0.01)


def test_past_the_mats_corner_the_road_color_is_the_mats_in_this_light():
    """The patch in front of the car shows the floor there, and the light may change at the same moment."""
    m = learned()
    dim = np.uint8(mat_corner() * 0.6)
    got = m.lines(dim, VALID)[0]
    assert not got[beyond(11.5)].any()
    ink = (mat_corner() == LINE).all(axis=2)
    assert got[ink].mean() > 0.6
    assert got[~beyond(11.5) & ~ink].mean() < 0.05           # and the mat itself is no line


def test_off_the_mat_there_is_no_line_however_long_it_waits():
    """The car that left the mat stands and waits to be put back. Would it forget the mat's color meanwhile,
    it would drive off along the joints of the tiles."""
    m, floor = learned(), np.full((H, W, 3), FLOOR, np.uint8)
    line(floor, JOINT, 0.3, (0, 0), (0, 60))
    assert not see(m, floor, 1000, Confidence.LOST)[0].any()


# --- the driver ------------------------------------------------------------------------------------

CAR = dataclasses.replace(load_params(CAR_PARAMS), mat_color=True)


OFF = dataclasses.replace(CAR, mat_color=False)


def camera(view):
    """The camera's frame of a view from above, the floor going on beyond it."""
    img = render_frame(view, BirdsEye(CAR, CAR.calibration("car")))
    img[(img == 150).all(axis=2)] = FLOOR
    return img


def driven(d, img, n, t=0.0):
    """The driver's last answer after n frames of this picture."""
    for k in range(n):
        r = d.step(img, t + k * DT)
    return r


def test_the_tiles_joint_past_the_mats_corner_is_no_road():
    corner = camera(mat_corner())
    fooled = driven(Driver(OFF, "car"), corner, 5)
    assert fooled.confidence == Confidence.DASHES and abs(fooled.lane.target_cm[0]) < 3.0     # the run's mistake
    d = Driver(CAR, "car")
    d.mat = learned(p=CAR)
    assert driven(d, corner, 5, t=1.0).confidence == Confidence.LOST


def test_the_path_along_the_road_is_not_found_past_the_mats_corner_either():
    """driver/simple/ looks for its own points: the path would lead the turn on along the joint."""
    far = {}
    for p in (OFF, CAR):
        d = Driver(p, "car")
        if d.mat is not None:
            d.mat = learned(p=CAR)
        driven(d, camera(mat_corner()), 1)
        far[p.mat_color] = int((d.path_finder.last_points.xy[:, 1] > 11.5).sum())
    assert far[False] > 5 and far[True] == 0


def test_a_driver_taken_over_by_hand_forgets_the_mat():
    """The car may have been carried to another track (key M, key C, and the marshal of a race)."""
    d = Driver(CAR, "car")
    d.mat = learned(p=CAR)
    d.forget_motion(Command.stop())
    assert d.mat.color is None


def test_the_driver_learns_the_mat_by_driving_on_it_and_sees_the_road_as_before():
    road = camera(straight_road(lateral=1.5))
    a, d = driven(Driver(OFF, "car"), road, LEARN_FRAMES + 15), Driver(CAR, "car")
    b = driven(d, road, LEARN_FRAMES + 15)
    assert d.mat.color is not None
    assert a.confidence == b.confidence >= Confidence.DASHES
    assert b.command.wheel == pytest.approx(a.command.wheel, abs=3.0)


def test_the_cars_files_look_for_lines_on_the_mat_only():
    for name in ("classic_circle", "classic_circle_step1", "classic_circle_step2"):
        assert load_params(CAR_PARAMS.with_name(name + ".json")).mat_color
