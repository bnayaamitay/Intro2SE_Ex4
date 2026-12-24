"""A line that a lamp's glare broke in the view is one line again (mend_gap_cm); the gaps
between the road's dashes stay gaps."""
import dataclasses

import cv2
import numpy as np
import pytest

from core.lens import load_lens
from driver.birdseye import BirdsEye
from driver.camera import Mount, car_calibration
from driver.lane import LaneFinder
from driver.lines import line_mask
from driver.params import Params, load_params
from driver.simple.params import SimpleParams
from driver.simple.points import find_points

OFF = Params()                                              # the real car's view: 8 px per cm
ON = dataclasses.replace(OFF, mend_gap_cm=9.0)
PPC, NEAR = OFF.bev_px_per_cm, OFF.bev_near_cm
H, W = round(OFF.bev_length_cm * PPC), round(OFF.bev_width_cm * PPC)
ROAD, LINE = (150, 130, 170), (80, 60, 100)                 # a line in full view: 210 darker in all (180 needed)
GLARE, SPOT = (130, 110, 150), (180, 160, 200)              # in the glare: 60 darker, with brighter spots
EDGE_CM = 0.6


def road():
    return np.full((H, W, 3), ROAD, np.uint8)


def px(xy):
    """(lateral, forward) cm -> BEV px (x, row)."""
    xy = np.asarray(xy, float).reshape(-1, 2)
    return np.stack([W / 2 + xy[:, 0] * PPC, H - (xy[:, 1] - NEAR) * PPC], axis=1)


def draw(img, xy, color, cm=EDGE_CM):
    cv2.polylines(img, [np.round(px(xy)).astype(np.int32)], False, color, max(1, round(cm * PPC)))


def bend(side=-1, start=(0.0, 0.0), ahead_cm=11.0, radius_cm=11.0, deg=70.0, step=0.25):
    """A line straight ahead from start, then an arc to `side`: points every `step` cm."""
    a = np.arange(0.0, np.radians(deg), step / radius_cm)
    arc = np.stack([side * radius_cm * (1 - np.cos(a)), ahead_cm + radius_cm * np.sin(a)], axis=1)
    f = np.arange(0.0, ahead_cm, step)
    return np.concatenate([np.stack([0 * f, f], axis=1), arc]) + np.asarray(start, float)


def glare(img, line, lo, hi):
    """The lamps' glare on the line's points lo..hi: only a little darker than the road, with
    brighter spots where a lamp mirrors in the marker."""
    draw(img, line[lo:hi], GLARE)
    for p in line[lo + 3:hi - 2:5]:
        x, y = np.round(px(p)[0]).astype(int)
        img[y - 1:y + 1, x - 3:x + 4] = SPOT


def mask(img, p):
    return line_mask(img, np.ones(img.shape[:2], bool), p)


def same_line(m, a, b):
    """The mask's blob at a (cm) goes on to b."""
    _, lab = cv2.connectedComponents(m.astype(np.uint8), connectivity=8)
    (xa, ya), (xb, yb) = np.round(px([a, b])).astype(int)
    return lab[ya, xa] != 0 and lab[ya, xa] == lab[yb, xb]


@pytest.mark.parametrize("side", [-1, 1])
@pytest.mark.parametrize("length", [8, 16, 28])              # 2, 4 and 7 cm of glare
def test_a_line_broken_by_glare_is_one_line(side, length):
    line = bend(side, start=(-side * 2.0, 0.0))
    img = road()
    draw(img, line, LINE)
    glare(img, line, 46, 46 + length)
    near, far = line[34], line[-8]
    assert not same_line(mask(img, OFF), near, far)
    assert same_line(mask(img, ON), near, far)


def test_a_light_line_on_a_dark_road_too():
    line, img = bend(), road()
    draw(img, line, LINE)
    glare(img, line, 46, 62)
    assert same_line(mask(255 - img, ON), line[34], line[-8])


@pytest.mark.parametrize("dash, gap", [(4.0, 2.3), (4.0, 1.2), (4.0, 0.5), (2.0, 0.8), (5.0, 3.0)])
def test_dashes_stay_apart(dash, gap):
    # the mat's gaps: 2.3 cm in the middle, 5 % under 1.1 cm; two of its dashes lie 0.5 cm apart
    line, img = bend(), road()
    at = np.arange(len(line)) * 0.25 % (dash + gap)
    for k in np.flatnonzero((at < dash) & (np.roll(at, -1) < dash)):
        if k + 1 < len(line):
            draw(img, line[k:k + 2], LINE)
    assert (mask(img, ON) == mask(img, OFF)).all()


def test_a_clean_gap_in_an_edge_stays():
    line, img = bend(), road()
    draw(img, line[:46], LINE)
    draw(img, line[62:], LINE)
    assert (mask(img, ON) == mask(img, OFF)).all()


def test_a_light_floor_beside_the_mat_does_not_make_the_lines_light():
    line, img = bend(), road()
    img[:, px((6.0, 0.0))[0, 0].astype(int):] = (225, 225, 225)
    draw(img, line, LINE)
    glare(img, line, 46, 62)
    assert mask(img, OFF)[:, -20:-8].mean() > 0.9        # the floor is in the mask, far larger than the line
    assert same_line(mask(img, ON), line[34], line[-8])


def test_a_view_that_starts_farther_ahead_stays_as_it_is():
    img, far = road(), dataclasses.replace(ON, bev_near_cm=30.0)
    draw(img, bend(), LINE)
    assert (mask(img, far) == mask(img, dataclasses.replace(far, mend_gap_cm=0.0))).all()


def test_two_dashes_that_blur_into_each_other_stay_apart():
    # far ahead the gap between two dashes looks like a line too; a dash is at most 4.7 cm long
    line, img = bend(), road()
    draw(img, line[40:56], LINE)
    glare(img, line, 55, 66)
    draw(img, line[65:81], LINE)
    assert (mask(img, ON) == mask(img, OFF)).all()
    draw(img, line[24:41], LINE)                         # ...and one of them 8 cm long: a broken line
    assert same_line(mask(img, ON), line[34], line[74])


@pytest.mark.parametrize("dark", [True, False])
def test_strips_of_light_beside_the_line_do_not_stop_the_mending(dark):
    # whether a line is darker or lighter than the road is each piece's own matter
    line, img = bend(start=(-2.0, 0.0)), road()
    draw(img, line, LINE)
    glare(img, line, 46, 62)
    for x in (3.0, 5.0, 7.0, 9.0, 11.0, 13.0):
        draw(img, [(x, 8.0), (x, 24.0)], (215, 195, 235))
    assert same_line(mask(img if dark else 255 - img, ON), line[34], line[-8])


@pytest.mark.parametrize("near, far", [(LINE, (215, 195, 235)), ((215, 195, 235), LINE)])
def test_a_dark_line_is_not_joined_to_a_strip_of_light(near, far):
    line, img = bend(), road()
    draw(img, line[:46], near)
    glare(img, line, 45, 63)
    draw(img, line[62:], far)
    assert (mask(img, ON) == mask(img, OFF)).all()


def test_lines_beside_each_other_are_not_joined():
    # a weak streak between two lines that do not go on from one another
    img = road()
    draw(img, [(-3.0, 6.0), (-3.0, 14.0)], LINE)
    draw(img, [(3.0, 12.0), (3.0, 22.0)], LINE)
    draw(img, [(-3.0, 13.0), (3.0, 13.0)], GLARE)
    assert (mask(img, ON) == mask(img, OFF)).all()


# --- the lane finder: the drive that failed ---------------------------------------------------

CAR = load_params("params/classic_out30.json")
VIEW = BirdsEye(CAR, car_calibration(Mount(), load_lens())).warp(np.full((360, 640, 3), 255, np.uint8))[1]


def left_corner(ahead_cm=7.0, middle_cm=-4.0, lamps=False):
    """Run 20261223_230502, 65.1 s: the car on the outer side of a road that bends left, its right
    edge beside the car, and the next road's line 9 cm to the right. The bend starts ahead_cm from
    the lens, the road's middle is middle_cm beside the car. lamps: their glare on the bend's right
    edge, always at the same place in the view (0.5-5 cm to the left)."""
    img, step, turn_cm = road(), 0.25, 10.0              # turn_cm: the radius of the road's middle

    def along(side_cm):
        r = turn_cm + side_cm
        up, a, on = np.arange(0.0, ahead_cm, step), np.arange(0.0, np.pi / 2, step / r), np.arange(0.0, 12.0, step)
        return np.concatenate([np.stack([0 * up + r, up], axis=1),
                               np.stack([r * np.cos(a), ahead_cm + r * np.sin(a)], axis=1),
                               np.stack([-on, 0 * on + ahead_cm + r], axis=1)]) + [middle_cm - turn_cm, 0.0]

    edge, dashes = along(6.0), along(0.0)
    draw(img, edge, LINE)
    draw(img, along(-6.0), LINE)
    draw(img, [(middle_cm + 13.0, 0.0), (middle_cm + 13.0, 40.0)], LINE)
    for k in range(0, len(dashes) - 16, 25):             # 4 cm dashes, 2.25 cm apart
        draw(img, dashes[k:k + 17], LINE)
    if lamps:
        lit = np.flatnonzero((edge[:, 0] >= -5.0) & (edge[:, 0] <= -0.5))
        glare(img, edge, lit[0], lit[-1] + 1)
    return img


def drive(p, frames):
    """The lane after each of the frames, one after the other."""
    finder = LaneFinder(p, PPC, NEAR)
    return [finder.find(img, VIEW) for img in frames]


# the car starts in the middle of the road, moves to its outer side, and comes to the bend
APPROACH = ([left_corner(ahead_cm=25.0, middle_cm=m) for m in (0.0, 0.0, 0.0, -1.0, -2.0, -3.0, -4.0)]
            + [left_corner(ahead_cm=a) for a in np.arange(25.0, 7.0, -1.0)])
BEND = np.arange(7.0, 0.0, -0.5)
LAMPS = [left_corner(ahead_cm=a, lamps=True) for a in BEND]


def test_the_lane_does_not_jump_to_the_next_road():
    seen = drive(CAR, APPROACH + LAMPS)
    assert all(e.target_cm is not None and e.target_cm[0] < -3.0 for e in seen[len(APPROACH) - 1:])


def test_the_corner_is_found_through_the_glare():
    clean = [e.corner_side for e in drive(CAR, APPROACH + [left_corner(ahead_cm=a) for a in BEND])]
    seen = [e.corner_side for e in drive(CAR, APPROACH + LAMPS)]
    assert -1 in clean and -1 in seen and 1 not in seen
    assert abs(seen.index(-1) - clean.index(-1)) <= 1    # as soon as without the lamps


# --- a mended edge as short as a dash -----------------------------------------------------------

def short_edge(right_to_cm=15.0, weak=(12.6, 13.6)):
    """A straight road whose right edge is seen only to right_to_cm ahead, weak along `weak`, and the
    next road's line 9 cm beyond it."""
    img, ahead = road(), np.arange(0.0, 40.0, 0.25)

    def line(x, f):
        return np.stack([0 * f + x, f], axis=1)

    draw(img, line(-6.0, ahead), LINE)
    draw(img, line(15.0, ahead), LINE)
    draw(img, line(6.0, ahead[ahead <= right_to_cm]), LINE)
    if weak:
        draw(img, line(6.0, ahead[(ahead >= weak[0]) & (ahead <= weak[1])]), GLARE)
    for k in range(0, len(ahead) - 16, 25):
        draw(img, line(0.0, ahead[k:k + 17]), LINE)
    return img


def test_a_mended_edge_is_not_a_dash():
    # 8.5 cm in one piece: under the 0.8 road widths a dash may have. Taken for one, the right edge was
    # gone, and within 20 frames the next road's line was the edge (the steering point 6 cm to the right)
    seen = drive(CAR, [short_edge(40.0, None)] * 6 + [short_edge()] * 25)
    assert all(e.confidence == 3 and abs(e.target_cm[0]) < 0.5 and e.road_width_cm < 12.5 for e in seen[6:])


def test_nor_is_it_one_for_the_path():
    view = BirdsEye(CAR, car_calibration(Mount(), load_lens()))
    points = find_points(short_edge(), VIEW, CAR, SimpleParams(), view, None)
    beside = np.abs(points.xy[:, 0] - 6.0) < 1.0
    assert beside.sum() >= 5 and points.along[beside].all()      # an edge's points know its direction, a dash's do not
