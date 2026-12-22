"""In a sharp turn the dashes point far from the road's direction in the last frame; a dash that
continues a dash already taken (end to end, turned a little) is a dash too."""
import math

import cv2
import numpy as np

from driver.lane import LaneFinder
from tests.traced_world import traced_params

PPC = 4.0                                    # 4 px per cm; a 5 cm dash = 20 px, a 4 cm gap = 16 px
ON = traced_params(dash_chain=True)
OFF = traced_params()


def turning_dashes(angles, start=(160.0, 300.0), length=20, gap=16):
    """Segments drawn end to end, each turned to its angle (degrees right of straight ahead)."""
    segs, (x, y) = [], start
    for a in angles:
        dx, dy = math.sin(math.radians(a)), -math.cos(math.radians(a))
        end = (x + dx * length, y + dy * length)
        segs.append(((x, y), end))
        x, y = end[0] + dx * gap, end[1] + dy * gap
    return segs


def kept(p, segs):
    """For each segment: is its middle pixel among the kept dash pixels?"""
    h, w = round(p.bev_length_cm * PPC), round(p.bev_width_cm * PPC)
    img = np.zeros((h, w), np.uint8)
    for a, b in segs:
        cv2.line(img, tuple(round(v) for v in a), tuple(round(v) for v in b), 1, 3)
    out = LaneFinder(p, PPC, p.bev_near_cm)._dash_shapes(img.astype(bool), 30.0 * PPC, np.ones((h, w), bool))
    return [bool(out[round((a[1] + b[1]) / 2), round((a[0] + b[0]) / 2)]) for a, b in segs]


TURN = turning_dashes([0, 30, 60, 90])


def test_dashes_of_a_sharp_turn_are_dashes():
    assert kept(ON, TURN) == [True, True, True, True]


def test_switch_off_keeps_the_old_rule():
    assert kept(OFF, TURN) == [True, True, False, False]


def test_a_lone_turned_blob_is_not_a_dash():
    assert kept(ON, [((160, 300), (177, 290))]) == [False]   # 60 degrees, nothing to continue


def test_a_turned_blob_beside_a_dash_is_not_a_dash():
    beside = ((184, 300), (201, 290))                          # 6 cm to the side, 60 degrees
    assert kept(ON, [TURN[0], beside]) == [True, False]
