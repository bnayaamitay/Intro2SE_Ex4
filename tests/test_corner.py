"""A sharp 90 degree corner: the line across the road ahead, the side the road goes on,
and the full-lock turn at the right distance."""
import cv2
import numpy as np
import pytest

from driver.lane import Confidence, LaneFinder
from tests.synth import STYLES, make_bev
from tests.traced_world import traced_params

ON = traced_params(corner=True, corner_max_cm=80.0)
OFF = traced_params(corner_max_cm=80.0)
SURFACE, LINE, OUTSIDE = STYLES["white"]
W_CM, LINE_CM = 30.0, 1.5


def corner_view(p, side=-1, across_cm=50.0, both_ways=False):
    """A road going straight ahead into a sharp corner to `side` (-1 left, +1 right): the
    line across the road `across_cm` ahead is the far edge of the road after the turn."""
    ppc, near = p.bev_px_per_cm, p.bev_near_cm
    w, h = round(p.bev_width_cm * ppc), round(p.bev_length_cm * ppc)
    img = np.zeros((h, w, 3), np.uint8)
    img[:] = OUTSIDE

    def px(lat, fwd):
        return int(round(w / 2 + lat * ppc)), int(round(h - (fwd - near) * ppc))

    half, far = W_CM / 2, p.bev_width_cm
    s = side
    near_edge = across_cm - W_CM                      # the near edge of the road after the turn
    cv2.rectangle(img, px(-half, near - 2), px(half, across_cm), SURFACE, -1)        # straight part
    lo, hi = (-far, half) if s < 0 else (-half, far)
    if both_ways:
        lo, hi = -far, far
    cv2.rectangle(img, px(lo, near_edge), px(hi, across_cm), SURFACE, -1)            # after the turn
    t = max(1, round(LINE_CM * ppc))
    cv2.line(img, px(lo, across_cm), px(hi, across_cm), LINE, t)                       # line across
    outer, inner = -s * half, s * half                # outer edge goes on to the line across
    if not both_ways:
        cv2.line(img, px(outer, near - 2), px(outer, across_cm), LINE, t)
    ends = [inner] if not both_ways else [-half, half]
    for e in ends:
        cv2.line(img, px(e, near - 2), px(e, near_edge), LINE, t)                     # stops at the inner corner
        cv2.line(img, px(e, near_edge), px(np.sign(e) * far, near_edge), LINE, t)
    f = near
    while f < across_cm - W_CM / 2:                   # dashes up the middle
        cv2.line(img, px(0, f), px(0, min(f + 6, across_cm - W_CM / 2)), LINE, t)
        f += 12
    return img


def find(p, img, frames=3):
    f = LaneFinder(p, p.bev_px_per_cm, p.bev_near_cm)
    valid = np.ones(img.shape[:2], bool)
    for _ in range(frames):
        est = f.find(img, valid)
    return est


def test_left_corner_is_found():
    est = find(ON, corner_view(ON, side=-1))
    assert est.corner_side == -1 and est.corner_cm == pytest.approx(50.0, abs=2.0)


def test_right_corner_is_found():
    est = find(ON, corner_view(ON, side=+1))
    assert est.corner_side == 1 and est.corner_cm == pytest.approx(50.0, abs=2.0)


def test_straight_road_has_no_corner():
    est = find(ON, make_bev(ON, style="white"))
    assert est.corner_cm is None and est.corner_side == 0


def test_line_across_with_road_both_ways_has_no_side():
    est = find(ON, corner_view(ON, side=-1, both_ways=True))
    assert est.corner_side == 0


def test_switch_off_finds_nothing():
    est = find(OFF, corner_view(OFF, side=-1))
    assert est.corner_cm is None and est.corner_side == 0
