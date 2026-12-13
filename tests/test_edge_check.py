import numpy as np
import pytest

from driver.edge_check import far_side_fraction, far_side_ok, line_thickness_cm, thickness_ok
from driver.lines import line_mask, surface_color
from tests.traced_world import traced_params as Params

P = Params()
PPC = P.bev_px_per_cm
H, W = round(P.bev_length_cm * PPC), round(P.bev_width_cm * PPC)
# the floor differs from the sheet by 45: not a line pixel (threshold 60), but not the sheet either
# (a floor that differs more joins the line in the mask: the thickness rule is for that one)
SHEET, LINE, FLOOR = (235, 235, 235), (20, 20, 20), (190, 190, 190)


def px(cm):
    return int(round(cm * PPC))


def mask_with(x0_cm, x1_cm, slope=0.0):
    """A mask with one line from x0 to x1 (cm) in the bottom row, tilted by slope (dx/drow)."""
    m = np.zeros((H, W), bool)
    for y in range(H):
        shift = slope * (y - (H - 1))
        a, b = px(x0_cm) + shift, px(x1_cm) + shift
        lo, hi = int(round(max(0, a))), int(round(min(W - 1, b)))
        if lo <= hi:
            m[y, lo:hi + 1] = True
    return m


Y = H - 40


def test_thickness_of_a_thin_line_is_ok():
    m = mask_with(10.0, 11.5)                      # a 1.5 cm left edge line; its inner side at 11.5 cm
    pos = float(np.flatnonzero(m[Y]).max())
    assert line_thickness_cm(m, Y, pos, "left", 0.0, PPC) == pytest.approx(1.5, abs=0.3)
    assert thickness_ok(m, Y, pos, "left", 0.0, PPC, max_line_cm=4.0)


def test_thickness_of_a_tilted_line_is_measured_across_it():
    m = mask_with(10.0, 10.0 + 1.5 * np.sqrt(2), slope=1.0)    # 45 degrees: 2.1 cm across the row
    pos = float(np.flatnonzero(m[Y]).max())
    assert line_thickness_cm(m, Y, pos, "left", 1.0, PPC) == pytest.approx(1.5, abs=0.3)


def test_a_wide_blob_is_not_a_line():
    m = mask_with(0.0, 20.0)                       # the floor beyond the sheet, 20 cm of it
    pos = float(np.flatnonzero(m[Y]).max())
    assert line_thickness_cm(m, Y, pos, "left", 0.0, PPC) > 15
    assert not thickness_ok(m, Y, pos, "left", 0.0, PPC, max_line_cm=4.0)


def bev_with_right_line(floor_from_cm=None, view_until_cm=None):
    """The sheet, a 1.5 cm right edge line at 60 cm (the road colour is sampled at 30-50 cm), and optionally the floor from some cm on."""
    bev = np.zeros((H, W, 3), np.uint8)
    bev[:] = SHEET
    bev[:, px(60.0):px(61.5) + 1] = LINE
    if floor_from_cm is not None:
        bev[:, px(floor_from_cm):] = FLOOR
    valid = np.ones((H, W), bool)
    if view_until_cm is not None:
        valid[:, px(view_until_cm):] = False
    return bev, valid


def far(bev, valid, far_cm=4.0):
    mask = line_mask(bev, valid, P)
    surface = surface_color(bev, valid, P)
    pos = float(px(60.0))                          # inner side of a right edge line
    return mask, surface, pos


def test_far_side_sheet_is_ok():
    bev, valid = bev_with_right_line()
    mask, surface, pos = far(bev, valid)
    frac = far_side_fraction(bev, valid, mask, surface, Y, pos, "right", PPC, 4.0, P.line_diff_threshold / 2)
    assert frac == pytest.approx(1.0)
    assert far_side_ok(bev, valid, mask, surface, Y, pos, "right", PPC, 4.0, P.line_diff_threshold / 2)


def test_far_side_floor_is_not():
    bev, valid = bev_with_right_line(floor_from_cm=61.5)      # the floor right after the line
    mask, surface, pos = far(bev, valid)
    frac = far_side_fraction(bev, valid, mask, surface, Y, pos, "right", PPC, 4.0, P.line_diff_threshold / 2)
    assert frac == pytest.approx(0.0)
    assert not far_side_ok(bev, valid, mask, surface, Y, pos, "right", PPC, 4.0, P.line_diff_threshold / 2)


def test_far_side_out_of_view_is_ok():
    bev, valid = bev_with_right_line(floor_from_cm=61.5, view_until_cm=63.0)
    mask, surface, pos = far(bev, valid)
    assert far_side_fraction(bev, valid, mask, surface, Y, pos, "right", PPC, 4.0,
                             P.line_diff_threshold / 2) is None
    assert far_side_ok(bev, valid, mask, surface, Y, pos, "right", PPC, 4.0, P.line_diff_threshold / 2)
