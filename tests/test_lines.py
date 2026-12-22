import numpy as np
from tests.traced_world import traced_params as Params
from driver.lines import surface_color, line_mask
from tests.synth import make_bev

P = Params()
H, W, PPC = 400, 320, 4.0

def row(f_cm):
    return int(H - (f_cm - P.bev_near_cm) * PPC)

def all_valid(img):
    return np.ones(img.shape[:2], bool)

def test_surface_is_road_color_even_with_dash_in_front():
    for style, surf in (("dark", (60, 50, 45)), ("white", (235, 235, 235))):
        img = make_bev(P, style=style)
        np.testing.assert_allclose(surface_color(img, all_valid(img), P), surf, atol=3)

def test_lines_found_in_both_color_styles():
    for style in ("dark", "white"):
        img = make_bev(P, style=style, dashes=False)
        m = line_mask(img, all_valid(img), P)
        r = row(20)
        left, right = int(W / 2 - 15 * PPC), int(W / 2 + 15 * PPC)
        assert m[r, left - 2: left + 3].any() and m[r, right - 3: right + 2].any()
        assert not m[r, W // 2]                      # road surface is not a line

def test_invalid_pixels_are_never_lines():
    img = make_bev(P)
    valid = all_valid(img); valid[:, :40] = False
    img[:, :40] = 0
    assert not line_mask(img, valid, P)[:, :40].any()


def faint_lines(p, diff=50):
    """A plain road with two faint horizontal lines (`diff` from the road color): one near
    (15 cm from the lens), one far (40 cm)."""
    h, w = round(p.bev_length_cm * p.bev_px_per_cm), round(p.bev_width_cm * p.bev_px_per_cm)
    img = np.full((h, w, 3), 200, np.uint8)
    for f in (15.0, 40.0):
        r = int(h - 1 - (f - p.bev_near_cm) * p.bev_px_per_cm)
        img[r - 1:r + 2, :] = 200 - diff
    return img, int(h - 1 - (15.0 - p.bev_near_cm) * p.bev_px_per_cm), int(h - 1 - (40.0 - p.bev_near_cm) * p.bev_px_per_cm)


def test_far_threshold_off_by_default():
    img, near, far = faint_lines(P)
    m = line_mask(img, all_valid(img), P)
    assert not m[far].any() and not m[near].any()


def test_far_threshold_finds_a_faint_far_line_only():
    p = Params(line_far_threshold=45.0, line_far_from_cm=20.0, line_far_cm=30.0)
    img, near, far = faint_lines(p)
    m = line_mask(img, all_valid(img), p)
    assert m[far, 20:-20].all()          # far: faint is enough
    assert not m[near].any()             # near: still the full threshold
