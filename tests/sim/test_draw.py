import numpy as np
from sim.draw import render_texture
from sim.track import oval_track
from sim.generate import generate_track

def sample(tex, xy):
    c, r = np.round(tex.world_to_px(np.array([xy], float))[0]).astype(int)
    return tex.image[r, c].astype(int)

def test_white_paper_has_dark_edge_lines_on_white_road():
    t = oval_track(width_cm=20.0)
    tex = render_texture(t, ppc=8.0, seed=1)
    x, y, h = t.pose_at(30.0)
    right = np.array([-np.sin(h), np.cos(h)])
    road = sample(tex, np.array([x, y]) + 5 * right)            # between centre and edge
    edge = sample(tex, np.array([x, y]) + 10 * right)           # on the right edge line
    assert road.mean() > 180 and road.mean() - edge.mean() > 80

def test_dark_mat_has_light_lines_on_dark_road():
    t = generate_track(3); t.style = "dark_mat"
    tex = render_texture(t, ppc=8.0, seed=1)
    i = len(t.points) // 3
    x, y, h = t.pose_at(t.s[i])
    right = np.array([-np.sin(h), np.cos(h)])
    road = sample(tex, np.array([x, y]) + 0.25 * t.widths[i] * right)
    edge = sample(tex, np.array([x, y]) + 0.5 * t.widths[i] * right)
    assert road.mean() < 100 and edge.mean() - road.mean() > 80

def test_same_seed_same_texture():
    t = oval_track()
    assert np.array_equal(render_texture(t, 4.0, 5).image, render_texture(t, 4.0, 5).image)

def test_texture_covers_sheet_and_border():
    t = oval_track()
    tex = render_texture(t, ppc=4.0)
    assert tex.image.shape[1] == round((84.1 + 120) * 4) and tex.origin_cm == (-60.0, -60.0)


def _center_samples(t, tex, n=40):
    return np.array([sample(tex, t.pose_at(s)[:2]) for s in np.linspace(0, t.length, n, endpoint=False)])


def test_pink_paper_is_pink():
    t = oval_track()
    t.style = "pink_paper"
    tex = render_texture(t, ppc=8.0, seed=1)
    b, g, r = sample(tex, (t.sheet_cm[0] / 2, t.sheet_cm[1] / 2))
    assert r >= g + 20 and r >= b + 20


def test_no_center_line_means_no_ink_on_it():
    t = oval_track()
    t.center_line = False
    tex = render_texture(t, ppc=8.0, seed=1)
    paper = sample(tex, (t.sheet_cm[0] / 2, t.sheet_cm[1] / 2))
    assert (np.abs(_center_samples(t, tex) - paper).max(axis=1) < 30).all()
    t.center_line = True
    tex = render_texture(t, ppc=8.0, seed=1)
    assert (np.abs(_center_samples(t, tex) - paper).max(axis=1) > 60).any()


def test_every_ink_stands_out_on_the_lightest_pink():
    from driver.params import Params
    from sim.draw import INKS, PINK_RANGE
    lightest = np.array([hi for _, hi in PINK_RANGE], float)
    for ink in INKS:
        assert np.abs(lightest - np.array(ink, float)).mean() > Params().line_diff_threshold, ink


def test_scaled_keeps_center_line():
    from dataclasses import replace
    t = replace(oval_track(), center_line=False)
    assert t.scaled(2.0).center_line is False
