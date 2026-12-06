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
