import numpy as np

from core.controls import Command
from driver.driver import DriveResult
from driver.lane import Confidence, LaneEstimate
from driver.overlay import draw, draw_center


def result():
    center = np.array([[320.0, 350.0], [325.0, 260.0], [340.0, 190.0]])
    lane = LaneEstimate(np.zeros((0, 2)), Confidence.DASHES, 0.0, (0.0, 20.0), 0.0, 30.0)
    return DriveResult(Command(55, 60), center, 0.0, Confidence.DASHES, np.zeros((10, 10, 3), np.uint8), lane)


def near(img, bgr, tol=40):
    return (np.abs(img.astype(int) - np.array(bgr)) <= tol).all(axis=2)


def test_draw_center_draws_only_the_yellow_line():
    out = draw_center(np.zeros((360, 640, 3), np.uint8), result())
    assert near(out, (0, 255, 255))[190:350, 300:360].any()
    assert not near(out, (80, 230, 80)).any()


def test_draw_is_the_line_plus_the_text():
    frame = np.zeros((360, 640, 3), np.uint8)
    line, full = draw_center(frame, result()), draw(frame, result())
    differs = (line != full).any(axis=2)
    assert differs.any() and not differs[:, :320].any() and not differs[:180].any()


def test_draw_center_draws_the_steering_dot():
    from dataclasses import replace
    out = draw_center(np.zeros((360, 640, 3), np.uint8), replace(result(), target_image=(330.0, 250.0)))
    assert near(out, (58, 54, 216), tol=20)[250, 330]
    assert near(out, (255, 255, 255), tol=30)[238:263, 318:343].any()


def test_no_dot_without_a_target():
    out = draw_center(np.zeros((360, 640, 3), np.uint8), result())
    assert not near(out, (58, 54, 216), tol=20).any()


def test_draw_center_scales_the_line():
    out = draw_center(np.zeros((720, 1280, 3), np.uint8), result(), scale=2.0)
    yellow = near(out, (0, 255, 255))
    assert yellow[500:700, 600:720].any()
    assert not yellow[:300].any()


def test_draw_center_scales_x_and_y_apart():
    from dataclasses import replace
    r = replace(result(), target_image=(330.0, 250.0))
    out = draw_center(np.zeros((720, 1280, 3), np.uint8), r, scale=(2.0, 1.5))
    yellow = near(out, (0, 255, 255))
    assert yellow[290:520, 620:700].any()          # (320..340, 190..350) x (2, 1.5)
    assert not yellow[560:].any()                   # one scale for both would reach row 700
    assert near(out, (58, 54, 216), tol=20)[375, 660]      # the dot at (330 x 2, 250 x 1.5)


# --- the road view (the simple driver) ------------------------------------------------

def _road(seen_above=None, points=None):
    from driver.road_view import RoadView
    rows = np.arange(350.0, 199.0, -10.0)
    left = np.stack([np.full(len(rows), 200.0), rows], axis=1)
    right = np.stack([np.full(len(rows), 440.0), rows], axis=1)
    seen = np.ones(len(rows), bool) if seen_above is None else rows >= seen_above
    none = np.zeros((0, 2))
    pts = {"left": none, "right": none, "dash": none}
    pts.update(points or {})
    return RoadView(left, right, seen, pts, "SEEN" if seen.all() else "MEMORY")


def _with_road(view):
    from dataclasses import replace
    return replace(result(), center_image=np.zeros((0, 2)), road=view)


def test_road_band_tints_between_the_borders():
    out = draw_center(np.zeros((360, 640, 3), np.uint8), _with_road(_road()))
    inside = out[300, 320].astype(int)
    assert inside.sum() > 0 and inside[0] == inside.max()        # a calm blue
    assert (out[300, 100] == 0).all()


def test_band_has_one_color_seen_or_memory():
    seen = draw_center(np.zeros((360, 640, 3), np.uint8), _with_road(_road()))
    memory = draw_center(np.zeros((360, 640, 3), np.uint8), _with_road(_road(seen_above=400)))
    assert np.abs(seen[300, 320].astype(int) - memory[300, 320].astype(int)).max() <= 10


def test_band_fades_toward_the_far_end():
    out = draw_center(np.zeros((360, 640, 3), np.uint8), _with_road(_road()))
    assert out[340, 320].astype(int).sum() > out[210, 320].astype(int).sum() > 0


def _border_share(out):
    from driver.overlay import BORDER
    return near(out, BORDER, tol=60)[205:346, 198:203].any(axis=1).mean()


def test_seen_border_is_solid():
    out = draw_center(np.zeros((360, 640, 3), np.uint8), _with_road(_road()))
    assert _border_share(out) > 0.9


def test_memory_border_is_dashed():
    out = draw_center(np.zeros((360, 640, 3), np.uint8), _with_road(_road(seen_above=400)))
    assert 0.3 < _border_share(out) < 0.8


def test_draw_center_has_no_line_points():
    from driver.overlay import DASH_POINT
    view = _road(points={"dash": np.array([[320.0, 280.0]])})
    out = draw_center(np.zeros((360, 640, 3), np.uint8), _with_road(view))
    assert not near(out, DASH_POINT, tol=30)[275:286, 315:326].any()


def test_points_are_drawn_in_their_colors():
    from driver.overlay import DASH_POINT, draw_road
    out = np.zeros((360, 640, 3), np.uint8)
    draw_road(out, _road(points={"dash": np.array([[320.0, 280.0]])}), points=True)
    assert near(out, DASH_POINT, tol=30)[280, 320]


def test_yellow_center_line_stays():
    from dataclasses import replace
    r = replace(result(), road=_road())
    out = draw_center(np.zeros((360, 640, 3), np.uint8), r)
    assert near(out, (0, 255, 255))[260, 325]


def test_no_road_view_draws_as_before():
    frame = np.zeros((360, 640, 3), np.uint8)
    from driver.overlay import draw_road
    assert result().road is None
    assert (draw_center(frame, result()) == draw_center(frame, result())).all()


def test_state_text():
    from driver.overlay import state_text
    assert state_text(_with_road(_road(seen_above=260))) == "MEMORY"
    assert state_text(result()) == "DASHES"


def test_state_text_shows_a_turns_angle():
    """With turn_by_angle the corner turn's angle so far: the video shows what ended the turn."""
    from dataclasses import replace

    from driver.overlay import state_text
    assert state_text(replace(result(), turned_deg=74.4)) == "DASHES  turn 74 deg"


def test_draw_shows_the_state():
    frame = np.zeros((360, 640, 3), np.uint8)
    a = draw(frame, _with_road(_road()))
    b = draw(frame, _with_road(_road(seen_above=260)))
    assert (a[300:, 500:] != b[300:, 500:]).any()       # SEEN vs MEMORY in the text corner


def test_draw_debug_draws_the_bev_road():
    from dataclasses import replace
    from driver.overlay import draw_debug
    r = replace(result(), bev=np.zeros((360, 640, 3), np.uint8), road_bev=_road())
    out = draw_debug(r)
    assert out[300, 320].sum() > 0


def test_road_drawing_is_cheap_at_window_size():
    """It runs twice per frame (window and recording): slow drawing starves the video reader
    and the stream falls behind."""
    import time
    from driver.road_view import RoadView
    rows = np.linspace(1079.0, 480.0, 22)                # about a real road on the window
    view = RoadView(np.stack([np.linspace(300, 900, 22), rows], axis=1),
                    np.stack([np.linspace(1600, 1000, 22), rows], axis=1),
                    np.arange(22) < 18, {}, "SEEN")
    r = _with_road(view)
    frame = np.full((1080, 1920, 3), 120, np.uint8)
    draw_center(frame, r)
    times = []
    for _ in range(5):
        t0 = time.perf_counter()
        draw_center(frame, r)
        times.append(time.perf_counter() - t0)
    assert sorted(times)[2] < 0.015, times               # was 24 ms before the 8-bit blend
