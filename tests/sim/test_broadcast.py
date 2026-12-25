import csv
import os
from dataclasses import replace

import numpy as np
import pytest

os.environ["SDL_VIDEODRIVER"] = "dummy"          # no screen needed
pygame = pytest.importorskip("pygame")

from core.controls import Command                       # noqa: E402
from driver.lane import Confidence                   # noqa: E402
from driver.params import Params                       # noqa: E402
from sim.broadcast import (HOLD_S, KEYS, Layout, StateHold, _surface, driving_state,    # noqa: E402
                           gauge_end, render, run_window, speed_line)
from sim.params import SimParams                       # noqa: E402
from sim.session import Action, Held, Session          # noqa: E402
from sim.laps import LapState                          # noqa: E402
from tests.sim.test_car_session import feed, setup, with_laps      # noqa: E402

FAST = SimParams(effects=False, race_seconds=3.0)


def near(arr, rgb, tol=40):
    return (np.abs(arr.astype(int) - np.array(rgb)) <= tol).all(axis=2)


def test_window_runs_in_auto_and_manual():
    s = Session(sim=FAST)
    run_window(s, max_frames=30)
    assert s.race.index > 0
    m = Session(sim=FAST)
    m.handle(Action.TOGGLE_MODE)
    run_window(m, max_frames=30)
    assert m.race.index > 0 and m.mode == "manual"


def test_render_draws_hud_without_green_text():
    pygame.init()
    screen = pygame.Surface((1280, 720))
    s = Session(sim=FAST)
    for _ in range(5):
        s.tick(Held())
    render(screen, s, Layout((1280, 720)))
    px = pygame.surfarray.array3d(screen).transpose(1, 0, 2)          # (h, w, rgb)
    chips = px[10:60, 440:840]
    assert len(np.unique(chips.reshape(-1, 3), axis=0)) > 5
    assert not near(px[600:720, 980:1280], (80, 230, 80)).any()


def test_clicks_hit_the_buttons():
    pygame.init()
    s = Session(sim=FAST)
    layout = Layout((1280, 720))
    assert layout.click(s, layout.menu_button.center) == Action.TOGGLE_MENU
    assert layout.click(s, layout.mode_switch.center) == Action.TOGGLE_MODE
    s.handle(Action.TOGGLE_MENU)
    assert layout.click(s, layout.menu_items[1].center) == Action.MENU_SELECT and s.menu_index == 1
    assert layout.click(s, layout.mode_switch.center) is None          # the switch is behind the menu


def test_record_flag_writes_files(tmp_path):
    s = Session(sim=FAST, out_dir=str(tmp_path), record=True)
    run_window(s, max_frames=10)
    assert len(list(tmp_path.iterdir())) == 3
    rows = list(csv.DictReader(open(next(tmp_path.glob("*.csv")), encoding="utf-8")))
    assert len(rows) == 10


def test_window_runs_a_car_session_and_closes_the_link():
    s, cam, link, now = setup()
    feed(cam, now, 0)
    run_window(s, max_frames=10)
    assert link.closed and s.last is not None


@pytest.mark.parametrize("mode, waiting, gap_s, draws", [
    ("auto", True, 1e9, 1), ("auto", True, 0.0, 10), ("auto", False, 1e9, 10),
    ("manual", True, 1e9, 10)])                      # driving by hand needs the picture
def test_the_next_camera_frame_goes_before_the_drawing(monkeypatch, mode, waiting, gap_s, draws):
    # at 2560x1440 the drawing takes 20 ms and the driver 35, and the camera sends a frame every 40: drawn
    # each time, the car drove on 18 frames a second of the camera's 25, each 54 ms old when its command went
    from sim import broadcast
    s, cam, link, now = setup()
    s.mode = mode
    feed(cam, now, 0)
    frame, count = cam.frame, [0]

    def latest():
        count[0] += 1                                # at every look a newer one
        return replace(frame, index=count[0]) if waiting else frame

    cam.latest = latest
    seen = []
    monkeypatch.setattr(broadcast, "render", lambda *a, **k: seen.append(1))
    monkeypatch.setattr(broadcast, "DRAW_MAX_GAP_S", gap_s)
    run_window(s, size=(960, 540), max_frames=10)
    assert len(seen) == draws


def test_window_closes_the_link_when_a_tick_raises():
    s, cam, link, now = setup()
    feed(cam, now, 0)

    def boom(held):
        raise RuntimeError("boom")

    s.tick = boom
    with pytest.raises(RuntimeError):
        run_window(s, max_frames=10)
    assert link.closed


def test_render_car_session_shows_no_video_banner():
    pygame.init()
    screen = pygame.Surface((1280, 720))
    s, cam, link, now = setup()                      # no frame yet: NO VIDEO
    render(screen, s, Layout((1280, 720)))
    px = pygame.surfarray.array3d(screen).transpose(1, 0, 2)
    assert near(px[200:280, 500:780], (216, 54, 58)).mean() > 0.2


def test_render_car_session_shows_its_notice():
    pygame.init()
    s, cam, link, now = setup()
    feed(cam, now, 0)
    s.tick(Held())
    def draw():
        screen = pygame.Surface((1280, 720))
        render(screen, s, Layout((1280, 720)))
        return pygame.surfarray.array3d(screen).transpose(1, 0, 2)[440:520].astype(int)
    plain = draw()
    s.show("Calibrated: pitch +0.8, yaw -1.2 deg")
    assert np.abs(draw() - plain).mean() > 5          # a banner across the lower third


def test_space_key_is_emergency_stop():
    assert KEYS[pygame.K_SPACE] == Action.EMERGENCY_STOP


def test_render_shows_the_off_track_banner_and_exits_chip():
    pygame.init()
    screen = pygame.Surface((1280, 720))
    s = Session(sim=SimParams(effects=False, race_seconds=20.0))
    s.handle(Action.TOGGLE_MODE)
    s.manual.speed = 60.0
    while not s.last or not s.last.off_track:
        s.tick(Held(right=True))
    render(screen, s, Layout((1280, 720)))
    px = pygame.surfarray.array3d(screen).transpose(1, 0, 2)
    assert near(px[200:280, 400:880], (216, 54, 58)).mean() > 0.2       # the red banner
    from sim.broadcast import _top_texts
    assert "Exits 1" in _top_texts(s)


def test_camera_line_is_drawn_at_window_size(monkeypatch):
    from sim import broadcast
    pygame.init()
    s = Session(sim=FAST)
    for _ in range(5):
        s.tick(Held())
    seen = []
    real = broadcast.draw_on

    def spy(frame, result, scale=1.0):
        seen.append((frame.shape[:2], scale))
        return real(frame, result, scale=scale)

    monkeypatch.setattr(broadcast, "draw_on", spy)
    render(pygame.Surface((2560, 1440)), s, Layout((2560, 1440)))
    assert seen == [((1440, 2560), (4.0, 4.0))]


@pytest.mark.parametrize("size", [(1280, 720), (2560, 1440)])
@pytest.mark.parametrize("wheel", [0, 50, 100])
def test_wheel_caption_is_inside_the_circle(size, wheel):
    from core.controls import Command
    from sim.broadcast import _draw_gauges
    pygame.init()
    s = Session(sim=FAST)
    s.wanted = Command(wheel, 30)
    layout = Layout(size)
    rect = _draw_gauges(pygame.Surface(size), s, layout)
    g = layout.wheel_gauge
    for corner in (rect.topleft, rect.topright, rect.bottomleft, rect.bottomright):
        assert np.hypot(corner[0] - g.centerx, corner[1] - g.centery) <= g.w / 2


def test_gauge_edges_are_smooth():
    pygame.init()
    size = (2560, 1440)
    screen, layout = pygame.Surface(size), Layout(size)
    render(screen, Session(sim=FAST), layout)                # no camera yet: a flat background
    px = pygame.surfarray.array3d(screen).transpose(1, 0, 2)
    g = layout.speed_gauge
    d = np.arange(-6, 4) + g.w / 2                       # along the 45 degree line, across the edge
    rows = np.round(g.centery + d / np.sqrt(2)).astype(int)
    cols = np.round(g.centerx - d / np.sqrt(2)).astype(int)
    edge = px[rows, cols]
    assert len(np.unique(edge, axis=0)) >= 3


def test_chips_let_the_camera_show_through():
    from dataclasses import replace
    from sim.broadcast import _draw_camera, _draw_top
    pygame.init()
    s = Session(sim=FAST)
    for _ in range(3):
        s.tick(Held())
    layout, seen = Layout((1280, 720)), []
    for value in (0, 255):
        s.last = replace(s.last, frame=np.full_like(s.last.frame, value))
        screen = pygame.Surface((1280, 720))
        _draw_camera(screen, s)
        boxes = _draw_top(screen, s, layout)
        seen.append(tuple(screen.get_at((boxes[0].centerx, boxes[0].top + 2)))[:3])
    assert seen[0] != seen[1]


def test_race_window_uses_the_shared_font():
    from sim.look import FONTS
    pygame.init()
    assert Layout((1280, 720)).font.size("Lap 1") == pygame.font.SysFont(FONTS, 20, bold=True).size("Lap 1")


def test_hover_target_has_no_side_effect():
    pygame.init()
    s, layout = Session(sim=FAST), Layout((1280, 720))
    s.handle(Action.TOGGLE_MENU)
    assert s.menu_index == 0
    assert layout.hover_target(s, layout.menu_items[2].center) == ("item", 2)
    assert s.menu_index == 0


def test_mode_switch_is_not_hovered_behind_the_menu():
    pygame.init()
    s, layout = Session(sim=FAST), Layout((1280, 720))
    assert layout.hover_target(s, layout.mode_switch.center) == "mode"
    s.handle(Action.TOGGLE_MENU)
    assert layout.hover_target(s, layout.mode_switch.center) is None
    assert layout.hover_target(s, layout.menu_button.center) == "menu"


def test_hovered_menu_button_is_brighter():
    pygame.init()
    s = Session(sim=FAST)
    before, after = pygame.Surface((1280, 720)), pygame.Surface((1280, 720))
    layout = Layout((1280, 720))
    render(before, s, layout)
    layout.update_hover(s, layout.menu_button.center, 1.0)
    render(after, s, layout)
    lift = round(2 * layout.u)
    b = layout.menu_button

    def mean(screen, rect):
        px = pygame.surfarray.array3d(screen).transpose(1, 0, 2).astype(int)
        return px[rect.top:rect.bottom, rect.left:rect.right].mean()

    assert mean(after, b.move(0, -lift)) > mean(before, b) + 3


def scripted(monkeypatch, frames):
    """Replace the window's events: frame i gets frames[i] (then nothing)."""
    from sim import broadcast
    queue = list(frames)
    monkeypatch.setattr(broadcast.pygame.event, "get", lambda: queue.pop(0) if queue else [])


def resize(w, h):
    return pygame.event.Event(pygame.VIDEORESIZE, size=(w, h), w=w, h=h)


def left_click(pos):
    return pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=pos)


def test_explicit_size_never_asks_for_the_display_scale(monkeypatch):
    from sim import broadcast

    def boom():
        raise AssertionError("asked for the display scale")

    monkeypatch.setattr(broadcast, "display_scale", boom)
    run_window(Session(sim=FAST), size=(1280, 720), max_frames=3)


def test_resize_rebuilds_the_layout_and_clicks_still_land(monkeypatch):
    b = Layout((1280, 720)).menu_button
    s = Session(sim=FAST)
    scripted(monkeypatch, [[resize(1600, 720)], [left_click((160 + b.centerx, b.centery))]])
    s.close = lambda: None
    run_window(s, size=(1280, 720), max_frames=4)
    assert s.menu_open


def test_click_in_the_side_bar_does_nothing(monkeypatch):
    s = Session(sim=FAST)
    mode = s.mode
    b = Layout((1280, 720)).menu_button              # where the menu button was before the resize
    scripted(monkeypatch, [[resize(1600, 720)], [left_click(b.center)]])
    run_window(s, size=(1280, 720), max_frames=4)
    assert not s.menu_open and s.mode == mode


def test_too_small_snaps_to_the_minimum(monkeypatch):
    seen = []
    s = Session(sim=FAST)
    real_tick = s.tick

    def tick(held):
        seen.append(pygame.display.get_surface().get_size())
        return real_tick(held)

    s.tick = tick
    scripted(monkeypatch, [[resize(300, 900)]])
    run_window(s, size=(1280, 720), max_frames=4)
    assert seen[-1] == (640, 900)


def test_camera_line_follows_a_frame_that_is_not_16_9(monkeypatch):
    from dataclasses import replace
    from sim import broadcast
    pygame.init()
    s = Session(sim=FAST)
    for _ in range(3):
        s.tick(Held())
    s.last = replace(s.last, frame=np.zeros((480, 640, 3), np.uint8))    # a 4:3 camera
    seen = []
    real = broadcast.draw_on

    def spy(frame, result, scale=1.0):
        seen.append(scale)
        return real(frame, result, scale=scale)

    monkeypatch.setattr(broadcast, "draw_on", spy)
    render(pygame.Surface((1280, 720)), s, Layout((1280, 720)))
    assert seen == [(2.0, 1.5)]


def test_b_key_is_push():
    from sim.broadcast import KEY_HELP
    assert KEYS[pygame.K_b] is Action.PUSH
    assert ("B", "bump the car") in KEY_HELP


def test_top_chip_shows_the_drivers_state_in_words():
    from sim.broadcast import _top_texts
    s = Session(sim=SimParams(effects=False, race_seconds=20.0))
    s.tick(Held())
    words = {"BOTH_EDGES": "Both edges", "DASHES": "Dashed line", "ONE_EDGE": "One edge", "LOST": "Road lost"}
    assert _top_texts(s)[-1] == words[s.last.result.confidence.name]


@pytest.mark.parametrize("args, text, color", [
    ((Confidence.BOTH_EDGES, 30, None, 0, False), "Both edges", "good"),
    ((Confidence.DASHES, 30, None, 0, False), "Dashed line", "good"),
    ((Confidence.ONE_EDGE, 30, None, 0, False), "One edge", "warn"),
    ((Confidence.LOST, 0, None, 0, False), "Road lost", "bad"),
    ((Confidence.ONE_EDGE, 6, 44.0, 1, False), "Turning right 45\u00b0", "turn"),
    ((Confidence.LOST, 6, 12.4, -1, False), "Turning left 10\u00b0", "turn"),
    ((Confidence.ONE_EDGE, 6, 121.0, 1, True), "U-turn right 120\u00b0", "turn"),
    ((Confidence.ONE_EDGE, 6, None, -1, False), "Turning left", "turn"),     # turn_by_angle off
    ((Confidence.ONE_EDGE, 6, -4.0, 1, False), "Turning right 0\u00b0", "turn"),
    ((Confidence.BOTH_EDGES, -5, 40.0, 1, False), "Backing up", "warn"),
])
def test_driving_state(args, text, color):
    state = driving_state(*args)
    assert (state.text, state.color) == (text, color)


def _car_in_a_right_turn():
    """The real car's window with the driver's own right turn running, one edge in view."""
    from sim.broadcast import _state
    s, cam, link, now = setup()
    feed(cam, now, 0)
    s.tick(Held())
    s.driver.controller.corner_since, s.driver.controller.corner_side = 0.0, 1
    s.last = replace(s.last, result=replace(s.last.result, confidence=Confidence.ONE_EDGE, turned_deg=30.0,
                                            command=Command(100, 6.0)))
    return s, lambda: _state(s).text


def test_the_state_is_the_cars_not_what_the_driver_would_do():
    # the driver keeps looking and deciding also while its commands go nowhere
    s, text = _car_in_a_right_turn()
    s.mode, s.wanted = "manual", Command.stop()
    assert text() == "One edge"
    s.last = replace(s.last, result=replace(s.last.result, command=Command(50, -5.0)))
    assert text() == "One edge"
    s.wanted = Command(50, -20.0)                               # backing up by hand
    assert text() == "Backing up"


@pytest.mark.parametrize("stopped", ["", "paused", "menu_open", "video"])
def test_a_stopped_car_is_not_turning(stopped):
    s, text = _car_in_a_right_turn()
    s.mode, s.wanted = "auto", Command(100, 6.0)
    if stopped == "video":
        s.camera.latest = lambda: None
    elif stopped:
        setattr(s, stopped, True)
    assert text() == ("One edge" if stopped else "Turning right 30\u00b0")


@pytest.mark.parametrize("stopped", ["video", "paused"])
def test_the_chip_does_not_keep_a_turn_when_the_frames_stop(stopped):
    # the hold counts the frames' time, which stands still then
    from sim.broadcast import _top_texts
    s, _ = _car_in_a_right_turn()
    s.mode, s.wanted, hold = "auto", Command(100, 6.0), StateHold()
    assert _top_texts(s, hold)[-1] == "Turning right 30\u00b0"
    if stopped == "video":
        s.camera.latest = lambda: None
    else:
        s.paused = True
    s.wanted = Command.stop()
    assert _top_texts(s, hold)[-1] == "One edge"
    s.paused, s.wanted = False, Command(100, 6.0)
    if stopped == "paused":                                     # ...and it is there again when the car goes on
        assert _top_texts(s, hold)[-1] == "Turning right 30\u00b0"


@pytest.mark.parametrize("still", ["paused", "menu_open"])
def test_a_paused_car_is_not_backing_up(still):
    # the simulator's session keeps the last command through a pause
    s, text = _car_in_a_right_turn()
    s.mode, s.wanted = "auto", Command(50, -5.0)
    assert text() == "Backing up"
    setattr(s, still, True)
    assert text() == "One edge"


def test_the_angle_does_not_make_a_new_state():
    a = driving_state(Confidence.ONE_EDGE, 6, 40.0, 1, False)
    b = driving_state(Confidence.ONE_EDGE, 6, 60.0, 1, False)
    assert a.key == b.key != driving_state(Confidence.ONE_EDGE, 6, 40.0, -1, False).key


def test_a_state_is_held_long_enough_to_read():
    both = driving_state(Confidence.BOTH_EDGES, 6, None, 0, False)
    one = driving_state(Confidence.ONE_EDGE, 6, None, 0, False)
    hold = StateHold()
    shown = [hold.update(both if i % 2 == 0 else one, i * 0.04).text for i in range(50)]     # flickering
    changes = [i for i in range(1, 50) if shown[i] != shown[i - 1]]
    assert changes and min(np.diff([0] + changes)) * 0.04 >= HOLD_S - 1e-9
    assert hold.update(one, 0.0).text == "One edge"             # a restart's clock: at once


def test_a_held_turn_keeps_counting_its_angle():
    hold = StateHold()
    hold.update(driving_state(Confidence.ONE_EDGE, 6, 10.0, 1, False), 0.0)
    assert hold.update(driving_state(Confidence.ONE_EDGE, 6, 20.0, 1, False), 0.04).text.endswith("20\u00b0")


@pytest.mark.parametrize("speed, top, lock, end", [
    (6.0, 7.06, None, 10), (0.0, 7.06, None, 10), (26.0, 7.06, None, 30), (-30.0, 7.06, None, 30),
    (5.0, 7.06, 15.0, 15), (60.0, 100.0, None, 100), (0.0, 10.0, None, 10), (0.0, 45.0, None, 50),
])
def test_gauge_arc_ends_just_above_the_speeds_in_use(speed, top, lock, end):
    assert gauge_end(speed, top, lock) == end


def test_speed_line_is_the_measured_speed():
    assert speed_line(7.0) == "about 7 cm/s"
    assert speed_line(-10.0) == "about 21 cm/s"
    assert speed_line(7.0, "mat") == "about 5 cm/s"            # a third slower on the mat


def test_speed_line_knows_the_car_is_slower_at_full_lock():
    assert speed_line(10.0, "mat") == "about 22 cm/s"
    assert speed_line(10.0, "mat", 100) == "about 12 cm/s"
    assert speed_line(10.0, "mat", 0) == "about 17 cm/s"


@pytest.mark.parametrize("track, surface", [("real_mat", "mat"), ("dark_mat", "tiles")])
def test_the_speed_is_the_tracks_own(track, surface):
    assert _surface(Session(track, sim=FAST)) == surface


@pytest.mark.parametrize("on_mat, surface", [(True, "mat"), (False, "tiles")])
def test_the_real_cars_speed_is_the_one_its_parameters_say(on_mat, surface):
    session = setup()[0]
    session.params = Params(on_mat=on_mat)
    assert _surface(session) == surface


@pytest.mark.parametrize("size", [(960, 540), (1280, 720), (1920, 1080)])
def test_top_chips_stay_clear_of_the_map_and_the_switch(size):
    from sim.broadcast import _draw_top
    pygame.init()
    s = Session(sim=FAST, params=Params(speed_max=10.0))
    s.tick(Held())
    layout = Layout(size)
    boxes = _draw_top(pygame.Surface(size), s, layout)
    map_left = layout.map_box.right - layout.track_map(s)[0].get_width()
    for i, box in enumerate(boxes):
        assert box.right <= map_left and box.left >= layout.mode_switch.right
        assert box.collidelist(boxes[i + 1:]) == -1


@pytest.mark.parametrize("size", [(960, 540), (1280, 720), (1920, 1080)])
def test_the_menu_holds_all_its_keys(size):
    from sim import broadcast
    pygame.init()
    s, layout = Session(sim=FAST), Layout(size)
    s.handle(Action.TOGGLE_MENU)
    screen = pygame.Surface(size)
    bottom = broadcast._draw_menu(screen, s, layout)
    assert layout.menu_panel.top >= 0 and bottom <= layout.menu_panel.bottom <= size[1]


def test_i_key_turns_the_drivers_view_on_and_off():
    from sim.broadcast import KEY_HELP
    assert KEYS[pygame.K_i] is Action.TOGGLE_VIEW
    assert ("I", "what the driver sees") in KEY_HELP
    for s in (Session(sim=FAST), setup()[0]):
        assert not s.show_view
        s.handle(Action.TOGGLE_VIEW)
        assert s.show_view
        s.handle(Action.RESTART)
        assert s.show_view                      # a choice about the window, not about the race
        s.handle(Action.TOGGLE_VIEW)
        assert not s.show_view


def test_the_drivers_view_is_drawn_only_when_on(monkeypatch):
    from sim import broadcast
    pygame.init()
    s, layout = Session(sim=FAST), Layout((1280, 720))
    for _ in range(3):
        s.tick(Held())
    seen = []
    real = broadcast._draw_view
    monkeypatch.setattr(broadcast, "_draw_view", lambda *a: seen.append(real(*a)))
    render(pygame.Surface((1280, 720)), s, layout)
    assert not seen
    s.handle(Action.TOGGLE_VIEW)
    render(pygame.Surface((1280, 720)), s, layout)
    map_surf = layout.track_map(s)[0]
    assert seen[0].top >= layout.map_box.top + map_surf.get_height() and seen[0].right == layout.map_box.right
    assert seen[0].bottom <= 720


def test_the_cars_view_takes_the_maps_corner():
    from sim.broadcast import _draw_view
    pygame.init()
    s, cam, link, now = setup()
    feed(cam, now, 0)
    s.tick(Held())
    layout = Layout((1280, 720))
    rect = _draw_view(pygame.Surface((1280, 720)), s, layout, layout.map_box.top)
    assert rect.topright == layout.map_box.topright


def test_two_digits_typed_quickly_lock_that_speed():
    from sim.broadcast import SpeedTyping
    k = SpeedTyping()
    assert k.key(1, 10.0) == 10.0               # one digit: 10 % at once, as before
    assert k.key(5, 10.4) == 15.0               # a second within a second: 15 %
    assert k.key(0, 20.0) == 100.0
    assert k.key(7, 20.5) == 7.0                # 0 then 7: 7 %
    assert k.key(3, 22.0) == 30.0               # after a pause: a new number
    assert k.key(2, 22.3) == 32.0
    assert k.key(4, 22.6) == 40.0               # a third digit starts again
    assert k.key(1, 30.0) == 10.0
    assert k.key(0, 30.3) is None               # 1 0 = 10 %: kept, not locked again (that unlocks)


def _car_window(monkeypatch, gap_s, n_frames):
    """The car's window on frames gap_s apart: how long each waited for its command."""
    import time
    from core.car_link import CarCamera
    from sim.car_session import CarSession

    class Capture:
        def __init__(self):
            self.n = 0

        def isOpened(self):
            return True

        def read(self):
            time.sleep(gap_s)
            self.n += 1
            return self.n <= n_frames, np.zeros((360, 640, 3), np.uint8)

        def release(self):
            pass

    class Link:
        def send(self, cmd):
            pass

        def close(self):
            pass

    from sim import broadcast
    monkeypatch.setattr(broadcast, "render", lambda *a: None)        # the loop's timing, not the drawing's
    cam = CarCamera(open_capture=lambda url: Capture(), reopen_s=99.0)
    s = CarSession(cam, Link())
    waits, ticks, tick = [], [], s.tick
    s.driver.step = lambda image, t: waits.append(time.monotonic() - s._start - t) or _still()

    def counted(held):
        ticks.append(time.monotonic())
        s.quit = len(waits) >= n_frames - 1
        return tick(held)

    s.tick = counted
    cam.start()
    run_window(s, size=(1280, 720), max_frames=400)
    cam.close()
    return waits, ticks


def _still():
    from core.controls import Command
    from driver.driver import DriveResult
    from driver.lane import Confidence, LaneEstimate
    lane = LaneEstimate(np.zeros((0, 2)), Confidence.LOST, None, None, None, None)
    return DriveResult(Command.stop(), np.zeros((0, 2)), None, Confidence.LOST, np.zeros((4, 4, 3), np.uint8), lane)


def test_the_cars_window_drives_on_a_frame_as_soon_as_it_arrives(monkeypatch):
    # a clock of 30 ticks a second left a frame waiting 0-33 ms (17 on average)
    waits, _ = _car_window(monkeypatch, 0.05, 20)
    assert len(waits) >= 15 and np.median(waits) < 0.008


def test_the_cars_window_still_ticks_without_video(monkeypatch):
    # keys, the stop on old video and the link's watchdog (0.3 s) need the loop between frames
    _, ticks = _car_window(monkeypatch, 0.3, 4)
    gaps = np.diff(ticks[1:])
    assert np.median(gaps) < 0.06 and gaps.max() < 0.25


# --- the car's laps and its battery ------------------------------------------------------------

def _car_with_laps(state, battery=None):
    s, cam, link, now = with_laps()
    s.params = replace(s.params, speed_hold=True)
    feed(cam, now, 0)
    s.tick(Held())
    s.lap_watch.state, s.battery = state, battery
    return s


def test_the_car_shows_its_laps():
    from sim.broadcast import _top_texts
    assert _top_texts(_car_with_laps(LapState()))[2:-1] == ["Laps 0"]
    assert _top_texts(_car_with_laps(LapState(3, 21.14, 20.92, "real_mat")))[2:-1] == ["Laps 3", "Last 21.1 s", "Best 20.9 s"]
    lost = _car_with_laps(LapState(3, 21.14, 20.92, "real_mat"))
    lost.lap_watch.error = "the lap counter ended"
    assert not any("Lap" in text for text in _top_texts(lost))


@pytest.mark.parametrize("worth, bars", [(None, None), (1.2, 4), (0.6, 4), (0.4, 3), (0.0, 2), (-0.5, 1), (-1.5, 0)])
def test_battery_bars(worth, bars):
    from sim.broadcast import battery_bars
    assert battery_bars(worth) == bars


def test_the_battery_icon_fills_with_its_bars():
    from sim.broadcast import BATTERY_COLORS, _draw_battery
    pygame.init()
    layout, filled = Layout((1280, 720)), {}
    for worth in (None, -1.5, -0.5, 0.0, 0.4, 0.8):
        screen = pygame.Surface((1280, 720))
        box = _draw_battery(screen, _car_with_laps(LapState(), worth), layout)
        px = pygame.surfarray.array3d(screen)[box.left:box.right, box.top:box.bottom]
        filled[worth] = max(int(near(px, color, 12).sum()) for color in set(BATTERY_COLORS))
    assert filled[None] == filled[-1.5] == 0
    assert 0 < filled[-0.5] < filled[0.0] < filled[0.4] < filled[0.8]


def test_no_battery_icon_without_the_speed_it_is_worked_out_from(monkeypatch):
    import sim.broadcast as b
    pygame.init()
    drawn = []
    monkeypatch.setattr(b, "_draw_battery", lambda screen, session, layout: drawn.append(1) or pygame.Rect(0, 0, 9, 9))
    s = _car_with_laps(LapState())
    screen, layout = pygame.Surface((1280, 720)), Layout((1280, 720))
    render(screen, s, layout)
    s.params = replace(s.params, speed_hold=False)
    render(screen, s, layout)
    render(screen, Session(sim=FAST), layout)
    assert len(drawn) == 1


@pytest.mark.parametrize("size", [(960, 540), (1280, 720), (1920, 1080)])
def test_the_cars_chips_stay_clear_of_rec_and_the_battery(size):
    from sim.broadcast import _draw_battery, _draw_top
    pygame.init()
    s = _car_with_laps(LapState(12, 121.4, 120.9, "real_mat"), 0.4)
    layout, screen = Layout(size), pygame.Surface(size)
    boxes = _draw_top(screen, s, layout)
    battery = _draw_battery(screen, s, layout)
    rec_right = layout.mode_switch.right + round(12 * layout.u) + layout.font.size("REC")[0] + round(42 * layout.u)
    for i, box in enumerate(boxes):
        assert box.left >= rec_right and box.right <= battery.left
        assert box.collidelist(boxes[i + 1:]) == -1
    assert battery.right <= size[0]
