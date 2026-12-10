import csv
import os

import numpy as np
import pytest

os.environ["SDL_VIDEODRIVER"] = "dummy"          # no screen needed
pygame = pytest.importorskip("pygame")

from sim.broadcast import KEYS, Layout, render, run_window   # noqa: E402
from sim.params import SimParams                       # noqa: E402
from sim.session import Action, Held, Session          # noqa: E402
from tests.sim.test_car_session import feed, setup      # noqa: E402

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
    real = broadcast.draw_center

    def spy(frame, result, scale=1.0):
        seen.append((frame.shape[:2], scale))
        return real(frame, result, scale=scale)

    monkeypatch.setattr(broadcast, "draw_center", spy)
    render(pygame.Surface((2560, 1440)), s, Layout((2560, 1440)))
    assert seen == [((1440, 2560), 4.0)]
