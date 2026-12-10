import os

import pytest

os.environ["SDL_VIDEODRIVER"] = "dummy"          # no screen needed
pygame = pytest.importorskip("pygame")

from sim.look import Hover, smooth_ring, smooth_round_rect, stage_rect, tint, window_size   # noqa: E402


def test_window_size_scale_one_is_the_base():
    assert window_size((1280, 720), 1.0, (1920, 1080)) == (1280, 720)


def test_window_size_scale_two_on_a_big_screen():
    assert window_size((1280, 720), 2.0, (2880, 1800)) == (2560, 1440)


def test_window_size_shrinks_to_fit_keeping_16_9():
    w, h = window_size((1280, 720), 2.0, (1920, 1080))
    assert w <= 0.92 * 1920 and h <= 0.85 * 1080
    assert abs(w / h - 16 / 9) < 0.01


def test_stage_rect():
    assert stage_rect((1280, 720)) == pygame.Rect(0, 0, 1280, 720)
    assert stage_rect((1600, 720)) == pygame.Rect(160, 0, 1280, 720)
    assert stage_rect((1280, 900)) == pygame.Rect(0, 90, 1280, 720)


def test_hover_rises_and_falls():
    h = Hover()
    h.update("a", 0.05)
    assert h.value("a") == pytest.approx(0.5)
    h.update("b", 0.05)
    assert h.value("a") == pytest.approx(0.0)
    assert h.value("b") == pytest.approx(0.5)
    assert h.any() == pytest.approx(0.5)
    h.update("b", 1.0)
    assert h.value("b") == 1.0
    h.update(None, 1.0)
    assert h.any() == 0
    assert h.value("never") == 0


def test_tint_keeps_the_corners():
    pygame.init()
    s = pygame.Surface((100, 60))
    s.fill((100, 100, 100))
    tint(s, pygame.Rect(0, 0, 100, 60), 20, 0.15)
    assert s.get_at((50, 30))[0] == pytest.approx(115, abs=2)          # times 1.15, like CSS brightness
    assert tuple(s.get_at((0, 0)))[:3] == (100, 100, 100)
    s.fill((20, 20, 20))
    tint(s, pygame.Rect(0, 0, 100, 60), 20, 0.15)
    assert s.get_at((50, 30))[0] == pytest.approx(23, abs=2)           # a dark panel stays dark
    s.fill((100, 100, 100))
    tint(s, pygame.Rect(0, 0, 100, 60), 20, -0.28)
    assert s.get_at((50, 30))[0] == pytest.approx(72, abs=2)


def test_smooth_round_rect_has_soft_corners():
    pygame.init()
    surf = smooth_round_rect((100, 60), 20, (255, 255, 255, 255))
    assert surf.get_at((0, 0))[3] == 0
    assert surf.get_at((50, 30))[3] == 255
    corner = [surf.get_at((x, y))[3] for x in range(20) for y in range(20)]
    assert any(0 < a < 255 for a in corner)


def test_tint_on_a_rect_partly_outside_the_surface():
    pygame.init()
    s = pygame.Surface((100, 60))
    s.fill((100, 100, 100))
    tint(s, pygame.Rect(50, -30, 100, 60), 10, 0.15)
    assert s.get_at((70, 10))[0] == pytest.approx(115, abs=2)
    tint(s, pygame.Rect(50, -30, 100, 60), 10, -0.28)


def test_hover_tints_do_not_fill_memory():
    from sim import look
    pygame.init()
    s = pygame.Surface((700, 700))
    look._tint_layer.cache_clear()
    for k in range(200):                         # an animation: a new amount every frame
        tint(s, pygame.Rect(10, 10, 600, 570), 24, 0.15 * k / 200)
        tint(s, pygame.Rect(10, 10, 600, 570), 24, -0.28 * k / 200)
    assert look._tint_layer.cache_info().currsize <= 2


def test_smooth_ring_is_hollow_with_soft_edges():
    pygame.init()
    ring = smooth_ring((100, 60), 20, 4, (255, 210, 63, 255))
    assert ring.get_at((50, 1))[3] == 255             # on the ring
    assert ring.get_at((50, 30))[3] == 0              # the middle is empty
    corner = [ring.get_at((x, y))[3] for x in range(12) for y in range(12)]
    assert any(0 < a < 255 for a in corner)
