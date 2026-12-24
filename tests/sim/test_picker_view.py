import os

import numpy as np
import pytest

os.environ["SDL_VIDEODRIVER"] = "dummy"          # no screen needed
pygame = pytest.importorskip("pygame")

from sim import broadcast, library                                  # noqa: E402
from sim.broadcast import KEYS, run_app                             # noqa: E402
from sim.params import SimParams                                    # noqa: E402
from sim.picker import FIXED, TrackPicker                           # noqa: E402
from sim.picker_view import PickerLayout, _display, render_picker, thumbnail   # noqa: E402
from sim.session import MENU_ITEMS, Action, Session                 # noqa: E402
from sim.track import load_track                                    # noqa: E402

FAST = SimParams(effects=False, race_seconds=3.0)
SIZE = (1280, 720)


def picker(tmp_path, seed=1):
    return TrackPicker(folder=tmp_path, rng=np.random.default_rng(seed))


def script(monkeypatch, frames):
    """Replace the window's events: frame i gets frames[i] (then nothing)."""
    queue = list(frames)

    def get():
        return queue.pop(0) if queue else []

    monkeypatch.setattr(broadcast.pygame.event, "get", get)


def click(pos):
    return pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=pos)


def key(k):
    return pygame.event.Event(pygame.KEYDOWN, key=k)


def maker(calls):
    def make(name):
        calls.append(name)
        return Session(track=name, sim=FAST)
    return make


def test_render_picker_draws_cards(tmp_path):
    pygame.init()
    small = thumbnail(load_track("oval"), (120, 90))
    assert small.shape == (90, 120, 3)
    screen = pygame.Surface(SIZE)
    p, layout = picker(tmp_path), PickerLayout(SIZE)
    render_picker(screen, p, layout)
    px = pygame.surfarray.array3d(screen).transpose(1, 0, 2)
    r = layout.card_rect(0)
    card = px[r.top:r.bottom, r.left:r.right].reshape(-1, 3)
    assert len(np.unique(card, axis=0)) > 20                    # a picture, not a flat box
    assert (card != px[5, r.centerx]).any(axis=1).mean() > 0.5  # the card stands out from the background


def test_click_card_then_race_starts_a_session_on_it(tmp_path, monkeypatch):
    layout, calls = PickerLayout(SIZE), []
    script(monkeypatch, [[click(layout.card_rect(2).center)], [click(layout.race_button.center)]])
    session = run_app(maker(calls), picker(tmp_path), size=SIZE, max_frames=6)
    assert calls == [FIXED[2][1]]
    assert session.race.index > 0


def test_tracks_action_returns_to_the_picker(tmp_path, monkeypatch):
    assert KEYS[pygame.K_t] == Action.TRACKS and "Tracks" in MENU_ITEMS
    s = Session(sim=FAST, out_dir=str(tmp_path / "out"), record=True)
    script(monkeypatch, [[key(pygame.K_t)], [], [], [], [key(pygame.K_ESCAPE)]])
    run_app(maker([]), picker(tmp_path), session=s, size=SIZE, max_frames=8)
    assert not s.want_tracks and not s.recording
    assert s.race.index == 3                    # frames 0-4 showed the track screen


def test_picking_another_track_closes_the_old_session(tmp_path, monkeypatch):
    layout, calls = PickerLayout(SIZE), []
    old = Session(sim=FAST, out_dir=str(tmp_path / "out"), record=True)
    old.handle(Action.TRACKS)
    script(monkeypatch, [[click(layout.card_rect(3).center)], [key(pygame.K_RETURN)]])
    new = run_app(maker(calls), picker(tmp_path), session=old, size=SIZE, max_frames=4)
    assert calls == [FIXED[3][1]] and new is not old and not old.recording


def test_save_with_a_typed_name_through_the_window(tmp_path, monkeypatch):
    p, layout = picker(tmp_path), PickerLayout(SIZE)
    i = len(FIXED)
    layout.scroll_by(10000, len(p.cards))                       # the random card is below the fixed ones: the wheel first
    script(monkeypatch, [[pygame.event.Event(pygame.MOUSEWHEEL, x=0, y=-100)],
                         [click(layout.save_rect(i).center)],
                         [pygame.event.Event(pygame.TEXTINPUT, text="S"), pygame.event.Event(pygame.TEXTINPUT, text="x")],
                         [key(pygame.K_BACKSPACE), pygame.event.Event(pygame.TEXTINPUT, text="1")],
                         [key(pygame.K_RETURN)]])
    assert run_app(maker([]), p, size=SIZE, max_frames=6) is None
    assert [s.title for s in library.list_saved(tmp_path)] == ["S1"]


def test_plus_card_loads_the_chosen_file(tmp_path, monkeypatch):
    src = tmp_path / "in"
    src.mkdir()
    load_track("oval").to_json(src / "mine.json")
    p, layout = picker(tmp_path / "saved"), PickerLayout(SIZE)
    layout.scroll_by(10000, len(p.cards))                       # the card is in the last row: the wheel first
    script(monkeypatch, [[pygame.event.Event(pygame.MOUSEWHEEL, x=0, y=-100)],
                         [click(layout.card_rect(len(p.cards) - 1).center)]])
    run_app(maker([]), p, size=SIZE, max_frames=3, ask_file=lambda: str(src / "mine.json"))
    assert p.cards[p.selected].kind == "saved"


def test_escape_on_the_track_screen_without_a_race_quits(tmp_path, monkeypatch):
    script(monkeypatch, [[key(pygame.K_ESCAPE)]])
    calls = []
    assert run_app(maker(calls), picker(tmp_path), size=SIZE, max_frames=50) is None
    assert calls == []


def test_scroll_keeps_the_selected_card_in_view(tmp_path):
    pygame.init()
    for n in range(12):
        library.save(load_track("oval"), f"T{n}", tmp_path)
    p, layout = picker(tmp_path), PickerLayout(SIZE)
    last = len(p.cards) - 1
    assert not layout.grid.contains(layout.card_rect(last))
    p.select(last)
    layout.scroll_to(last)
    assert layout.grid.contains(layout.card_rect(last))
    assert layout.hit(p, layout.card_rect(last).center) == ("add", last)
    layout.scroll_to(0)
    assert layout.grid.contains(layout.card_rect(0))


def test_hebrew_title_is_drawn_reversed():
    assert _display("שלום") == "םולש"
    assert _display("Oval") == "Oval"


def test_a_track_that_cannot_start_stays_on_the_screen_with_a_message(tmp_path, monkeypatch):
    layout, p = PickerLayout(SIZE), picker(tmp_path)

    def broken(name):
        raise ValueError("bad.json: no road")

    script(monkeypatch, [[click(layout.card_rect(0).center)], [key(pygame.K_RETURN)]])
    assert run_app(broken, p, size=SIZE, max_frames=4) is None
    assert "no road" in p.message


def test_a_bad_file_put_in_the_folder_by_hand_draws_as_an_unreadable_card(tmp_path):
    pygame.init()
    good = load_track("board:4")
    good.style = "white"                    # a typo the renderer does not know
    good.to_json(tmp_path / "typo.json")
    p = picker(tmp_path)
    render_picker(pygame.Surface(SIZE), p, PickerLayout(SIZE))      # does not raise
    assert [c.title for c in p.cards if c.kind == "saved"] == ["board:4"]


def test_two_tracks_with_the_same_name_and_size_get_their_own_pictures():
    a, b = load_track("oval"), load_track("oval")
    b.style = "pink_paper"
    assert not np.array_equal(thumbnail(a, (60, 80)), thumbnail(b, (60, 80)))


def test_mixed_hebrew_and_english_and_numbers_read_correctly():
    assert _display("Saved: המסלול שלי") == "Saved: ילש לולסמה"
    assert _display("מסלול 12") == "12 לולסמ"
    assert _display("Track מסלול") == "Track לולסמ"
    assert _display("שלום, עולם") == "םלוע ,םולש"
    assert _display("לוח Pink board") == "Pink board חול"
    assert _display("בְּת") == "תבְּ"                 # a vowel mark stays with its letter


def pixels(screen):
    return pygame.surfarray.array3d(screen).transpose(1, 0, 2).astype(int)


def mean_in(px, rect):
    return px[rect.top:rect.bottom, rect.left:rect.right].mean()


def test_hovered_card_lifts_and_brightens(tmp_path):
    pygame.init()
    p, layout = picker(tmp_path), PickerLayout(SIZE)
    before = pygame.Surface(SIZE)
    render_picker(before, p, layout)
    thumb2, thumb0 = layout.thumb_rect(2), layout.thumb_rect(0)
    layout.update_hover(p, layout.card_rect(2, lifted=False).center, 1.0)
    assert layout.card_rect(2).top == layout.card_rect(2, lifted=False).top - round(6 * layout.u)
    after = pygame.Surface(SIZE)
    render_picker(after, p, layout)
    assert mean_in(pixels(after), layout.thumb_rect(2)) > mean_in(pixels(before), thumb2) + 5
    assert abs(mean_in(pixels(after), thumb0) - mean_in(pixels(before), thumb0)) < 1    # the others do not dim


def test_mouse_away_settles_back(tmp_path):
    p, layout = picker(tmp_path), PickerLayout(SIZE)
    layout.update_hover(p, layout.card_rect(2, lifted=False).center, 1.0)
    layout.update_hover(p, None, 1.0)
    assert layout.cards_hover.any() == 0 and layout.buttons_hover.any() == 0
    assert layout.card_rect(2) == layout.card_rect(2, lifted=False)


def test_no_hover_behind_a_dialog(tmp_path):
    p, layout = picker(tmp_path), PickerLayout(SIZE)
    p.begin_save()
    layout.update_hover(p, layout.card_rect(2, lifted=False).center, 1.0)
    layout.update_hover(p, layout.race_button.center, 1.0)
    assert layout.cards_hover.any() == 0 and layout.buttons_hover.any() == 0


def test_hovered_button_is_brighter(tmp_path):
    pygame.init()
    p, layout = picker(tmp_path), PickerLayout(SIZE)
    before = pygame.Surface(SIZE)
    render_picker(before, p, layout)
    layout.update_hover(p, layout.race_button.center, 1.0)
    assert layout.buttons_hover.value(("race", -1)) == 1
    after = pygame.Surface(SIZE)
    render_picker(after, p, layout)
    inner = layout.race_button.inflate(-20, -16)
    assert mean_in(pixels(after), inner.move(0, -round(2 * layout.u))) > mean_in(pixels(before), inner)


def test_cards_have_a_shadow(tmp_path):
    from sim.look import ASPHALT
    pygame.init()
    p, layout = picker(tmp_path), PickerLayout(SIZE)
    screen = pygame.Surface(SIZE)
    render_picker(screen, p, layout)
    r = layout.card_rect(1)                          # not the selected card: its ring is there
    below = screen.get_at((r.centerx, r.bottom + round(3 * layout.u)))
    assert sum(below[:3]) < sum(ASPHALT) - 6


def test_narrow_window_keeps_text_in_proportion():
    pygame.init()
    assert PickerLayout((900, 720)).u == 900 / 1280
    assert PickerLayout((1280, 900)).u == 1.0


def test_picker_survives_a_resize(tmp_path, monkeypatch):
    p = picker(tmp_path)
    new, old = PickerLayout((900, 720)), PickerLayout(SIZE)
    pos = new.card_rect(3).center
    assert not old.card_rect(3).collidepoint(pos)           # the old layout would pick another card
    script(monkeypatch, [[pygame.event.Event(pygame.VIDEORESIZE, size=(900, 720), w=900, h=720)],
                         [click(pos)]])
    assert run_app(maker([]), p, size=SIZE, max_frames=4) is None
    assert p.selected == 3


def test_a_new_card_size_does_not_draw_the_track_again(monkeypatch):
    from sim import picker_view
    calls = []
    real = picker_view.render_texture

    def counting(track, ppc):
        calls.append(ppc)
        return real(track, ppc=ppc)

    monkeypatch.setattr(picker_view, "render_texture", counting)
    track = load_track("oval")
    for w in (301, 302, 303):                 # dragging the window: a new size every frame
        assert thumbnail(track, (w, 200)).shape == (200, w, 3)
    assert len(calls) <= 1


def test_the_picture_caches_stay_small():
    from sim import picker_view
    track = load_track("oval")
    for w in range(100, 400, 2):
        thumbnail(track, (w, 100))
    assert len(picker_view._thumbs) <= picker_view.CACHE_SIZE


def test_the_selected_card_has_a_thin_ring_around_it(tmp_path):
    from sim.look import LANE
    pygame.init()
    p, layout = picker(tmp_path), PickerLayout((2560, 1440))
    screen = pygame.Surface((2560, 1440))
    render_picker(screen, p, layout)
    r, u = layout.card_rect(p.selected), layout.u
    gap, width = round(3 * u), max(2, round(2.5 * u))
    ring = screen.get_at((r.centerx, r.top - gap - width // 2))[:3]
    edge = screen.get_at((r.centerx, r.top + 1))[:3]
    assert np.abs(np.array(ring) - LANE).max() < 30          # yellow, just outside the card
    assert np.abs(np.array(edge) - LANE).max() > 60          # the card's own edge is not yellow
