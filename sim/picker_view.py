"""
Drawing the track screen (sim/picker.py holds its state): a grid of cards, each with a
picture of the track from above, its name and a line of facts; the random card has a
kind switch and New / Save buttons, saved cards a small x to delete them, and the last
card is "+" for loading a track file.

The window (sim/broadcast.py) passes events to picker_event() and draws with
render_picker(); PickerLayout says where everything is and what a click hits.
"""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import pygame  # noqa: E402

from sim import library  # noqa: E402
from sim.look import (ASPHALT, BUTTON_LIFT, BUTTON_LIGHT, BUTTON_LIGHT_DARK, BUTTON_LIGHT_ON,  # noqa: E402
                      CURB, FONTS, INK, LANE, MUTED, PANEL, PANEL_2, WHITE, Hover, brighten, round_rect,
                      shadow, smooth_ring, tint)
from sim.draw import render_texture  # noqa: E402
from sim.picker import COLUMNS, RANDOM_KINDS, Card, TrackPicker  # noqa: E402
from sim.track import Track, load_track  # noqa: E402


DOUBLE_CLICK_MS = 400
THUMB_PPC = 2.0           # texture pixels per cm for the card pictures
CARD_LIFT = 6             # how far (u) the card under the mouse rises
CARD_LIGHT = 0.15         # ... and how much brighter it gets
RING_GAP = 3              # the selected card's ring: its distance (u) from the card
RING_WIDTH = 2.5          # ... and its width (u)


_HEB = "\u0590-\u05ff"                      # Hebrew letters and vowel marks
_RUNS = re.compile(rf"[{_HEB}](?:[{_HEB}\s]*[{_HEB}])?|[^{_HEB}\s](?:[^{_HEB}]*[^{_HEB}\s])?|\s+")
_LETTERS = re.compile(r"[\u05d0-\u05ea\u05f0-\u05f4][\u0591-\u05c7]*|.", re.S)   # a letter and its marks


def _hebrew(text: str) -> bool:
    return re.search(f"[{_HEB}]", text) is not None


def _display(text: str) -> str:
    """The text in the order pygame should draw it (pygame draws left to right): each
    Hebrew run is reversed, keeping vowel marks with their letters, and when the text
    starts in Hebrew the runs themselves go right to left. English and numbers keep
    their order."""
    if not _hebrew(text):
        return text
    runs = [("".join(reversed(_LETTERS.findall(r))) if _hebrew(r) else r) for r in _RUNS.findall(text)]
    first = re.search(f"[{_HEB}A-Za-z]", text)
    return "".join(reversed(runs) if _hebrew(first.group()) else runs)


# --- card pictures ------------------------------------------------------------------

_tracks: Dict[object, Tuple[Optional[Track], List[str]]] = {}
_sheets: Dict[object, np.ndarray] = {}
_thumbs: Dict[object, Tuple[np.ndarray, np.ndarray]] = {}   # (sheet, picture), by sheet and size
CACHE_SIZE = 64


def _key(picker: TrackPicker, card: Card):
    """A cache key that changes when the card's track changes."""
    if card.kind == "saved":
        try:
            return str(card.path), card.path.stat().st_mtime_ns
        except OSError:
            return str(card.path), None
    return picker.track_name(card)


def card_track(picker: TrackPicker, card: Card) -> Tuple[Optional[Track], List[str]]:
    """The card's track and its warnings (None if it cannot be read; None for +)."""
    if card.kind == "add":
        return None, []
    key = _key(picker, card)
    if key not in _tracks:
        try:
            if card.kind == "saved":
                _tracks[key] = library.load(card.path)
            else:
                _tracks[key] = (load_track(picker.track_name(card)), [])
        except (ValueError, OSError) as exc:
            _tracks[key] = (None, [str(exc)])
    return _tracks[key]


def _sheet(track: Track) -> np.ndarray:
    """The track's sheet from above (BGR), drawn once per track."""
    key = (str(track.name), track.style, track.floor, track.center_line, track.sheet_cm,
           hash(track.points.tobytes()), hash(track.widths.tobytes()))
    if key not in _sheets:
        tex = render_texture(track, ppc=THUMB_PPC)
        w_cm, h_cm = track.sheet_cm
        (x0, y0), (x1, y1) = np.round(tex.world_to_px(np.array([[0.0, 0.0], [w_cm, h_cm]]))).astype(int)
        _sheets[key] = tex.image[max(0, y0):y1, max(0, x0):x1]
        _trim(_sheets)
    return _sheets[key]


def _trim(cache: dict) -> None:
    """Forget the oldest entries past CACHE_SIZE (dragging the window makes many sizes)."""
    while len(cache) > CACHE_SIZE:
        cache.pop(next(iter(cache)))


def thumbnail(track: Track, size: Tuple[int, int]) -> np.ndarray:
    """The track's sheet from above, fitted into size (w, h) on the panel colour (BGR)."""
    sheet = _sheet(track)
    key = (id(sheet), size)
    hit = _thumbs.get(key)
    if hit is None or hit[0] is not sheet:
        sh, sw = sheet.shape[:2]
        scale = min(size[0] / sw, size[1] / sh)
        tw, th = max(1, round(sw * scale)), max(1, round(sh * scale))
        small = cv2.resize(sheet, (tw, th), interpolation=cv2.INTER_AREA)
        out = np.empty((size[1], size[0], 3), np.uint8)
        out[:] = PANEL[::-1]
        top, left = (size[1] - th) // 2, (size[0] - tw) // 2
        out[top:top + th, left:left + tw] = small
        hit = _thumbs[key] = (sheet, out)
        _trim(_thumbs)
    return hit[1]


_surfaces: Dict[int, Tuple[np.ndarray, pygame.Surface]] = {}


def _picture_surface(picture: np.ndarray) -> pygame.Surface:
    """The card picture as a surface, converted once (pictures are cached, so they live on)."""
    hit = _surfaces.get(id(picture))
    if hit is None or hit[0] is not picture:
        hit = _surfaces[id(picture)] = (picture, _to_surface(picture))
        _trim(_surfaces)
    return hit[1]


def _to_surface(bgr: np.ndarray) -> pygame.Surface:
    rgb = np.ascontiguousarray(bgr[:, :, ::-1])
    return pygame.image.frombuffer(rgb.tobytes(), (rgb.shape[1], rgb.shape[0]), "RGB")


# --- where everything is --------------------------------------------------------------

class PickerLayout:
    """Where the cards and buttons go in a window of the given size, and what a click hits."""

    def __init__(self, size: Tuple[int, int]):
        pygame.font.init()
        self.size = w, h = size
        u = self.u = min(h / 720, w / 1280)      # text keeps its proportions in a narrow window
        self.cards_hover, self.buttons_hover = Hover(), Hover()
        m = round(16 * u)
        self.race_button = pygame.Rect(w - m - round(170 * u), m, round(170 * u), round(44 * u))
        top = self.race_button.bottom + m
        self.grid = pygame.Rect(m, top, w - 2 * m, h - top - round(44 * u))
        self.gap = round(16 * u)
        self.card_w = (self.grid.w - (COLUMNS - 1) * self.gap) // COLUMNS
        self.card_h = round(self.card_w * 0.95)
        self.button_h = round(30 * u)
        self.scroll = 0
        dw, dh = round(560 * u), round(220 * u)
        self.dialog = pygame.Rect((w - dw) // 2, (h - dh) // 2, dw, dh)
        bw = round(150 * u)
        self.yes_button = pygame.Rect(self.dialog.centerx - bw - m // 2, self.dialog.bottom - m - round(44 * u), bw, round(44 * u))
        self.no_button = self.yes_button.move(bw + m, 0)
        self.title_font = pygame.font.SysFont(FONTS, round(30 * u), bold=True)
        self.font = pygame.font.SysFont(FONTS, round(20 * u), bold=True)
        self.small = pygame.font.SysFont(FONTS, round(16 * u))
        self.plus = pygame.font.SysFont(FONTS, round(90 * u), bold=True)

    # card parts, all scrolled; a card under the mouse is lifted, and its parts with it
    def card_rect(self, i: int, lifted: bool = True) -> pygame.Rect:
        row, col = divmod(i, COLUMNS)
        lift = round(CARD_LIFT * self.u * self.cards_hover.value(i)) if lifted else 0
        return pygame.Rect(self.grid.left + col * (self.card_w + self.gap),
                           self.grid.top + row * (self.card_h + self.gap) - self.scroll - lift,
                           self.card_w, self.card_h)

    def thumb_rect(self, i: int) -> pygame.Rect:
        r, p = self.card_rect(i), round(8 * self.u)
        return pygame.Rect(r.left + p, r.top + p, r.w - 2 * p, round(r.h * 0.5))

    def kind_rects(self, i: int) -> List[pygame.Rect]:
        r, p = self.card_rect(i), round(8 * self.u)
        y = r.bottom - 2 * (self.button_h + p)
        seg = (r.w - 2 * p) // len(RANDOM_KINDS)
        return [pygame.Rect(r.left + p + k * seg, y, seg, self.button_h) for k in range(len(RANDOM_KINDS))]

    def new_rect(self, i: int) -> pygame.Rect:
        r, p = self.card_rect(i), round(8 * self.u)
        half = (r.w - 3 * p) // 2
        return pygame.Rect(r.left + p, r.bottom - p - self.button_h, half, self.button_h)

    def save_rect(self, i: int) -> pygame.Rect:
        return self.new_rect(i).move(self.new_rect(i).w + round(8 * self.u), 0)

    def delete_rect(self, i: int) -> pygame.Rect:
        r, s = self.card_rect(i), round(28 * self.u)
        return pygame.Rect(r.right - s - round(4 * self.u), r.top + round(4 * self.u), s, s)

    # scrolling
    def _max_scroll(self, n: int) -> int:
        rows = (n + COLUMNS - 1) // COLUMNS
        return max(0, rows * (self.card_h + self.gap) - self.gap - self.grid.h)

    def scroll_by(self, dy: int, n: int) -> None:
        self.scroll = max(0, min(self._max_scroll(n), self.scroll + dy))

    def scroll_to(self, i: int) -> None:
        """Scroll just enough that card i is fully inside the grid."""
        r = self.card_rect(i)
        if r.top < self.grid.top:
            self.scroll -= self.grid.top - r.top
        elif r.bottom > self.grid.bottom:
            self.scroll += r.bottom - self.grid.bottom
        self.scroll = max(0, self.scroll)

    def update_hover(self, picker: TrackPicker, pos: Optional[Tuple[int, int]], dt: float) -> None:
        """Move the hover animations dt seconds toward what is under the mouse at pos
        (None: the mouse is outside the window). Cards do not react behind a dialog."""
        card = button = None
        if pos is not None:
            if picker.naming is None and picker.confirm_delete is None and self.grid.collidepoint(pos):
                card = next((i for i in range(len(picker.cards))
                             if self.card_rect(i, lifted=False).collidepoint(pos)), None)
            what = self.hit(picker, pos)
            if what is not None and what[0] not in ("card", "add"):
                button = what
        self.cards_hover.update(card, dt)
        self.buttons_hover.update(button, dt)

    def hit(self, picker: TrackPicker, pos: Tuple[int, int]) -> Optional[Tuple[str, int]]:
        """What a left click at pos hits: ("card", i), ("kind", k), ("new", i), ("save", i),
        ("delete", i), ("add", i), ("race", -1), ("yes", -1), ("no", -1) or None."""
        if picker.naming is not None:
            return None
        if picker.confirm_delete is not None:
            if self.yes_button.collidepoint(pos):
                return ("yes", -1)
            return ("no", -1) if self.no_button.collidepoint(pos) else None
        if self.race_button.collidepoint(pos):
            return ("race", -1)
        if not self.grid.collidepoint(pos):
            return None
        for i, card in enumerate(picker.cards):
            if not self.card_rect(i).collidepoint(pos):
                continue
            if card.kind == "random":
                for k, rect in enumerate(self.kind_rects(i)):
                    if rect.collidepoint(pos):
                        return ("kind", k)
                if self.new_rect(i).collidepoint(pos):
                    return ("new", i)
                if self.save_rect(i).collidepoint(pos):
                    return ("save", i)
            if card.kind == "saved" and self.delete_rect(i).collidepoint(pos):
                return ("delete", i)
            return ("add", i) if card.kind == "add" else ("card", i)
        return None


# --- events -----------------------------------------------------------------------------

def ask_json_file() -> Optional[str]:
    """The system's file dialog for a track file; None if cancelled."""
    import tkinter
    from tkinter import filedialog
    root = tkinter.Tk()
    root.withdraw()
    try:
        path = filedialog.askopenfilename(title="Load a track",
                                          filetypes=[("Track files", "*.json"), ("All files", "*.*")])
    finally:
        root.destroy()
    return path or None


class PickerInput:
    """Turns pygame events into calls on the picker. handle() returns "back" for ESC on
    the plain screen (the window goes back to the race, or quits)."""

    def __init__(self, picker: TrackPicker, layout: PickerLayout,
                 ask_file: Callable[[], Optional[str]] = ask_json_file):
        self.picker, self.layout, self.ask_file = picker, layout, ask_file
        self._last_click = (-10 ** 9, -1)

    def handle(self, event) -> Optional[str]:
        p, layout = self.picker, self.layout
        if p.naming is not None:
            if event.type == pygame.TEXTINPUT:
                p.type(event.text)
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_BACKSPACE:
                    p.backspace()
                elif event.key in (pygame.K_RETURN, pygame.K_KP_ENTER):
                    p.confirm_save()
                    layout.scroll_to(p.selected)
                elif event.key == pygame.K_ESCAPE:
                    p.cancel()
            return None
        if p.confirm_delete is not None:
            if event.type == pygame.KEYDOWN:
                if event.key in (pygame.K_RETURN, pygame.K_KP_ENTER, pygame.K_y):
                    p.confirm_delete_yes()
                elif event.key in (pygame.K_ESCAPE, pygame.K_n):
                    p.cancel()
            elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                what = layout.hit(p, event.pos)
                if what == ("yes", -1):
                    p.confirm_delete_yes()
                elif what == ("no", -1):
                    p.cancel()
            return None
        if event.type == pygame.KEYDOWN:
            moves = {pygame.K_LEFT: (-1, 0), pygame.K_RIGHT: (1, 0), pygame.K_UP: (0, -1), pygame.K_DOWN: (0, 1)}
            if event.key in moves:
                p.move(*moves[event.key])
                layout.scroll_to(p.selected)
            elif event.key in (pygame.K_RETURN, pygame.K_KP_ENTER):
                self._activate(p.selected)
            elif event.key == pygame.K_DELETE:
                p.ask_delete(p.selected)
            elif event.key == pygame.K_ESCAPE:
                return "back"
        elif event.type == pygame.MOUSEWHEEL:
            layout.scroll_by(-event.y * round(60 * layout.u), len(p.cards))
        elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            self._click(event.pos)
        return None

    def _activate(self, i: int) -> None:
        """Enter or a double click: race on the card, or load a file on the + card."""
        if self.picker.cards[i].kind == "add":
            self._add(i)
        else:
            self.picker.race()

    def _add(self, i: int) -> None:
        self.picker.select(i)
        path = self.ask_file()
        if path:
            self.picker.add_file(path)
        self.layout.scroll_to(self.picker.selected)

    def _click(self, pos) -> None:
        p = self.picker
        what = self.layout.hit(p, pos)
        if what is None:
            return
        kind, i = what
        now = pygame.time.get_ticks()
        last_t, last_i = self._last_click
        double = kind == "card" and last_i == i and now - last_t <= DOUBLE_CLICK_MS
        self._last_click = (now, i) if kind == "card" else (-10 ** 9, -1)
        if kind == "race":
            p.race()
        elif kind == "card":
            p.select(i)
            if double:
                p.race()
        elif kind == "kind":
            p.select(next(j for j, c in enumerate(p.cards) if c.kind == "random"))
            p.set_kind(i)
        elif kind == "new":
            p.select(i)
            p.new_random()
        elif kind == "save":
            p.select(i)
            p.begin_save()
        elif kind == "delete":
            p.ask_delete(i)
        elif kind == "add":
            self._add(i)


# --- drawing ------------------------------------------------------------------------------

def _text(screen, font, text, color, **where) -> pygame.Rect:
    label = font.render(_display(text), True, color)
    rect = label.get_rect(**where)
    screen.blit(label, rect)
    return rect


def _fit(font, text: str, width: int) -> str:
    """The text, cut with "..." to fit the width."""
    if font.size(text)[0] <= width:
        return text
    while text and font.size(text + "...")[0] > width:
        text = text[:-1]
    return text + "..."


def _button(screen, layout, rect, label, on=False, key=None) -> None:
    """A button; the one under the mouse (its hover key) rises and gets brighter."""
    t = layout.buttons_hover.value(key) if key is not None else 0.0
    rect = rect.move(0, -round(BUTTON_LIFT * layout.u * t))
    color = brighten(LANE, BUTTON_LIGHT_ON * t) if on else brighten(PANEL_2, BUTTON_LIGHT * t)
    round_rect(screen, color, rect, round(8 * layout.u))
    _text(screen, layout.small, label, INK if on else WHITE, center=rect.center)


def _facts(track: Track, warnings: List[str]) -> str:
    w, h = track.sheet_cm
    line = f"{w:.0f} x {h:.0f} cm  ·  lap {track.length / 100:.1f} m"
    return line + ("  ·  " + ", ".join(warnings) if warnings else "")


def _draw_card(screen, picker: TrackPicker, layout: PickerLayout, i: int) -> None:
    u, card = layout.u, picker.cards[i]
    r = layout.card_rect(i)
    selected = i == picker.selected
    lift = layout.cards_hover.value(i)
    radius, blur = round(12 * u), round(10 * u)
    soft = shadow(r.size, radius, blur)
    screen.blit(soft, (r.left - blur, r.top - blur + round((4 + 4 * lift) * u)))
    round_rect(screen, PANEL, r, radius)
    if card.kind == "add":
        pygame.draw.rect(screen, PANEL_2, r, max(2, round(3 * u)), border_radius=round(12 * u))
        _text(screen, layout.plus, "+", LANE, center=(r.centerx, r.centery - round(20 * u)))
        _text(screen, layout.font, card.title, WHITE, center=(r.centerx, r.centery + round(50 * u)))
        _text(screen, layout.small, "a track file (.json)", MUTED, center=(r.centerx, r.centery + round(76 * u)))
    else:
        track, warnings = card_track(picker, card)
        t = layout.thumb_rect(i)
        picture = None
        if track is not None:
            try:
                picture = thumbnail(track, t.size)
            except Exception as exc:            # a file that loads but cannot be drawn
                track, warnings = None, [f"cannot draw this track ({exc})"]
        if picture is not None:
            screen.blit(_picture_surface(picture), t)
        else:
            pygame.draw.rect(screen, PANEL_2, t)
        title = card.title
        if card.kind == "random":
            title = f"Random {RANDOM_KINDS[picker.random_kind][0]} #{picker.random_seed}"
        width = r.w - round(16 * u)
        _text(screen, layout.font, _fit(layout.font, title, width), WHITE, topleft=(t.left, t.bottom + round(6 * u)))
        facts = _facts(track, warnings) if track is not None else (warnings[0] if warnings else "")
        _text(screen, layout.small, _fit(layout.small, facts, width), CURB if warnings else MUTED,
              topleft=(t.left, t.bottom + round(32 * u)))
        if card.kind == "random":
            for k, rect in enumerate(layout.kind_rects(i)):
                _button(screen, layout, rect.inflate(-round(4 * u), 0), RANDOM_KINDS[k][0],
                        on=k == picker.random_kind, key=("kind", k))
            _button(screen, layout, layout.new_rect(i), "New", key=("new", i))
            _button(screen, layout, layout.save_rect(i), "Save...", key=("save", i))
        if card.kind == "saved":
            d = layout.delete_rect(i)
            dt = layout.buttons_hover.value(("delete", i))
            d = d.move(0, -round(BUTTON_LIFT * u * dt))
            round_rect(screen, brighten(INK, BUTTON_LIGHT_DARK * dt), d, d.w // 2)
            _text(screen, layout.font, "x", WHITE, center=d.center)
    if lift > 0:
        tint(screen, r, radius, CARD_LIGHT * lift)
    if selected:                                     # a thin yellow ring, a little outside the card
        gap, width = round(RING_GAP * u), max(2, round(RING_WIDTH * u))
        ring = r.inflate(2 * (gap + width), 2 * (gap + width))
        screen.blit(smooth_ring(ring.size, radius + gap + width, width, LANE + (255,)), ring)


def _draw_dialog(screen, layout: PickerLayout, title: str, body: str, hint: str, buttons: bool) -> None:
    u, d = layout.u, layout.dialog
    dim = pygame.Surface(screen.get_size(), pygame.SRCALPHA)
    dim.fill((0, 0, 0, 150))
    screen.blit(dim, (0, 0))
    round_rect(screen, PANEL, d, round(16 * u))
    _text(screen, layout.title_font, title, WHITE, midtop=(d.centerx, d.top + round(16 * u)))
    box = pygame.Rect(d.left + round(30 * u), d.top + round(70 * u), d.w - round(60 * u), round(48 * u))
    if not buttons:
        round_rect(screen, WHITE, box, round(8 * u))
        _text(screen, layout.font, _fit(layout.font, body, box.w - round(20 * u)) + "|", INK,
              midleft=(box.left + round(10 * u), box.centery))
        _text(screen, layout.small, hint, MUTED, midtop=(d.centerx, box.bottom + round(16 * u)))
    else:
        _text(screen, layout.font, _fit(layout.font, body, box.w), WHITE, center=box.center)
        _button(screen, layout, layout.yes_button, "Delete", on=True, key=("yes", -1))
        _button(screen, layout, layout.no_button, "Keep", key=("no", -1))


def render_picker(screen: pygame.Surface, picker: TrackPicker, layout: PickerLayout) -> None:
    """Draw the whole track screen for the picker's current state."""
    u = layout.u
    screen.fill(ASPHALT)
    # room around the grid, so a lifted card and the selection ring are not cut off
    room = round((CARD_LIFT + RING_GAP + RING_WIDTH) * u) + 2
    screen.set_clip(layout.grid.inflate(2 * room, 2 * room))
    for i in range(len(picker.cards)):
        if layout.card_rect(i).colliderect(layout.grid):
            _draw_card(screen, picker, layout, i)
    screen.set_clip(None)
    _text(screen, layout.title_font, "Choose a track", WHITE,
          midleft=(layout.grid.left, layout.race_button.centery))
    can_race = picker.cards[picker.selected].kind != "add"
    t = layout.buttons_hover.value(("race", -1))
    race = layout.race_button.move(0, -round(BUTTON_LIFT * u * t))
    color = brighten(LANE, BUTTON_LIGHT_ON * t) if can_race else brighten(PANEL_2, BUTTON_LIGHT * t)
    round_rect(screen, color, race, round(10 * u))
    _text(screen, layout.font, "Race  >", INK if can_race else MUTED, center=race.center)
    bottom = layout.grid.bottom + round(22 * u)
    if picker.message:
        _text(screen, layout.small, picker.message, LANE, midleft=(layout.grid.left, bottom))
    else:
        _text(screen, layout.small, "Click a card, then Race (or double click / Enter).  Arrows move, "
              "wheel scrolls, Delete removes a saved track, ESC goes back.", MUTED, midleft=(layout.grid.left, bottom))
    if picker.naming is not None:
        _draw_dialog(screen, layout, "Name this track", picker.naming,
                     "Enter saves, ESC cancels" + (f"  ·  {picker.message}" if picker.message else ""), buttons=False)
    elif picker.confirm_delete is not None:
        title = picker.cards[picker.confirm_delete].title
        _draw_dialog(screen, layout, "Delete this track?", title, "", buttons=True)
