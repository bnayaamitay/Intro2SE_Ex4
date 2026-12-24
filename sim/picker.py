"""
The track screen, without drawing it: which cards there are, which one is selected,
the random card's kind and number, the name box, the delete question and messages.

The window (sim/picker_view.py) turns clicks and keys into calls on this object and
draws what it holds, so all of it can be tested without a screen.

Cards, in this order: the fixed tracks, one random card, the saved tracks (tracks/),
and a "+" card for loading a track file.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

import numpy as np

from sim import library
from sim.library import TrackFileError
from sim.track import load_track

FIXED = (("Real mat", "real_mat"), ("Real mat 2", "real_mat2"), ("Real board", "real_board"),
         ("Real board 2", "real_board2"), ("Dark mat", "dark_mat"), ("White board", "white_board"),
         ("Oval", "oval"), ("Wide oval", "wide_oval"))
RANDOM_KINDS = (("A0", "random"), ("Board", "board"), ("Long", "long"))
COLUMNS = 4
MAX_TITLE = 40


@dataclass
class Card:
    kind: str                       # "fixed", "random", "saved" or "add"
    title: str
    track_name: Optional[str]       # load_track name of a fixed card
    path: Optional[Path]            # file of a saved card


class TrackPicker:
    def __init__(self, folder=None, rng: Optional[np.random.Generator] = None):
        self.folder = Path(folder) if folder is not None else library.TRACKS_HOME
        self.rng = rng if rng is not None else np.random.default_rng()
        self.random_kind = 0
        self.random_seed = self._draw_seed()
        self.selected = 0
        self.naming: Optional[str] = None
        self.confirm_delete: Optional[int] = None
        self.message: Optional[str] = None
        self.chosen: Optional[str] = None
        self.cards: List[Card] = []
        self.refresh()

    # --- the cards -------------------------------------------------------------------

    def refresh(self) -> None:
        cards = [Card("fixed", title, name, None) for title, name in FIXED]
        cards.append(Card("random", "Random", None, None))
        cards += [Card("saved", s.title, None, s.path) for s in library.list_saved(self.folder)]
        cards.append(Card("add", "Load a track", None, None))
        self.cards = cards
        self.selected = max(0, min(self.selected, len(cards) - 1))

    def track_name(self, card: Card) -> Optional[str]:
        """What load_track needs to build this card's track (None for the + card)."""
        if card.kind == "fixed":
            return card.track_name
        if card.kind == "random":
            return f"{RANDOM_KINDS[self.random_kind][1]}:{self.random_seed}"
        if card.kind == "saved":
            return str(card.path)
        return None

    def select(self, i: int) -> None:
        self.selected = max(0, min(int(i), len(self.cards) - 1))
        self.message = None

    def move(self, dx: int, dy: int) -> None:
        self.select(self.selected + dx + dy * COLUMNS)

    # --- the random card ---------------------------------------------------------------

    def _draw_seed(self) -> int:
        return int(self.rng.integers(1, 100000))

    def set_kind(self, i: int) -> None:
        self.random_kind = int(i) % len(RANDOM_KINDS)

    def new_random(self) -> None:
        self.random_seed = self._draw_seed()

    # --- saving -------------------------------------------------------------------------

    def begin_save(self) -> None:
        self.naming = ""
        self.message = None

    def type(self, text: str) -> None:
        if self.naming is not None:
            self.naming = (self.naming + text)[:MAX_TITLE]

    def backspace(self) -> None:
        if self.naming:
            self.naming = self.naming[:-1]

    def confirm_save(self) -> None:
        if self.naming is None:
            return
        title = self.naming.strip()
        if not title:
            self.message = "Type a name for the track first"
            return
        random_card = next(c for c in self.cards if c.kind == "random")
        path = library.save(load_track(self.track_name(random_card)), title, self.folder)
        self.naming = None
        self._refresh_and_select(path)
        self.message = f"Saved: {title}"

    def cancel(self) -> None:
        self.naming = None
        self.confirm_delete = None

    # --- deleting -------------------------------------------------------------------------

    def ask_delete(self, i: int) -> None:
        if 0 <= i < len(self.cards) and self.cards[i].kind == "saved":
            self.confirm_delete = i

    def confirm_delete_yes(self) -> None:
        if self.confirm_delete is None:
            return
        card = self.cards[self.confirm_delete]
        library.delete(card.path)
        self.confirm_delete = None
        self.refresh()
        self.message = f"Deleted: {card.title}"

    # --- loading a file -------------------------------------------------------------------

    def add_file(self, path) -> None:
        try:
            new, warnings = library.import_file(path, self.folder)
        except TrackFileError as exc:
            self.message = str(exc)
            return
        self._refresh_and_select(new)
        title = self.cards[self.selected].title
        self.message = f"Loaded: {title}" + (f" ({', '.join(warnings)})" if warnings else "")

    def _refresh_and_select(self, path: Path) -> None:
        self.refresh()
        for i, c in enumerate(self.cards):
            if c.path == path:
                self.selected = i

    # --- racing ---------------------------------------------------------------------------

    def race(self) -> None:
        """Set `chosen` to the selected card's track (the + card does not race)."""
        name = self.track_name(self.cards[self.selected])
        if name is not None:
            self.chosen = name
