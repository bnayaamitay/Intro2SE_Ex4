# Track selection screen: design

## Intent

The simulator is for the project and for anyone else who wants to use it. Today the window
starts straight on one track (`--track`), and `T` steps through a fixed order. A screen of
track cards makes it easy to choose a track, to keep a random track you liked under your own
name, and to load a track file someone else sent you. Loading a track from a photo comes
later, as a separate issue, and will plug into the same `+` card and the same saved tracks.

## Goals

- `python simulate.py` (without `--track`) opens on the **track screen**: a grid of cards
  (layout A of the mockups), in rows:
  - **Tracks:** dark mat, white board, oval and wide oval;
  - **Random:** one card with a kind switch (A0 sheet / Board 70 x 100 / Long mat) and two
    buttons. `New` draws another random track of that kind, and `Save…` keeps it under a name;
  - **Saved:** one card per saved track, with a small `×` to delete it (asks first);
  - a **`+` card:** load a track file (JSON in the project's track format).
- Each card shows a picture of the track from above, its name and a line of facts (sheet size
  in cm, lap length in m).
- A click selects a card, and `Race ▶` (or a double click, or Enter) starts the race. In the
  race, `ESC` → `Tracks` (and the key `T`) goes back to the track screen.
- `--track <name>` still starts straight on that track, as now, and so do scripts and tests.
  Saved tracks can be named there too (`--track "My favorite S"`).
- The README explains saving, loading, deleting, where the files are, and how to share a
  track with someone.

## Non-goals

- Loading a photo (the next issue).
- Editing a track's shape in the window.
- The track screen in car mode (`--car`): there is one real track.

## Approaches (layout)

The user saw three mockups and chose **A, a grid of cards**: everything is visible at
once, which suits 5-20 tracks. B, a carousel, shows one track large but is slow to search.
C, a list with a preview, suits many tracks but looks less like a game.

## Design

### Saved tracks

- Saved tracks are files in `tracks/` at the project root, one JSON file per track, in the
  same format as `sim/tracks/*.json`. The format gets two optional fields: `title` (the name
  the user chose, any language) and `center_line` (default true).
- The **full shape** is saved, not the random number, so a saved track stays the same even if
  the track generator changes.
- File name: the title made file-safe. If a file of that name exists, a number is added.
- Saving asks for a name in a small box in the window (type, `Backspace`, `Enter` saves, `ESC`
  cancels). An empty name is not accepted. Hebrew names are shown right to left.
- `tracks/` is part of the project (not git-ignored), so a saved track can be committed and
  shared.

### Loading a file (`+`)

- `+` opens the system's file dialog (`tkinter.filedialog`, standard library) for `.json`
  files.
- The file is read as a track, and must pass the same check as generated tracks: it stays on
  its sheet and never crosses itself. A turn tighter than the car's tightest is allowed, but
  the card shows a warning (`tight turn: 9 cm`), because someone may want to try it.
- A good file is copied into `tracks/` and shows as a new card, selected. A bad file shows a
  short message on the screen (what is wrong) and changes nothing.

### Parts

- `sim/library.py`: the saved tracks folder. It lists, saves, loads and deletes tracks, and
  checks loaded files. It has no window code, so it can be tested.
- `sim/picker.py`: `TrackPicker`, the state of the track screen without drawing. It holds
  the cards, the selection, the random kind and number, the name box, messages and the
  delete confirmation. It turns keys and clicks into actions, as `Session` does.
- `sim/picker_view.py`: draws the track screen, and the card pictures (rendered once from
  the track's top-down texture, at low resolution, and cached).
- `sim/broadcast.py`: the window shows the track screen or the race. Choosing a track
  starts a new `Session` on it. `T` / `ESC → Tracks` go back to the screen.
- `simulate.py`: without `--track` it starts on the track screen. `load_track` also finds
  saved tracks by title.

### Keys on the track screen

| Key / mouse | Action |
|---|---|
| click | select a card (or press its button) |
| double click, `Enter` | race on the selected card |
| arrows | move the selection |
| mouse wheel | scroll when there are more cards than fit |
| `ESC` | back to the race (if one is running), or quit |

## Tests (no screen)

- `library`:
  - save then load gives the same track: points within 0.5 cm, the same widths, style,
    floor and center line;
  - two saves with the same title give two files;
  - deleting removes the file;
  - a file that does not exist, is not JSON, lacks fields, crosses itself or leaves its
    sheet gives a clear error, and nothing is copied;
  - a too-tight turn loads, with a warning.
- `TrackPicker`:
  - the fixed cards, then the random card, then the saved cards, then `+`;
  - `New` changes the random track, and `Save…` with a name adds a saved card;
  - an empty name is refused;
  - delete asks first, then removes the card;
  - Enter on a card gives that track to start.
- The window renders the track screen headless, and a click on a card and then Race starts
  a session on that track.
- `simulate.py --track "<saved title>"` starts on the saved track.

## Left to the builder

- The exact card size, the colors (the window's existing palette) and the scrolling.
- How the kind switch and the buttons are drawn on the random card.
