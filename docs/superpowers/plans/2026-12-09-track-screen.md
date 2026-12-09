# Track Screen Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** a track selection screen (a grid of cards: fixed, random with save, saved with delete, `+` to load a JSON file) in the broadcast window.

**Architecture:** `sim/library.py` keeps the saved tracks folder, and `sim/picker.py` holds the screen's state without drawing. `sim/picker_view.py` draws the screen. `sim/broadcast.py` switches between the track screen and the race. `load_track` also finds saved tracks by title.

**Tech Stack:** Python 3, pygame, OpenCV, `tkinter.filedialog`, pytest.

**Spec:** [docs/superpowers/specs/2026-12-09-track-screen-design.md](../specs/2026-12-09-track-screen-design.md)

## Global Constraints

- Saved tracks: `tracks/` at the project root, Track JSON, full shape. The JSON `name` is the user's title.
- Existing behaviour stays: `--track <name>` starts the race at once; `random:`, `long:` and `board:` give the same tracks; `--car` has no track screen.
- File names written by cv2 must be ASCII (cv2 fails silently on non-ASCII paths), so recording stems are made file-safe.
- Tests need no screen (`SDL_VIDEODRIVER=dummy`), no file dialog, and write only to `tmp_path`.
- Commits end with `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.

## Review Focus

1. A Hebrew title: file name, display, `--track "<title>"`, and the recording file name. Tests in Tasks 2, 3 and 5.
2. A loaded file with a missing field, bad JSON, or a road that crosses itself or leaves its sheet. Test in Task 2.
3. Two saves with the same title. Test in Task 2.
4. Deleting the selected card, or the last saved card: the selection stays valid. Test in Task 3.
5. Many saved tracks (more than fit): scrolling keeps the selected card in view. Test in Task 4.

---

### Task 1: The track file keeps the center line, and generated tracks round-trip

**Files:** modify `sim/track.py`; test `tests/sim/test_track.py`.

**Interfaces:** produces `Track.to_json(path)`, which also writes `"center_line"`, and `Track.from_json(path)`, which reads it (default `True`).

- [ ] Write the failing test `test_generated_track_round_trips_through_json`:
  - `board:5` is saved with `to_json` and read back with `from_json`;
  - the style, floor, sheet and `center_line` are equal;
  - the point count is within 2, and the points are within 0.5 cm of the original (nearest-point distance);
  - the widths are within 0.3 cm.
- [ ] Run `python -m pytest tests/sim/test_track.py -q`. Expected: FAIL (`center_line` lost).
- [ ] Implement it.
- [ ] Run `python -m pytest tests/sim -q`. Expected: all pass.
- [ ] Commit — `feat: track files keep the center line`

### Task 2: `sim/library.py`, the saved tracks

**Files:** create `sim/library.py`; test `tests/sim/test_library.py`.

**Interfaces:** produces
- `TRACKS_HOME = <project root>/tracks`
- `class TrackFileError(ValueError)`
- `@dataclass SavedTrack: title: str; path: Path`
- `list_saved(folder=TRACKS_HOME) -> List[SavedTrack]` (sorted by title)
- `save(track, title, folder=TRACKS_HOME) -> Path` (a copy of the track with `name = title`; the file name is `slug(title)`, with `_2`, `_3`, … if taken)
- `load(path) -> Tuple[Track, List[str]]`:
  - raises `TrackFileError("<file>: <reason>")` for a missing file, bad JSON, a missing field, a road off its sheet, or a road that crosses itself;
  - returns warnings like `"tight turn: 9.0 cm"` when a turn is tighter than `car_specs.MIN_TURN_RADIUS_CM`.
- `import_file(path, folder=TRACKS_HOME) -> Tuple[Path, List[str]]` (`load`, then `save` under the track's own name, or the file stem if it has none)
- `delete(path) -> None`
- `find(title, folder=TRACKS_HOME) -> Optional[Path]`
- `slug(title) -> str` (Hebrew and other letters kept, `\/:*?"<>|` removed, spaces become `_`, empty becomes `track`)

- [ ] Write the failing tests:
  - `test_save_then_load_gives_the_same_track`;
  - `test_same_title_twice_gives_two_files`;
  - `test_hebrew_title_is_kept`: `save(..., "המסלול שלי")`, then `list_saved()[0].title == "המסלול שלי"` and `find("המסלול שלי")` is the file;
  - `test_delete_removes_the_file`;
  - `test_bad_files_are_clear_errors_and_nothing_is_copied`: missing, not JSON, no `control_points`, crossing itself (a figure 8), off its sheet. Each raises `TrackFileError` naming the file, and `tmp_path/"tracks"` stays empty;
  - `test_a_too_tight_turn_loads_with_a_warning`.
- [ ] Run `python -m pytest tests/sim/test_library.py -q`. Expected: FAIL (no module).
- [ ] Implement it. For the off-sheet and crossing checks, use `check_track` problems other than the radius one.
- [ ] Run the tests. Expected: PASS.
- [ ] Commit — `feat: a library of saved tracks`

### Task 3: `TrackPicker`, the track screen's state

**Files:** create `sim/picker.py`; test `tests/sim/test_picker.py`.

**Interfaces:**
- Consumes `library` (Task 2) and `load_track`.
- Produces:
  - `FIXED = (("Dark mat", "dark_mat"), ("White board", "white_board"), ("Oval", "oval"), ("Wide oval", "wide_oval"))`
  - `RANDOM_KINDS = (("A0", "random"), ("Board", "board"), ("Long", "long"))`
  - `COLUMNS = 4`
  - `@dataclass Card: kind: str  # "fixed" | "random" | "saved" | "add"; title: str; track_name: Optional[str]; path: Optional[Path]`
  - `class TrackPicker(folder=TRACKS_HOME, rng=None)` with:
    - attributes `cards`, `selected`, `random_kind`, `random_seed`, `naming: Optional[str]` (the name box text, or `None` when closed), `confirm_delete: Optional[int]`, `message: Optional[str]`, `chosen: Optional[str]` (the `load_track` name to race on, set by `race()`);
    - methods `refresh()`, `select(i)`, `move(dx, dy)`, `set_kind(i)`, `new_random()`, `begin_save()`, `type(text)`, `backspace()`, `confirm_save()`, `cancel()`, `ask_delete(i)`, `confirm_delete_yes()`, `add_file(path)`, `race()`, and `track_name(card) -> str`.
    - A saved card's `track_name` is its title.

- [ ] Write the failing tests (with `folder=tmp_path` and a seeded `rng`):
  - `test_cards_are_fixed_random_saved_add`;
  - `test_new_random_changes_the_track_and_kind_switches`;
  - `test_save_adds_a_selected_saved_card` (`begin_save`, `type("S bend")`, `confirm_save`);
  - `test_empty_name_is_refused` (a message, no file);
  - `test_delete_asks_then_removes_and_selection_stays_valid`: delete the last card's neighbour while it is selected;
  - `test_add_file_selects_the_new_card_and_bad_file_shows_message`;
  - `test_race_gives_the_track_name`;
  - `test_move_wraps_inside_the_grid`.
- [ ] Run `python -m pytest tests/sim/test_picker.py -q`. Expected: FAIL.
- [ ] Implement it.
- [ ] Run the tests. Expected: PASS.
- [ ] Commit — `feat: track screen state`

### Task 4: Drawing the track screen, and the window switching screens

**Files:** create `sim/picker_view.py`; modify `sim/broadcast.py`, `sim/session.py`; test `tests/sim/test_picker_view.py`.

**Interfaces:**
- `PickerLayout(size)`:
  - `card_rect(i)`, scrolled by `scroll`;
  - `hit(picker, pos) -> Optional[Tuple[str, int]]`: `("card", i)`, `("kind", k)`, `("new", i)`, `("save", i)`, `("delete", i)`, `("add", i)`, `("race", -1)`, `("yes", -1)` or `("no", -1)`;
  - `scroll_to(i)`.
- `render_picker(screen, picker, layout)`.
- `thumbnail(track, size) -> np.ndarray` (BGR, cached by track name).
- `sim.session`: `Action.TRACKS`, which sets `session.want_tracks = True` and ends a recording. `MENU_ITEMS` becomes `("Resume", "Restart", "Tracks", "Quit")`, and the key `T` gives `Action.TRACKS`.
- `run_app(make_session, picker, session=None, size=(1280, 720), max_frames=None)` in `sim/broadcast.py`:
  - it shows the picker while `session is None` or `session.want_tracks`;
  - when `picker.chosen` is set, it closes the old session and builds `make_session(name)`;
  - `run_window` stays for `--car`.
- Text typing in the name box uses `pygame.TEXTINPUT`.
- Hebrew display: a title with Hebrew letters is drawn reversed (`_display(title)`).

- [ ] Write the failing tests (headless):
  - `test_render_picker_draws_cards`: there are thumbnails, and the cards' pixels differ from the background;
  - `test_click_card_then_race_starts_a_session_on_it`: drive `run_app` with posted pygame events (click a card, click Race), and `make_session` was called with that card's track name;
  - `test_tracks_action_returns_to_the_picker`;
  - `test_scroll_keeps_the_selected_card_in_view` (12 saved tracks, select the last one);
  - `test_hebrew_title_is_drawn_reversed`.
- [ ] Run `python -m pytest tests/sim/test_picker_view.py tests/sim/test_session.py tests/sim/test_broadcast.py -q`. Expected: the new tests FAIL.
- [ ] Implement it. Update any existing test that used `NEXT_TRACK` through the menu.
- [ ] Run `python -m pytest tests/sim -q`. Expected: all pass.
- [ ] Commit — `feat: track selection screen in the broadcast window`

### Task 5: `simulate.py`, saved titles in `load_track`, ASCII recording names, README

**Files:** modify `simulate.py`, `sim/track.py` (`load_track` falls back to `library.find`), `sim/session.py` (recording stem); test `tests/sim/test_simulate_cli.py`, `tests/sim/test_session.py`; README.

- [ ] Write the failing tests:
  - `test_load_track_finds_a_saved_title` (monkeypatch `library.TRACKS_HOME` to `tmp_path`);
  - `test_recording_name_is_ascii_for_a_hebrew_title`;
  - `test_no_track_opens_the_picker` (monkeypatch `sim.broadcast.run_app` to record its call; `simulate.main([])` calls it with `session=None`).
- [ ] Run them. Expected: FAIL.
- [ ] Implement it:
  - without `--track`, `simulate.py` runs `run_app(make_session, TrackPicker())`;
  - with `--track`, it builds the session first and still uses `run_app`, so `T` can open the screen;
  - `--car` is unchanged.
- [ ] README: a section "Choosing, saving and loading tracks". It covers the screen, the random card, saving with a name, `tracks/`, deleting, the `+` card, the JSON format (fields and an example), how to share a track (send the file, or commit it), and `--track "<title>"`.
- [ ] Run `python -m pytest -q`. Expected: all pass.
- [ ] Commit — `feat: simulate.py opens on the track screen`
