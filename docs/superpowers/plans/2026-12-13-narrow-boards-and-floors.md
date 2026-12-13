# Narrow boards, the real mat and more floors Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A simulator test environment for #40: narrow boards, a copy of the real mat, four
new floors, any track on any floor, and a per-floor measurement of the current driver.

**Architecture:** Floors live in `sim/draw.py` (`FLOORS`, `_floor`). A `@<floor>` suffix in
`load_track` replaces a track's floor. The generator's `Kind` gains per-kind radius bands,
margin, minimum radius, floor list and scaling, with defaults that keep the existing kinds
unchanged. The real mat is a JSON track at real size. A new `sim/floors.py` runs groups on
every floor and prints one table.

**Tech Stack:** Python 3.13, numpy, OpenCV, pytest.

**Spec:** `docs/superpowers/specs/2026-12-13-narrow-boards-and-floors-design.md`

## Global Constraints

- No driver change.
- Existing kinds (`random`, `long`, `board`), the traced tracks and the existing floors give
  exactly the same tracks and pictures as before (same seeds).
- At most 4 sim workers.
- Repo text in English, minimal references to the course.

## Review Focus

- `name@floor` on a saved track title or a .json path that itself contains `@`: the last `@`
  is the split, and the floor part must be a known floor; otherwise the whole name is a
  track name (so a title like "Me@home" still loads). Test in Task 2.
- A narrow seed where every attempt fails: the stadium fallback must still respect the
  narrow margin and width. Test in Task 3.
- `real_mat` must not be scaled by `fit_to_car` (its turns are below the car's limit on
  purpose). Test in Task 4.
- The floor sweep with a group whose scenario name already has `@`: the sweep replaces the
  floor rather than appending a second `@`. Test in Task 5.
- The new floors in the library (saved tracks): accepted by validation. Test in Task 1.

---

### Task 1: Four new floors

**Files:**
- Modify: `sim/draw.py` (`FLOORS`, `_floor`, module docstring), `sim/track.py:73` (floor comment)
- Test: `tests/sim/test_floors.py` (new)

**Interfaces:**
- Produces: `FLOORS` keys `light_wood`, `grey_wood`, `dark_carpet`, `light_tiles` (plus the
  existing three). `render_texture(track)` draws them.

- [ ] **Step 1: Write the failing tests** in `tests/sim/test_floors.py`:
  - `test_new_floors_exist`: the four names are in `FLOORS`.
  - `test_light_wood_matches_the_real_floor`: render `board:2000` with its floor replaced by
    `light_wood` (`dataclasses.replace` or a copy with `.floor` set); in the floor area
    outside the sheet (e.g. the top 40 cm band), the median BGR is within 8 of
    (112, 116, 112) per channel and the per-channel std is between 6 and 22.
  - `test_each_floor_differs_from_the_paper`: for each floor, its median differs from the
    pink paper's median by more than 0 (sanity: the floor is drawn) and the picture has no
    pixel left at (0, 0, 0) in the floor band.
  - `test_existing_floor_pictures_unchanged`: md5 of `render_texture(load_track("board:2000")).image`
    equals the value recorded before the change (record it in Step 2 from the current code).
  - `test_library_accepts_new_floor`: `sim.library._field_problem` on a valid dict with
    `floor="light_wood"` returns None.
- [ ] **Step 2: Record the md5 from the unchanged code, then run** `python -m pytest tests/sim/test_floors.py -q`
  Expected: the new-floor tests fail (KeyError / assertion), the md5 test passes.
- [ ] **Step 3: Implement** the four floors in `FLOORS` and `_floor`. Colours (BGR base):
  `light_wood` (112, 116, 112) with plank lines every 10-14 cm a little darker and
  per-pixel grain noise (Gaussian, sigma about 12); `grey_wood` (95, 98, 100) with darker
  plank lines and grain; `dark_carpet` (45, 42, 40) with fine noise (sigma about 8), no
  lines; `light_tiles` (215, 218, 220) with 30 cm grout lines (175, 178, 180). The new
  floors draw their noise from a generator of their own (`np.random.default_rng` seeded
  from `rng.integers`) only inside their own branch, so the existing branches consume
  `rng` exactly as before.
- [ ] **Step 4: Run** `python -m pytest tests/sim/test_floors.py tests/sim/test_library.py -q` → all pass.
- [ ] **Step 5: Commit** `feat: four new floors, light_wood measured from the real floor (#40)`

### Task 2: Any track on any floor

**Files:**
- Modify: `sim/track.py` (`load_track`, `TRACK_NAMES`)
- Test: `tests/sim/test_floors.py`

**Interfaces:**
- Consumes: `FLOORS` (Task 1).
- Produces: `load_track("<name>@<floor>") -> Track` with `.floor == floor`, same points,
  widths, style and name as `load_track("<name>")`.

- [ ] **Step 1: Write the failing tests**:
  - `test_floor_override`: `load_track("board:2000@light_wood")` has floor `light_wood` and
    `np.array_equal` points with `load_track("board:2000")`.
  - `test_unknown_floor_lists_the_floors`: `load_track("board:2000@lava")` raises
    `ValueError` whose message contains `light_wood`.
  - `test_at_sign_in_a_saved_title`: save a track titled `Me@home` into a tmp library folder
    (monkeypatch `library.TRACKS_HOME`), `load_track("Me@home")` loads it.
- [ ] **Step 2: Run** them → fail.
- [ ] **Step 3: Implement**: if the name contains `@` and the part after the last `@` is in
  `FLOORS`, load the part before it and return a copy with that floor (`copy.copy` then set
  `.floor`, so the cached original is not changed); if that part is not a floor and no
  track of the whole name exists, raise `ValueError` listing the floors. Add
  `<name>@<floor>` to `TRACK_NAMES`.
- [ ] **Step 4: Run** `python -m pytest tests/sim -q` → pass.
- [ ] **Step 5: Commit** `feat: load_track("<name>@<floor>") puts any track on any floor (#40)`

### Task 3: Narrow boards

**Files:**
- Modify: `sim/generate.py` (`Kind`, `KINDS`, `NAME_PREFIX`, `SEED_STREAM`, `_random_corners`,
  `_radii`, `_stadium`, `generate_track`, `generate_unscaled_track`), `sim/track.py`
  (`load_track` prefixes, `TRACK_NAMES`)
- Test: `tests/sim/test_narrow_boards.py` (new)

**Interfaces:**
- Consumes: `FLOORS` keys (Task 1).
- Produces: kind `"narrow"`, names `narrow:<seed>`; `Kind` fields with defaults
  `radius_bands=RADIUS_BANDS`, `margin_cm=SHEET_MARGIN_CM`, `min_radius_cm=MIN_RADIUS_CM`,
  `floors=("dark_mat", "tiles", "wood")`, `scale_to_car=True`.

- [ ] **Step 1: Write the failing tests** (seeds 2000..2019):
  - `test_existing_kinds_unchanged`: for these, (floor, style, len(points),
    round(points.sum(), 4), round(widths.sum(), 4)) equal the values recorded on 2026-12-13
    before the change:
    `board:2000 wood pink_paper 165 13175.9017 2484.5812`,
    `board:2007 dark_mat white_paper 183 15554.9992 3002.3216`,
    `random:2000 dark_mat white_paper 219 23646.8489 4931.1006`,
    `random:2013 tiles white_paper 222 23925.7958 5933.415`,
    `long:3 tiles dark_mat 1926 689469.0772 43776.0786`.
  - `test_narrow_is_real_size`: sheet is (70, 100).
  - `test_narrow_roads_are_narrow`: mean width of each in [12, 15]; all widths in
    [12 * 0.85, 15 * 1.15].
  - `test_narrow_turns_are_tight`: every track's tightest turn >= 9.0 cm (curvature
    sampling tolerance); at least 10 of the 20 have a turn under 12 cm.
  - `test_narrow_stays_on_the_sheet`: `check_track(t, min_radius_cm=9.0, margin_cm=2.0)`
    has no "sheet" problem for each.
  - `test_narrow_floors_vary`: the 20 tracks use at least 4 distinct floors, all in `FLOORS`.
  - `test_narrow_is_deterministic`: two loads of `narrow:2003` have equal points.
  - `test_narrow_fallback_respects_margin`: with `KINDS["narrow"]` replaced by one whose
    `attempts` is 0 (monkeypatch), `generate_track(5, "narrow")` is the stadium: on the
    sheet with a 2 cm margin and width in [12*0.85, 15*1.15].
- [ ] **Step 2: Run** `python -m pytest tests/sim/test_narrow_boards.py -q` → the narrow
  tests fail, `test_existing_kinds_unchanged` passes.
- [ ] **Step 3: Implement**: the new `Kind` fields (with the defaults above, at the end of the
  dataclass); `_random_corners` uses `kind.margin_cm`, `_radii` uses `kind.radius_bands`,
  the floor draw uses `kind.floors`, the check uses `kind.min_radius_cm` and
  `kind.margin_cm`, the stadium uses the kind's margin, and `generate_track` scales only
  when `kind.scale_to_car`. `KINDS["narrow"] = Kind(BOARD_CM, (4, 6), 0.35, (0.2, 0.6),
  (0.45, 0.40, 0.15), (12.0, 15.0), 0.0, 300, False, 120.0, radius_bands=((9.5, 12.0),
  (14.0, 25.0), (30.0, 45.0)), margin_cm=2.0, min_radius_cm=9.5, floors=tuple(FLOORS),
  scale_to_car=False)` (`FLOORS` order fixed; import it lazily or list the seven names
  here to avoid a draw<->generate import cycle: `draw` imports `generate`, so list them).
  Style and center line as for boards. `SEED_STREAM["narrow"] = 3`, prefix `narrow`.
  `load_track` accepts `narrow:<seed>`.
- [ ] **Step 4: Run** `python -m pytest tests/sim -q` → pass.
- [ ] **Step 5: Commit** `feat: narrow boards: 12-15 cm roads, turns down to 9.5 cm, real size (#40)`

### Task 4: The real mat

**Files:**
- Create: `sim/tracks/real_mat.json`
- Modify: `sim/track.py` (`load_track`: `real_mat` without `fit_to_car`; `TRACK_NAMES`)
- Test: `tests/sim/test_real_mat.py` (new)

**Interfaces:**
- Produces: `load_track("real_mat")`.

- [ ] **Step 1: Write the failing tests**:
  - `test_real_mat_is_real_size`: sheet (100, 70); `tightest_turn_cm` in [8.5, 11.5] (not
    scaled to 13.8).
  - `test_real_mat_road`: mean width in [11.5, 13.5]; style `pink_paper`; floor `light_wood`.
  - `test_real_mat_is_one_clean_loop`: `check_track(t, min_radius_cm=0.1, gap_cm=-0.5 *
    widths.max(), margin_cm=0.0)` is empty (the library's lenient check); the road's outer
    edge stays at least 1 cm inside the sheet.
- [ ] **Step 2: Run** → fail (unknown track).
- [ ] **Step 3: Trace** the center line from the rectified overhead image (800 x 560 px = 100 x
  70 cm, 8 px/cm): follow a rough hand path; at each point search across the road for the
  two solid edge lines; the center is their midpoint and the width their distance; smooth
  and keep about 40-60 control points with per-point widths, in the car's driving direction
  (up the left side in the image). Check by drawing the traced road over the image. The
  tracer is a scratch script, not repo code. `center_line: true`, `line_cm` about 0.6.
  Load `real_mat` from `TRACKS_DIR` without `fit_to_car`.
- [ ] **Step 4: Run** `python -m pytest tests/sim -q` → pass.
- [ ] **Step 5: Commit** `feat: real_mat: the real pink mat at its real size (#40)`

### Task 5: Benchmark groups and the floor sweep

**Files:**
- Modify: `sim/benchmark.py` (`benchmark_scenarios`, docstring)
- Create: `sim/floors.py`
- Test: `tests/sim/test_floor_sweep.py` (new)

**Interfaces:**
- Consumes: `narrow:<seed>`, `real_mat`, `name@floor`.
- Produces: groups `narrow` (`narrow:2000..2019`, seed 0) and `real_mat` (seeds 0..9);
  `sim.floors.sweep_scenarios(groups, floors) -> Dict[str, Dict[str, List[Scenario]]]`
  (floor -> group -> scenarios); `sim.floors.table(results) -> str` (Markdown);
  `python -m sim.floors [--workers N] [--params P] [--groups ...] [--floors ...] [--seconds S] [--out F]`.

- [ ] **Step 1: Write the failing tests**:
  - `test_benchmark_has_new_groups`: `narrow` has 20 scenarios, `real_mat` 10.
  - `test_sweep_puts_each_group_on_each_floor`: for groups {narrow, real_mat, board} and all
    floors, each scenario track ends with `@<floor>` and appears once per floor.
  - `test_sweep_replaces_an_existing_floor`: a scenario `real_mat@tiles` swept onto
    `dark_carpet` is `real_mat@dark_carpet`.
  - `test_table_has_a_row_per_floor_and_group`: `table()` on fake `Summary` results has the
    floor and group names, mean progress, exits and stuck counts.
  - `test_workers_capped_at_4`: `main(["--workers", "9", ...])` refuses (exit code != 0).
  - `test_one_tiny_sweep_runs`: `main` with one floor, group `real_mat`, `--seconds 2`,
    `--workers 1` returns 0 and prints a table.
- [ ] **Step 2: Run** → fail.
- [ ] **Step 3: Implement** `sim/floors.py` on top of `run_benchmark` (same race function and
  pool), default groups narrow, real_mat, board; default floors all of `FLOORS`.
- [ ] **Step 4: Run** `python -m pytest tests/sim -q` → pass.
- [ ] **Step 5: Commit** `feat: python -m sim.floors: every group on every floor (#40)`

### Task 6: Baseline measurement and docs

**Files:**
- Modify: `README.md` (the new kind, real_mat, floors, `@floor`, the sweep command, the
  baseline table)

- [ ] **Step 1: Run** `python -m sim.floors --workers 4 --out output/floors_baseline.md` (the
  current default parameters). Expected: it finishes; save the table.
- [ ] **Step 2: Run** the existing benchmark board group once to confirm the old numbers are
  unchanged against the last recorded run in README (same tracks, same driver).
- [ ] **Step 3: Write** the README section with the commands and the baseline table.
- [ ] **Step 4: Run** the whole suite `python -m pytest -q` → all pass.
- [ ] **Step 5: Commit** `docs: narrow boards, real_mat and floors, with the baseline (#40)`
