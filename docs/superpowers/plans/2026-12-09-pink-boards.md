# Pink Boards Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** add `board:<n>` tracks (light pink or white boards of 70 x 100 cm, hand-drawn dark lines, dashed center line in 3 of 4), add a benchmark group for them, and measure the driver on them.

**Architecture:** `Track.center_line` flag, a `pink_paper` style drawn by the existing paper function, and a `board` kind in the generator with its own seed stream. The existing kinds are untouched.

**Tech Stack:** Python 3, NumPy, OpenCV, pytest.

**Spec:** [docs/superpowers/specs/2026-12-09-pink-boards-design.md](../specs/2026-12-09-pink-boards-design.md)

## Global Constraints

- `random:<n>` and `long:<n>` must not change. Fingerprints before this work (sum of points, sum of widths): random:7 23470.26 / 3843.087, random:2000 23646.849 / 4931.101, long:3 689469.077 / 43776.079.
- Board after scaling: sheet 70 x 100 cm, road 15-24 cm.
- At most 4 parallel simulation workers.
- Commits end with `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.

## Review Focus

1. A pink board against a dark floor: the board's border taken for a road edge. Measured in Task 3.
2. A board without a center line, when one edge leaves the view in a turn. Measured in Task 3.
3. A width that changes along the track (`_width_profile`) on a narrow 15 cm road. Measured in Task 3.
4. Red ink on pink: the lowest contrast of the inks. Task 1 checks the contrast of every ink against the lightest pink.
5. `scaled()` dropping `center_line`. Task 1 tests it.

---

### Task 1: Pink paper and an optional center line

**Files:**
- Modify: `sim/track.py` (field `center_line: bool = True` after `control_widths`; `scaled()` passes it)
- Modify: `sim/draw.py` (`pink_paper` style; dashes only if `track.center_line`)
- Test: `tests/sim/test_draw.py`

**Interfaces:**
- Produces: `Track.center_line: bool`; `PINK_RANGE = ((193, 230), (182, 220), (245, 255))` (BGR, from lightest-dark ends) in `sim/draw.py`; style name `"pink_paper"`.

- [ ] **Step 1: Write the failing tests**
  - `test_pink_paper_is_pink`: render `oval_track()` with style `pink_paper`. The sheet's center pixel has R ≥ G + 20 and R ≥ B + 20.
  - `test_no_center_line_means_no_ink_on_it`: the same oval with `center_line=False` has the paper color along the center line (all sampled center points within 30 of the paper color), and with `True` some center points are ink.
  - `test_every_ink_stands_out_on_the_lightest_pink`: for each ink in `INKS`, the mean absolute difference from the lightest pink is above `Params().line_diff_threshold`.
  - `test_scaled_keeps_center_line`: `replace(track, center_line=False).scaled(2).center_line is False`.
- [ ] **Step 2: Run them** — `python -m pytest tests/sim/test_draw.py -q`. Expected: FAIL (unknown style, unknown field).
- [ ] **Step 3: Implement** — `_paper(pen, track, rng)` takes its base color from the style: white as now, or pink with one lightness `l ~ U(0, 1)` interpolating `PINK_RANGE`.
- [ ] **Step 4: Run** — `python -m pytest tests/sim -q`. Expected: all pass.
- [ ] **Step 5: Commit** — `feat: pink paper and tracks without a center line`

### Task 2: The `board` kind

**Files:**
- Modify: `sim/generate.py`, `sim/track.py` (`load_track`, `TRACK_NAMES`), `sim/benchmark.py`
- Test: `tests/sim/test_generate.py`, `tests/sim/test_benchmark.py`

**Interfaces:**
- Consumes: `Track.center_line`, style `"pink_paper"` (Task 1).
- Produces:
  - `BOARD_CM = (70.0, 100.0)` (after scaling);
  - `KINDS["board"]` with sheet `BOARD_CM / SIZE_FOR_CAR`, corners (4, 6), widths `(15, 24) / SIZE_FOR_CAR`, `dark_share = 0`;
  - `PINK_SHARE = 0.5`, `CENTER_LINE_SHARE = 0.75`;
  - `load_track("board:<n>")`;
  - benchmark group `"board"` = `board:2000` ... `board:2019`, seed 0.

- [ ] **Step 1: Write the failing tests**
  - `test_existing_kinds_are_unchanged`: the three fingerprints above, to 3 decimals.
  - `test_boards_are_drivable_and_sized`: boards 1-40 pass `check_track`, the sheet is within 0.5 of (70, 100) and the widths within [14.5, 24.5].
  - `test_boards_mix_pink_and_white_and_center_lines`: over boards 1-40, 12-28 are `pink_paper` and 22-38 have a center line.
  - `test_board_seed_is_stable_and_differs_from_other_kinds`.
  - The benchmark test expects groups `random`, `dark_mat`, `white_board` and `board` with 20, 10, 10 and 20 scenarios.
- [ ] **Step 2: Run them** — `python -m pytest tests/sim/test_generate.py tests/sim/test_benchmark.py -q`. Expected: the board tests FAIL (unknown track), and the fingerprint test PASSES (it guards the change).
- [ ] **Step 3: Implement** — the rng is `[seed, 2]` for boards. Draw the pink and the center-line choices only for boards, after the draws all kinds make.
- [ ] **Step 4: Run** — `python -m pytest tests/sim -q`. Expected: all pass.
- [ ] **Step 5: Commit** — `feat: random hand-drawn boards (board:<n>)`

### Task 3: Measure the driver on boards

- [ ] **Step 1:** A one-lap race on `board:1` ... `board:40`, seed 0, 4 workers. Record lapped / 40, and the failures with their style, floor, center line, width and the place they failed.
- [ ] **Step 2:** Group the failures by cause. Follow systematic debugging for each group: the camera view at the failure, the rows of the lane finder, and the root cause. Each fix comes with a failing test, and is judged on 40+ boards plus the dark mat and the white board, 40 seeds each. Differences of 3 or less are noise.
- [ ] **Step 3:** README: the `board:<n>` tracks, and the results.
- [ ] **Step 4: Commit** — `docs: boards in the README`, plus one commit per fix.
