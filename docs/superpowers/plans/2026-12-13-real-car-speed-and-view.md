# Real car: speed floor and both edges near the car — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** every positive speed moves the real car, and a frame whose edges are seen wherever they can be seen is BOTH_EDGES.

**Architecture:** a floor byte in `core/controls.speed_to_byte` (the car's byte mapping only); a `blind_margin_frac` parameter for `LaneFinder._missing_edges_out_of_view`, its value chosen on the car recording and the simulator benchmarks.

**Tech Stack:** Python, NumPy, OpenCV, pytest.

**Spec:** `docs/superpowers/specs/2026-12-13-real-car-speed-and-view-design.md`

## Global Constraints

- Speed 0 always sends `THROTTLE_STOP_BYTE` (`0x80`).
- No reverse byte without `allow_reverse`.
- The simulator's motion model does not change.
- No regression: race benchmark weighted mean not down by more than 0.05, no group's mean exits up by more than 0.2; push benchmark not below 47/72 (36/72 without reverse).
- At most 4 workers; no command is ever sent to the car by Claude.
- Repo text in English; minimal references to the course.

## Review Focus

- A tiny positive speed (0 < s < 1, e.g. during the ramp from a stop) → the floor, not stop: the car starts at once. Pinned in Task 1.
- `max_byte` below the floor (a calibration typo) → never more than `max_byte`, never below stop. Pinned in Task 1.
- A missing edge well inside the view still lowers the confidence (a bigger margin must not hide it). Pinned in Task 2 (existing lane tests + one new guard).
- A real frame from the car with the background people/room: only the floor is kept in the test image. Task 2.
- The startup width pairing an edge with the next road's line: looked at in Task 3; a ruling if not fixed.

---

### Task 1: Speed floor

**Files:**
- Modify: `core/controls.py` (`SPEED_FLOOR_BYTE`, `speed_to_byte`)
- Test: `tests/test_packet.py`
- Modify: `README.md` (calibration notes, open questions)

**Interfaces:**
- Produces: `SPEED_FLOOR_BYTE = 0x88` (25 % in the old mapping, from the recording; replaced by the user's measurement); `speed_to_byte(speed, max_byte=None, allow_reverse=False, floor_byte=None) -> int` (`floor_byte=None` uses `SPEED_FLOOR_BYTE`).

- [ ] **Step 1: Write the failing tests** in `tests/test_packet.py`:
  - `test_speed_zero_is_stop` — `speed_to_byte(0) == 0x80`.
  - `test_smallest_positive_speed_is_the_floor` — `speed_to_byte(0.01, floor_byte=0x88) == 0x88` and `speed_to_byte(1, floor_byte=0x88) == 0x88`.
  - `test_full_speed_is_max` — `speed_to_byte(100, max_byte=0xA0, floor_byte=0x88) == 0xA0`.
  - `test_speed_is_monotonic_above_the_floor` — bytes for speeds 0..100 never decrease, and are all in `[0x88, 0xA0]` for speed > 0.
  - `test_reverse_gets_the_mirrored_floor` — `speed_to_byte(-0.01, allow_reverse=True, floor_byte=0x88) == 0x78`; `speed_to_byte(-100, max_byte=0xA0, allow_reverse=True, floor_byte=0x88) == 0x60`.
  - `test_floor_above_max_is_clamped` — `speed_to_byte(50, max_byte=0x84, floor_byte=0x88) == 0x84`.
  - Update the old expectations that assumed no floor (`(60, 147)`, `-50 -> 0x70`, the starter-script packet test) to pass `floor_byte=0x80`, which keeps the old linear mapping.
- [ ] **Step 2: Run** `python -m pytest tests/test_packet.py -q`. Expected: the new tests FAIL (`floor_byte` unknown).
- [ ] **Step 3: Implement** in `core/controls.py`: positive `s` → `floor + s * (max_byte - floor) / 100` with `floor = min(floor_byte, max_byte)`; negative `s` (with `allow_reverse`) → `(2*0x80 - floor) + s * ((2*0x80 - floor) - (2*0x80 - max_byte)) / 100` mirrored; 0 → `0x80`. Read the constants at call time (as today).
- [ ] **Step 4: Run** `python -m pytest tests/test_packet.py tests/sim -q -k "packet or car"`. Expected: PASS.
- [ ] **Step 5: README**: the floor in the calibration notes (what it is, how to measure: Manual, short taps on `W`, the percent where the car starts on the mat → `0x80 + p * 0x20 / 100`, rounded up), and an open-question line `SPEED_FLOOR_BYTE` (estimated from the recording, to be measured).
- [ ] **Step 6: Commit** `feat: a speed floor: every positive speed moves the real car (#39)`.

### Task 2: Out-of-view margin near the car — DROPPED (spec Revision 1)

Measured on the recording: no margin lifts BOTH_EDGES clearly; the user dropped this task. Steps kept for the record.


**Files:**
- Create: `tests/data/car_mat_35s.jpg` (frame 700 of `output/car_20261213_115842_original.mp4`, resized to 640x360, rows above the horizon (row 199) painted grey so no people/room are kept)
- Modify: `driver/params.py` (`blind_margin_frac: float = 0.1`, positive-checked)
- Modify: `driver/lane.py` (`_missing_edges_out_of_view` uses it; it becomes a method or gets the value passed)
- Test: `tests/test_real_frames.py`, `tests/test_lane.py`

**Interfaces:**
- Consumes: nothing from Task 1.
- Produces: `Params.blind_margin_frac`.

- [ ] **Step 1: Write the failing test** `test_car_mat_both_edges_near_the_car` in `tests/test_real_frames.py`: `run("car_mat_35s.jpg", "car", n=8)` → `confidence == Confidence.BOTH_EDGES`, `road_width_cm == approx(12.4, abs=1.5)`.
- [ ] **Step 2: Run it.** Expected: FAIL with DASHES (today's margin). Then check with a params override that some `blind_margin_frac` value turns it BOTH_EDGES (in a scratch script).
- [ ] **Step 3: Implement** the parameter (default stays 0.1 in this step) and pass it through.
- [ ] **Step 4: Add the guard** `test_missing_edge_well_inside_the_view_still_lowers_confidence` in `tests/test_lane.py`: a synthetic road with the right edge drawn only beyond 20 cm (`edge_until_cm` style, or `edges=("left",)` for the near part) where the missing edge would sit far from the view's border → not BOTH_EDGES, with `blind_margin_frac` at the chosen value.
- [ ] **Step 5: Choose the value.** Replay the recording (`python drive.py --video output/car_20261213_115842_original.mp4 --camera car --params <p>.json --out-dir <scratch>`) for margins 0.1, 0.15, 0.2, 0.25, 0.3: share of BOTH_EDGES / DASHES / ONE_EDGE / LOST. Then for the smallest value that lifts BOTH_EDGES clearly (and the next one), the race benchmark (`python benchmark.py --workers 4 --params <p>.json --out output/benchmark_39.md`) and the push benchmark (`python -m sim.pushes --workers 4 --params <p>.json`, with and without `--no-reverse`). The winner: the smallest margin with no regression (Global Constraints). Ledger the table. If none passes the bar, STOP and bring it to the user.
- [ ] **Step 6: Set the default** to the winner; Step 1's test PASSES; run `python -m pytest tests/test_lane.py tests/test_lane_turns.py tests/test_lane_hairpins.py tests/test_lane_temporal.py tests/test_real_frames.py -q` → PASS.
- [ ] **Step 7: Commit** `feat: edges at the border of the view near the car do not lower the confidence (#39)`.

### Task 3: Startup width, measurements, README — after the next drive (spec Revision 1)

**Files:**
- Maybe modify: `driver/lane.py` (only if the fix is small)
- Modify: `README.md`

- [ ] **Step 1: Look** at the first seconds of the replay: when and why the first width pairs the left edge with the next road's line (18.5 cm). If a small, testable change fixes it (test first, RED→GREEN), do it; otherwise ledger a ruling and add a comment on #39.
- [ ] **Step 2: Final replay** of the recording with the defaults: the confidence shares before (BOTH 1 %, DASHES 49 %, ONE 49 %, LOST 0 %) and after; and what the speed caps would allow.
- [ ] **Step 3: README**: the new parameter in the parameters list, the car recording numbers in the results section (dated 2026-12-13).
- [ ] **Step 4: Full suite** `python -m pytest -q` → all pass (xfails as before).
- [ ] **Step 5: Commit** `docs: real car speed floor and view near the car in the README (#39)`.
