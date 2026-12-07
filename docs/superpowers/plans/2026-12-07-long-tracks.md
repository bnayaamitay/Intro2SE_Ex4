# Long tracks Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Long, varied random tracks (`long:<n>`) for driving, and tighter, more varied A0 tracks (`random:<n>`) for training.

**Architecture:** One generator in `sim/generate.py` (rounded polygon of random corners) gets a `kind` ("a0" or "long") that picks the sheet, corner count, radius mix, width and style; long tracks must pass a variety check (hairpin + S). `load_track` maps the names; the window's T key cycles to long tracks.

**Tech Stack:** Python 3, numpy, pytest.

**Spec:** docs/superpowers/specs/2026-12-07-long-tracks-design.md

## Global Constraints

- The same name always gives the same track (seeded `np.random.default_rng(seed)`; `long:` seeds use a different stream than `random:` seeds of the same number).
- `check_track` stays the gate: on the sheet, no crossing/touching, no turn tighter than the minimum radius (13 cm).
- dark_mat and white_board are not changed and never used for training.
- Repo text in English, professional tone.

## Review Focus

- `long:<n>` for any n the user types (e.g. 0, 1, 99, 12345): must load in well under a second, never hang; fallback track if nothing fits. Test: seeds 0..29 each load < 1 s.
- Track names with junk (`long:`, `long:x`, `long:-1`): clean "unknown track" error, as for `random:`. Test in test_track.
- Broadcast map and camera on a 2.5 x 3.5 m mat: the map scales to the sheet (it does for dark_mat 1.9 x 2.7) — checked by a 2-second `sim.run` on `long:1` in Task 2.
- T key from a named/long track goes on to the next long track, not back to random. Test in test_session.
- Start on the straightest place still holds for long tracks. Test in test_generate.

---

### Task 1: Generator kinds and the turn mix (A0)

**Files:**
- Modify: `sim/generate.py`
- Test: `tests/sim/test_generate.py`

**Interfaces:**
- Produces: `generate_track(seed: int, kind: str = "a0") -> Track`; `KINDS = {"a0": ..., "long": ...}` (a small dataclass `Kind(sheet_cm, corners, pull_share, radius_mix, width_cm, dark_share)`); `MIN_RADIUS_CM = 13.0`; `corner_turns(track, straight_kappa=1/80) -> list[tuple[float, float, float]]` = for each corner (a run of points curving the same way more than `straight_kappa`), its signed heading change in degrees and its start and end arc length (cm), in lap order.

- [ ] Test `test_a0_tracks_have_tight_turns`: over seeds 0..39, the smallest radius per track `1/_curvature(t.points).max()` is < 15 cm for at least 10 tracks, and >= 13 cm for all (via `check_track == []`).
- [ ] Keep existing tests passing (`test_many_seeds_are_drivable`, widths 15-30 ±15 %, styles, start on straight).
- [ ] Implement: per-corner radius from the mix tight 13.5-16 / medium 18-30 / wide 35-60 with weights (0.35, 0.45, 0.20) for a0 (a wide corner that does not fit is re-drawn smaller by `_fits` retry); pull share 0.35 as today.
- [ ] `python -m pytest tests/sim/test_generate.py -q` passes; commit `feat(sim): tighter, more varied turns on random tracks`.

### Task 2: Long tracks

**Files:**
- Modify: `sim/generate.py`, `sim/track.py` (`load_track`, `TRACK_NAMES`), `sim/run.py` (help text), `sim/session.py` (`track_after`)
- Test: `tests/sim/test_generate.py`, `tests/sim/test_track.py`, `tests/sim/test_session.py`

**Interfaces:**
- Consumes: Task 1 `generate_track`, `corner_turns`.
- Produces: `load_track("long:<n>")`; `has_variety(track) -> bool` (a hairpin = a corner turning >= 150°; an S = two consecutive corners of opposite sign, each >= 60°, less than 40 cm of straight between them); `track_after(name)`: dark_mat → white_board → (named tracks, Task 4) → long:1 → long:2 ...

- [ ] Tests: `test_long_tracks_are_long_drivable_and_varied` (seeds 0..29: `check_track == []`, sheet 250 x 350, length 1500-2200 cm, `has_variety`, each loads < 1 s); `test_long_seed_is_stable` (same seed same points; `long:7` differs from `random:7`); `test_long_start_is_straightest`; `test_bad_long_names` (`long:`, `long:x`, `long:-1` → ValueError); `test_t_key_goes_to_long_tracks` (`track_after("white_board") == "long:1"`, `track_after("long:3") == "long:4"`, `track_after("random:5") == "long:1"`).
- [ ] Implement long kind: sheet (250, 350), 10-16 corners, pull share 0.45 with pull 0.2-0.6, radius mix weights (0.30, 0.40, 0.30), width 18-32 cm, dark-mat style share 0.6, floor as today; up to 400 attempts, variety check inside the loop; fallback stadium.
- [ ] `python -m sim.run --track long:1 --seconds 2` runs; full `python -m pytest -q` passes; commit `feat(sim): long random tracks`.

### Task 3: Docs and numbers

**Files:**
- Modify: `README.md` (Simulator section: track list, the "laps N of random:1..30" sentence re-measured, a `long:` example in the window section)

- [ ] Re-measure: default driver, seed 0, `random:1..30`, count tracks lapped without leaving; write the new number.
- [ ] Commit `docs: long tracks in README`.

### Task 4: Named tracks (dropped: not needed after the test drive)

**Files:**
- Create: `sim/tracks/<name>.json` for each picked seed (via `Track.to_json`, control points = the generated points)
- Modify: `sim/track.py` (`load_track` reads any `sim/tracks/<name>.json`; `TRACK_NAMES`), `sim/session.py` (named tracks in the T cycle), README

- [ ] Test: each named track loads, passes `check_track`, and equals the seed it came from (points within 0.5 cm).
- [ ] Commit `feat(sim): named long tracks`.
