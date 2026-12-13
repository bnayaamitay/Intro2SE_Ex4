# Tuner and Benchmark Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** `python tune.py` searches driver parameters on random A0 scenarios and writes `params/tuned.json` plus a report; `python benchmark.py` compares parameter files on held-out scenarios and the reference videos.

**Architecture:** `sim/scenarios.py` defines scenarios and runs one race to a summary; `sim/search.py` holds the search space and the random-search-then-refine loop (pure, testable with a fake evaluator); `sim/benchmark.py` builds the held-out table. `tune.py` and `benchmark.py` are thin command lines. Races run in a `ProcessPoolExecutor`.

**Tech Stack:** Python 3.13, numpy, the existing simulator and driver. No new dependencies.

**Spec:** [docs/superpowers/specs/2026-12-07-tuner-benchmark-design.md](../specs/2026-12-07-tuner-benchmark-design.md)

## Global Constraints

- Training scenarios: 16 by default; scenario k = `random:<1000+k>`, race seed k, effects on, camera height ±10 %, focal ±5 %, horizon ±3 px from a fixed seed.
- Score: mean `progress_laps` over the scenarios (headless race, ends at the first off-track).
- Budget default 200; defaults first, random until 3/4 of the budget, then refinement (±10 % of the range, halved after a round without gain).
- Benchmark: `random:2000..2019` seed 0, `dark_mat` and `white_board` seeds 0-9, effects on, camera as calibrated.
- Default driver parameters are never changed by these tools.

## Review Focus

- A search-space key that is not a driver parameter, or a range with low ≥ high: clean error naming the key. Test in Task 2.
- A candidate that breaks the driver (an exception in a race): scored 0 and reported, the run goes on. Test in Task 3.
- Integer parameters (e.g. `recover_frames`) stay integers after sampling and moves. Test in Task 2.
- `speed_table.<i>` with i out of range: clean error. Test in Task 2.
- `--videos` pointing to a folder without the videos: clean error. Test in Task 4.

---

### Task 1: Scenarios and one race summary

**Files:** Create `sim/scenarios.py`; Test `tests/sim/test_scenarios.py`.

**Interfaces — Produces:**
- `Scenario(track: str, seed: int, sim: Dict[str, float])` (frozen dataclass; `sim` = SimParams overrides).
- `training_scenarios(n: int = 16, seed: int = 0) -> List[Scenario]` (per Global Constraints).
- `Summary(progress: float, laps: int, best_lap: Optional[float], off_track_time: Optional[float], lost_share: float, mean_offset: Optional[float])`.
- `run_scenario(params: Params, scenario: Scenario, race_seconds: Optional[float] = None) -> Summary`.

- [ ] Tests: `training_scenarios()` gives 16 distinct tracks with camera values inside the ranges and the same list twice; `run_scenario` on `Scenario("oval", 0, {"effects": False})` with `race_seconds=4` returns progress > 0 and `lost_share` in [0, 1].
- [ ] Run, see them fail; implement; run, see them pass; commit `feat(sim): tuning scenarios and race summaries`.

### Task 2: Search space

**Files:** Create `sim/search.py`, `params/search_space.json`; Test `tests/sim/test_search.py`.

**Interfaces — Produces:**
- `SearchSpace.load(path) -> SearchSpace`; `.names: List[str]`; `.sample(rng) -> Dict[str, float]`; `.clip(values) -> Dict`; `.apply(base: Params, values) -> Params` (handles `speed_table.<i>`; ints rounded); `.step(name) -> float` (10 % of the range).
- Errors (`ValueError`, naming the key): unknown parameter, low ≥ high, `speed_table` index out of range.

- [ ] Tests for each produced behaviour and each error above, including an int parameter staying int.
- [ ] Fail, implement, pass; commit `feat(sim): tuner search space`.

### Task 3: The search loop and `tune.py`

**Files:** Modify `sim/search.py`; Create `tune.py`; Test `tests/sim/test_search.py`, `tests/sim/test_tune_cli.py`.

**Interfaces — Produces:**
- `search(space, evaluate: Callable[[List[Dict]], List[float]], budget: int, rng, base_values: Dict) -> List[Tuple[float, Dict]]` (all candidates with scores, in the order tried; `base_values` = the defaults, tried first; `evaluate` scores a batch).
- `parallel_evaluator(scenarios, base: Params, space, workers: int) -> Callable` (one race per (candidate, scenario); a race that raises scores 0).
- `write_report(path, results, space)`.
- `tune.py main(argv) -> int`: `--budget` (200), `--scenarios` (16), `--workers` (cpu count), `--space` (`params/search_space.json`), `--out` (`params/tuned.json`), `--seconds` (race length, for quick runs).

- [ ] Tests with a fake evaluator (score = −distance to a known optimum): `search` tries the defaults first, never exceeds the budget, and ends near the optimum; a candidate whose evaluation raises is scored 0. CLI test: `--budget 3 --scenarios 2 --seconds 2 --workers 2` writes the params file and the report.
- [ ] Fail, implement, pass; commit `feat(sim): tune.py random search with refinement`.

### Task 4: Benchmark

**Files:** Create `sim/benchmark.py`, `benchmark.py`; Test `tests/sim/test_benchmark.py`.

**Interfaces — Produces:**
- `benchmark_scenarios() -> Dict[str, List[Scenario]]` (groups `random`, `dark_mat`, `white_board`).
- `video_shares(params: Params, folder: Path) -> Dict[str, Dict[str, float]]` (the four reference videos; `FileNotFoundError` naming the missing file).
- `benchmark.py main(argv) -> int`: `--params` (one or more files; the defaults always included), `--videos DIR`, `--out`, `--workers`, `--seconds`.

- [ ] Tests: groups have the sizes of the Global Constraints; the CLI with `--seconds 2` and a tiny group override writes a Markdown table with a column per parameter set; `--videos` on an empty folder exits 2 with `error:`.
- [ ] Fail, implement, pass; commit `feat(sim): benchmark.py`.

### Task 5: The real run, results, docs

- [ ] Run `python tune.py` (default budget) in the background; then `python benchmark.py --params params/tuned.json --videos <reference videos>`.
- [ ] README: a "Tuning and benchmark" section with the commands and the result table; commit the tuned file, report and table (`docs: tuning results`).
