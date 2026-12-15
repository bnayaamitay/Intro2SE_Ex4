# The simulator as a real indicator: implementation plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** the benchmark that counts runs the real-like tracks in marshal mode and reports exits per lap; a baseline of the real settings goes in the README.

**Architecture:** `sim/benchmark.py` chooses the groups (`REAL_GROUPS` by default) and writes the table (a new column, an intro that names the mode); `benchmark.py` gets `--groups` and `--mode`, and its race length defaults to 120 s.

**Tech Stack:** Python 3, numpy, pytest.

**Spec:** `docs/superpowers/specs/2026-12-15-sim-real-indicator-design.md`

## Global Constraints

- At most 4 simulator workers for any run tonight.
- Repo text in English; no course references.
- No tuning run; nothing sent to the car; no push.

## Review Focus

- `--groups` with an unknown name: a clean error naming it (exit 2, no traceback).
- `sim/floors.py` keeps offering every group (it called `benchmark_scenarios()` for the full list).
- A group whose races drove no laps: exits per lap must not divide by zero (show `-`).
- The table's intro text must match the mode the races ran in (marshal has no "5 s ends it").

---

### Task 1: groups and exits per lap in `sim/benchmark.py`

**Files:** Modify `sim/benchmark.py`, `sim/floors.py`; Test `tests/sim/test_benchmark.py`, `tests/sim/test_floor_sweep.py`

**Interfaces — Produces:**
- `REAL_GROUPS = ("real_mat", "narrow")`
- `benchmark_scenarios(groups="real") -> Dict[str, List[Scenario]]`: `"real"` → `REAL_GROUPS`; `"all"` → every group; a list/tuple of names → those, in the given order; an unknown name → `ValueError` naming it.
- `exits_per_lap(summaries) -> Optional[float]`: sum of exits / sum of progress; None when no progress.
- `markdown(results, videos=None, mode="headless")`: adds an *Exits per lap* column; the intro states the mode.

- [ ] Tests: `test_real_groups_by_default` (keys == `["real_mat", "narrow"]`), `test_all_groups_on_request` (the six groups), `test_chosen_groups_in_order`, `test_unknown_group_is_an_error` (`pytest.raises(ValueError, match="nope")`), `test_exits_per_lap` (2+1 exits over 1.5+0 laps → 2.0; no progress → None), `test_table_names_the_marshal_mode` (marshal intro says the car is put back; has `| Exits per lap |`). Old tests that need all groups call `benchmark_scenarios("all")`.
- [ ] Run, watch them fail; implement; run `tests/sim` green; commit.

### Task 2: the CLI

**Files:** Modify `benchmark.py`; Test `tests/sim/test_benchmark.py`

- `--groups` (`nargs="+"`, default `real`; `all` or names), `--mode` (`marshal`|`headless`, default marshal), `--seconds` default 120. The mode goes to `run_benchmark` and `markdown`.
- [ ] Tests: `test_unknown_group_is_a_clean_error` (exit 2, "nope" in stderr, no traceback); the tiny-benchmark test runs `--groups white_board --mode headless` and still sees the headless intro; a new tiny run with defaults sees `real_mat` and `Exits per lap`, and not `white_board`.
- [ ] Fail, implement, green, commit.

### Task 3: the baseline in the README

- [ ] Run the benchmark (defaults and `params/real_speeds.json`, real groups, marshal, 120 s, 3 workers), put the table in the README's tuning section with the date and the command, commit.
