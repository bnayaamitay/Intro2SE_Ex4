# Off-Track Recovery Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** the driver recovers by itself after losing the road (replaying its last commands backward), and the race penalises each exit (0.25 laps, race over after 5 s off the road). Tuning, the benchmark and the window use the new score.

**Architecture:**
- `sim/race.py` judges exits (debounced) and keeps the score.
- `driver/controller.py` gets a rewind state that uses only the lane estimate and its own command history.
- `core/controls.py` and `core/car_link.py` allow negative speed, which reaches the real car only with `allow_reverse`.
- The scoring code (`sim/scenarios.py`, `sim/search.py`, `sim/benchmark.py`) and the window (`sim/session.py`, `sim/broadcast.py`) read the new fields.

**Tech Stack:** Python 3, NumPy, OpenCV, pygame, pytest.

**Spec:** [docs/superpowers/specs/2026-12-09-off-track-recovery-design.md](../specs/2026-12-09-off-track-recovery-design.md)

## Global Constraints

- **Penalty:** `SimParams.off_track_penalty_laps = 0.25`, `SimParams.return_limit_s = 5.0`, `SimParams.back_on_road_s = 1.0`.
- **Score:** `score = progress_laps - 0.25 * exits`. It is not floored. A crashed tuner race scores `CRASH_SCORE = -10.0`.
- **Driver parameters:** `rewind_s = 2.0` (search range 0.5-4) and `rewind_speed = 25.0` (search range 10-30). Both must be > 0.
- **Speed range:** `core.controls.REVERSE_MAX_PCT = 30`. `Command.speed` is clamped to `-30..100`. Only the rewind sends a negative speed.
- **The real car:** reverse is sent only with `allow_reverse=True` (`simulate.py --car --allow-reverse`). Otherwise a negative speed sends the stop byte `0x80`.
- **The driver** never receives anything from the simulator about exits.
- **Safety:** no drive commands to the real car. At most 4 simulation workers. Tests write only to `tmp_path`.
- **Commits** end with `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.

## Review Focus

1. **A rewind that crosses the start line backward:** no lap is lost or counted twice. Test in Task 2 (progress) and Task 5 (end to end).
2. **The turn memory and the rewind both want the lost lane:** the rewind starts only from the memory mode's stop point, never during a turn memory. Test in Task 3.
3. **`Command` with a negative speed in the CSV, the overlay text and `ManualCommand` code paths:** no crash, and the sign is shown. Test in Task 1.
4. **The window after a put-back:** the manual throttle goes to 0 and the countdown disappears. Test in Task 5.
5. **A tuner candidate that raises:** it scores -10, below any real race. Test in Task 4.

---

### Task 1: Negative speed in commands, and reverse behind a switch on the real car

**Files:**
- modify `core/controls.py`, `core/car_link.py` and `simulate.py`;
- tests in `tests/test_controls.py`, `tests/test_packet.py`, `tests/test_car_link.py` and `tests/sim/test_simulate_cli.py`.

**Interfaces:**
- `REVERSE_MAX_PCT = 30`.
- `Command(wheel, speed)` clamps speed to `[-REVERSE_MAX_PCT, SPEED_MAX]`.
- `speed_to_byte(speed, max_byte=None, allow_reverse=False) -> int`. A negative speed with `allow_reverse` gives `round(0x80 - |speed| / 100 * (max_byte - 0x80))`, and stays at or above `0x80 - (max_byte - 0x80)`.
- `build_packet(cmd, allow_reverse=False)`.
- `CarLink(..., allow_reverse=False)`.
- `simulate.py --allow-reverse` is accepted only with `--car`. It prints `warning: reverse has not been checked on this car`.

- [ ] Write the failing tests:
  - `test_speed_is_clamped`, updated: `-5 → -5`, `-50 → -30` and `150 → 100`.
  - `test_overlay_text_shows_reverse`: `Command(50, -25)` gives `"Speed: -25%"`.
  - `test_negative_speed_sends_stop_without_allow_reverse`: `speed_to_byte(-25) == 0x80`.
  - `test_negative_speed_reverses_with_allow_reverse`: `speed_to_byte(-100, max_byte=0xA0, allow_reverse=True) == 0x60`, and `-50` gives `0x70`.
  - `test_link_without_allow_reverse_sends_stop_for_reverse`: a fake socket receives byte 10 == `0x80` for `Command(50, -25)`.
  - `test_allow_reverse_needs_car`: `simulate.py --allow-reverse` gives exit code 2, and stderr contains "--car".
- [ ] Run `python -m pytest tests/test_controls.py tests/test_packet.py tests/test_car_link.py tests/sim/test_simulate_cli.py -q`. Expected: the new tests FAIL.
- [ ] Implement it. `csv_row` keeps the signed speed as is.
- [ ] Run the same tests, then `python -m pytest -q`. Expected: all pass. Fix any test that relied on negative speed being clamped to 0.
- [ ] Commit — `feat: negative speed in commands, reverse to the car only when allowed`

### Task 2: The race judges exits, the penalty and the 5 s limit

**Files:**
- modify `sim/race.py`, `sim/params.py` and `sim/run.py`;
- tests in `tests/sim/test_race.py` and `tests/sim/test_closed_loop.py`.

**Interfaces:**
- **SimParams:** `off_track_penalty_laps`, `return_limit_s` and `back_on_road_s`.
- **Race:** `exits: int` and `off_since: Optional[float]` (the time the current exit started).
- **RaceResult:** `exits`, `stuck: bool`, `first_exit_time: Optional[float]`, `off_track_count` (frames off the road) and the property `score`. The fields `off_track` and `off_track_time` are removed.
- **StepInfo:** `off_track: bool` means off the road this frame. New fields: `exits: int` and `off_since: Optional[float]`.
- **Behaviour:**
  - There is no put-back on an exit.
  - headless: the race ends when `t - off_since >= return_limit_s` (`stuck = True`).
  - marshal: at the limit, the car is put back at the exit point (`_exit_s`), and the exit ends.
  - Progress while off the road is frozen. On the return, the shortest signed arc from `_exit_s` to the return position is added only if it is negative.

- [ ] Write the failing tests. They use `at(r, t, s)` and a helper `off(r, t, s, cm)`, which places the car `cm` sideways from the center line and steps once.
  - `test_one_exit_costs_a_quarter_lap`: an exit at 2.0 s, then 30 frames back on the road. `exits == 1` and `score == pytest.approx(progress_laps - 0.25)`.
  - `test_touching_the_line_again_within_a_second_is_the_same_exit`: off, on for 10 frames, off, on for 30 frames. `exits == 1`.
  - `test_headless_race_ends_stuck_after_5_s_off_the_road`: `Command(50, 60)` on the oval. `res.stuck` is True, `res.exits == 1`, and `res.frames` is within 3 frames of `first_exit_time * 25 + 125`.
  - `test_marshal_puts_the_car_back_after_5_s_and_goes_on`: the oval, the car parked off the road, `Command.stop()`. After 5 s + 2 frames, `info.off_track` is False, the race is not finished, and `exits == 1`.
  - `test_progress_does_not_grow_off_the_road`: off at s=50 and back at s=80 within 1 s: the progress gain from the shortcut is 0. Back at s=40: progress falls by 10 cm.
  - `test_a_shortcut_to_another_part_of_the_track_is_not_back`: placed off the road, then put on the track half a lap away. After 5 s it is `stuck`.
  - `test_straight_wheel_leaves_the_oval_and_headless_race_ends`: updated to `res.stuck` and `res.first_exit_time < 10`.
  - `test_marshal_mode_puts_the_car_back_and_counts`: updated to `res.exits >= 1 and not r.finished`.
  - `test_closed_loop.py`: `not res.off_track` becomes `res.exits == 0`.
- [ ] Run `python -m pytest tests/sim/test_race.py tests/sim/test_closed_loop.py -q`. Expected: the new tests FAIL.
- [ ] Implement it. `sim/run.py`'s summary line prints `exits <n>`, `stuck` and `score <x.xx>`.
- [ ] Run `python -m pytest tests/sim -q`. Expected: all pass, except tests that use removed fields; update those to the new fields.
- [ ] Commit — `feat: exits cost a quarter lap and a race ends after 5 s off the road`

### Task 3: The driver rewinds its last commands after losing the road

**Files:**
- modify `driver/controller.py`, `driver/params.py` and `params/search_space.json`;
- test in `tests/test_controller.py`.

**Interfaces:**
- **Params:** `rewind_s: float = 2.0` and `rewind_speed: float = 25.0`, both in `_POSITIVE`.
- **Controller:** `rewinding: bool` (property), plus private `_history: deque`, `_carry: float` and `_frame_dt: float`.
- **Rules (from the spec):**
  - **History:** every command with speed > 0 sent while not rewinding (normal, memory mode and turn memory: they are all the path driven). At most `ceil(rewind_s / frame_dt)` entries. `frame_dt` is the median of the last time steps, and 1/25 s at first.
  - **Start:** in the memory mode, where it would return `Command.stop()` for the timeout, if the history is not empty.
  - **Each frame:** the newest entry's wheel and `speed = -rewind_speed`. An entry lasts `entry.speed / rewind_speed` frames, and the fraction is carried to the next entry.
  - **End:**
    - `recover_frames` good frames in a row: one `Command.stop()`, then normal driving, starting from `last = stop` so the speed ramps from 0. The memory mode and turn memory are reset.
    - The history is used up: stop. There is no new rewind until a good frame has been seen.

- [ ] Write the failing tests. Use a scripted `LaneEstimate`: good lanes with fixed targets, then `Confidence.LOST`.
  - `test_rewind_replays_the_history_backward`. Drive 10 good frames, the wheel rising 55 to 64, at speed 25. Then the lane is lost past `memory_timeout_s`. The next commands have `speed == -25` and wheels 64, 63, …, in that order.
  - `test_slower_history_is_replayed_for_fewer_frames`. A history at speed 50, replayed at `rewind_speed=25`, takes 2 frames per entry.
  - `test_good_frames_end_the_rewind_with_a_stop_then_ramp`. After `recover_frames` good frames: one stop, then the speeds rise by `speed_rise_per_frame` from 0.
  - `test_used_up_history_stops_the_car`. After it, the commands are stop until a good frame comes.
  - `test_empty_history_stops_as_before`. This is today's `test_memory_mode_then_stop`, kept passing.
  - `test_no_rewind_during_turn_memory`. A tight turn, then lost: the turn memory runs first. The rewind starts only after the memory mode's timeout.
  - `test_the_shipped_search_space_loads` (`tests/sim/test_search.py`): it also lists `rewind_s` and `rewind_speed`.
- [ ] Run `python -m pytest tests/test_controller.py tests/sim/test_search.py -q`. Expected: the new tests FAIL.
- [ ] Implement it.
- [ ] Run `python -m pytest -q`. Expected: all pass.
- [ ] Commit — `feat: the driver replays its last commands backward to find the road again`

### Task 4: Tuning and the benchmark use the new score

**Files:**
- modify `sim/scenarios.py`, `sim/search.py`, `sim/benchmark.py`, `tune.py` and `benchmark.py` (texts only);
- tests in `tests/sim/test_scenarios.py`, `tests/sim/test_search.py` and `tests/sim/test_benchmark.py`.

**Interfaces:**
- **`Summary`:**
  - adds `exits: int`, `stuck: bool` and `score: float`;
  - replaces `off_track_time` with `first_exit_time`.
- **Tuning:** `sim.search.CRASH_SCORE = -10.0`. `_race` returns `run_scenario(...).score`, or `CRASH_SCORE` on an exception.
- **Benchmark tables:**
  - columns `| Parameters | Lapped | Score | Mean laps | Exits | Stuck | Best lap (s) | LOST | Mean abs offset |`;
  - the heading text: "A race goes on after leaving the road: each exit costs 0.25 laps, and 5 s off the road ends it."
- **Tuning report:** the score text says "mean score per race (laps minus 0.25 per exit)".

- [ ] Write the failing tests:
  - `test_scenario_summary_has_score_and_exits`: on `oval`, seed 0, 3 s, `out.score == pytest.approx(out.progress - 0.25 * out.exits)`.
  - `test_a_race_that_fails_scores_crash_score`: replaces `test_a_race_that_fails_scores_zero` and expects `-10.0`.
  - `test_a_tiny_benchmark_writes_a_table_per_parameter_set`: updated to also find "Score", "Exits" and "Stuck" in the table.
- [ ] Run `python -m pytest tests/sim/test_scenarios.py tests/sim/test_search.py tests/sim/test_benchmark.py -q`. Expected: the new tests FAIL.
- [ ] Implement it.
- [ ] Run the same tests. Expected: all pass.
- [ ] Commit — `feat: tuning and the benchmark rank by the score with exit penalties`

### Task 5: The window shows exits, and the end-to-end recovery; README

**Files:**
- modify `sim/session.py`, `sim/broadcast.py` and `README.md`;
- tests in `tests/sim/test_session.py`, `tests/sim/test_broadcast.py` and `tests/sim/test_closed_loop.py`.

**Interfaces:**
- **`Session`:**
  - `exits` (`race.exits`);
  - `seconds_to_put_back: Optional[float]` (`return_limit_s - (clock - off_since)`, or None);
  - `score` (`race.result().score`).
- **The window:**
  - while `seconds_to_put_back` is not None, a red banner `OFF TRACK  -0.25` with `back on the road in {n:.0f} s`;
  - a chip `Exits {n}`;
  - the race-over banner ends with `score {x:.2f}`;
  - `off_track_until` goes away.
- **The manual throttle** goes to 0 when the race puts the car back (`info` shows a put-back: the new `StepInfo.put_back: bool`, set by the race).

- [ ] Write the failing tests:
  - `test_off_track_in_manual_counts_an_exit_and_puts_back_after_5_s`: replaces `test_off_track_in_manual_resets_the_throttle`. Manual, turning right at 60 %, until `s.last.off_track`. Then: `s.exits == 1` and `s.seconds_to_put_back <= 5`. After 5 s more: `s.manual.speed == 0` and `s.seconds_to_put_back is None`.
  - `test_render_shows_the_off_track_banner_and_exits_chip`: after an exit, the pixels in the banner area are near CURB red, and the chip text width changes.
  - `test_driver_gets_back_on_the_road_by_itself` (`tests/sim/test_closed_loop.py`, slow):
    - the oval in headless mode, with effects off;
    - after 2 s, the car's heading is turned 40° toward the outside: a scripted disturbance, since the driver is not told;
    - within 5 s, the car is back on the road for 1 s (`r.off_since is None`), the race is not `stuck`, and `exits == 1`.
- [ ] Run `python -m pytest tests/sim/test_session.py tests/sim/test_broadcast.py tests/sim/test_closed_loop.py -q`. Expected: the new tests FAIL.
- [ ] Implement it. README:
  - the scope line about reverse;
  - the simulator sections: the exit, the penalty, the 5 s rule and the recovery;
  - the tuning and benchmark texts;
  - a note next to the "Latest run" table that it was made with the old rule;
  - `--allow-reverse` in "Drive the real car", with the warning to check reverse with the wheels in the air first.
- [ ] Run `python -m pytest -q`. Expected: all pass.
- [ ] Commit — `feat: the window shows exits and the put-back countdown`
