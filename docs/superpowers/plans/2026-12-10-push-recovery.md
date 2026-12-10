# Push Recovery Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** the driver notices a push (also a gradual one) and gets back on the road by
rewinding, backing up with the wheel turned, then searching forward; with a push
benchmark that measures it.

**Architecture:**
- `LaneFinder` reports each frame's raw lane heading.
- The `Controller` compares the heading's change over 0.3 s with what its own commands
  could turn, and doubts single edge lines after a jolt.
- Its lost path becomes a ladder: memory → rewind → back → search → wait.
- `can_reverse` flows from the car session to the controller.
- `sim/pushes.py` pushes cars in headless races and counts the recoveries.

**Tech Stack:** Python 3, NumPy, OpenCV, pygame (window key only), pytest.

**Spec:** [docs/superpowers/specs/2026-12-10-push-recovery-design.md](../specs/2026-12-10-push-recovery-design.md)

## Global Constraints

- New `Params` with these defaults: `jolt_deg = 35.0`, `jolt_window_s = 0.3`,
  `back_s = 1.0`, `search_speed = 15.0`, `search_s = 3.0`. They are **not** added to
  `params/search_space.json`.
- `own_yaw = v / WHEELBASE_CM * tan(steer) * dt`, where `v = speed / 100 * MAX_SPEED_CM_S`
  (signed) and `steer = (wheel - 50) / 50 * MAX_STEER_DEG` (constants from
  `core/car_specs.py`).
- `heading_deg` comes from the frame's own fit, before the smoothing and the jump filter.
  It is positive when the lane points right, and None when the lane is LOST.
- **The ladder** (one pass per loss; "found" = `recover_frames` trusted frames in a row,
  with doubt applied):
  - memory (`memory_timeout_s`);
  - rewind (the history);
  - back: `-rewind_speed`, wheel at full lock opposite to `road_side`, for `back_s`;
  - search: `+search_speed`, wheel at full lock toward `road_side`, for `search_s`;
  - wait: stop. Any lane seen ends the wait, and doubt is dropped there.
- With `can_reverse=False`, the ladder skips rewind and back. Only normal-driving
  commands go into the history.
- `road_side` is decided once, when the ladder starts:
  - the sign of the last `heading_deg` of any lane, if it is at least 5°;
  - else the sign of `last forward wheel - 50`;
  - else +1.
- There is no jolt detection while turn memory is on.
- Push benchmark: 3 tracks (`oval`, `dark_mat`, `white_board`), push times 2/4/6 s,
  angles ±40/±60/±90/±120 (72 pushes). `SimParams()` defaults, seed 0, headless,
  8 s after the push. Recovered = not stuck.
- At most 4 parallel simulation workers.
- Commits end with `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.

## Review Focus

1. **A one-edge road with no push** (a long stretch where only one edge shows): no jolt
   from heading noise, and the car keeps driving. Test in Task 3
   (`test_noisy_one_edge_heading_is_not_a_jolt`).
2. **A push during the rewind or the search** (the car is hit again while recovering):
   the ladder does not restart in a loop, and a stop is the worst case. Test in Task 4
   (`test_jolt_during_the_ladder_does_not_restart_it`).
3. **Frames with irregular `t`** (a stalled stream on the real car: a 1 s gap):
   `own_yaw` uses each frame's real dt, and the window holds no stale headings. Test in
   Task 3 (`test_a_long_gap_is_not_bridged`).
4. **Manual driving or a put-back in the middle of a ladder:** `forget_motion` ends
   every step and the doubt. Test in Task 4 (`test_forget_motion_ends_the_ladder`).
5. **Reverse off on the real car** (`CarSession` with a link that does not allow it):
   the driver never sends a negative speed. Test in Task 5.

---

### Task 1: Push the car, and the push benchmark (baseline first)

**Files:**
- modify `sim/race.py`;
- create `sim/pushes.py`;
- test in `tests/sim/test_pushes.py`.

**Interfaces (produces):**
- `Race.push(angle_deg: float) -> None` turns `self.car.state.heading` by
  `radians(angle_deg)` and changes nothing else.
- `@dataclass PushScenario(track: str, time_s: float, angle_deg: float)`.
- `push_scenarios() -> List[PushScenario]` gives 72 scenarios, in the order track, then
  time, then angle.
- `@dataclass PushResult(track, time_s, angle_deg, exits: int, stuck: bool, back_s: Optional[float])`.
- `run_push(params: Params, sc: PushScenario, after_s: float = 8.0, can_reverse: bool = True) -> PushResult`.
  `can_reverse` is used from Task 5 on; until then it is accepted and passed nowhere.
- `run_pushes(params, scenarios, workers: int) -> List[PushResult]` uses a
  `ProcessPoolExecutor`, like `run_benchmark`.
- `markdown(results: List[PushResult]) -> str`:
  - a table with one row per track and a column per angle, each cell `recovered/pushes`;
  - one total line: `recovered N/72 (P %), mean exits E`.
- `main(argv)` for `python -m sim.pushes [--params FILE] [--workers 4] [--out FILE] [--no-reverse]`.
  `--workers` defaults to 4 and must be between 1 and 4.

- [ ] Write the failing tests:
  - `test_push_turns_only_the_heading`: after `r.push(30)`, the heading is the old one
    plus `radians(30)`, and x, y and speed are unchanged.
  - `test_push_scenarios`: there are 72 of them, with the set of tracks, times and angles
    from Global Constraints.
  - `test_one_push_reports_stuck_today` (slow): `run_push(Params(), PushScenario("oval", 2.0, -60.0))`
    has `exits >= 1` and `stuck` set. It is today's behaviour: the baseline, and Task 7
    flips it.
  - `test_markdown_has_a_row_per_track_and_a_total`: with three hand-made results, the
    table has the three track rows and a line starting with `recovered 2/3`.
- [ ] Run `pytest tests/sim/test_pushes.py -q`. Expected: FAIL (no module, no `push`).
- [ ] Implement.
  - A push run ends when the race ends (`finished`, which includes a headless stuck) or
    when `after_s` has passed.
  - `back_s` is `(index when off_since went back to None - index at the first exit) / fps`.
- [ ] Run `pytest tests/sim/test_pushes.py -q`. Expected: PASS.
- [ ] Measure the **baseline**: `python -m sim.pushes --workers 4 --out output/pushes_before.md`.
  Write the total line into the ledger.
- [ ] Measure the **race benchmark baseline**: `python benchmark.py --workers 4 --out output/benchmark_before.md`.
  Write the default set's score and exits into the ledger.
- [ ] Commit: `feat: push the car in the simulator, and a push benchmark`.

### Task 2: The lane's heading, from this frame's own fit

**Files:**
- modify `driver/lane.py`;
- test in `tests/test_lane.py`.

**Interfaces (produces):**
- `LaneEstimate.heading_deg: Optional[float] = None`, added as the last field so the
  positional constructors keep working. `_lost` leaves it None.
- In `LaneFinder.find`, right after `np.polyfit` (before the jump filter and the
  smoothing):
  `heading = degrees(atan(-polyval(polyder(raw_coeffs), steer_row)))`.
  BEV x and y have the same px/cm, so the angle is real. Positive is right. It is passed
  through `_estimate` into the estimate.

- [ ] Write the failing tests (synthetic BEV images, as the lane tests already build them):
  - `test_heading_of_a_straight_lane_is_zero`: `abs(heading_deg) < 3`.
  - `test_heading_of_a_tilted_lane`: a lane tilted 30° to the right gives
    `heading_deg ≈ +30` (±3), and tilted to the left gives -30.
  - `test_heading_is_not_smoothed`: one finder sees a straight lane, then the same
    lane tilted 30°. The second frame reports about 30°, not about 15°, even though its
    `center_bev` is smoothed or held by the jump filter.
  - `test_lost_has_no_heading`: on a blank image, `heading_deg is None`.
- [ ] Run them. Expected: FAIL (no field).
- [ ] Implement.
- [ ] Run `pytest tests/test_lane*.py -q`. Expected: PASS.
- [ ] Commit: `feat: the lane estimate reports the lane's heading`.

### Task 3: Jolt and doubt in the controller

**Files:**
- modify `driver/params.py` (all five new params; the ladder ones are used in Task 4)
  and `driver/controller.py`;
- test in `tests/test_controller.py`.

**Interfaces:**
- **Consumes:** `LaneEstimate.heading_deg`.
- **Produces:**
  - `Controller.doubting: bool` (a property).
  - `Controller._jolt_check(lane, t) -> bool`, called each frame from `step()` before
    driving. While turn memory is on it returns False, and it does nothing during the
    ladder.
  - A deque of `(t, heading_or_None, yaw_deg_of_previous_command)`. The yaw is the turn
    that the command in force since the last frame caused over that frame's dt. Entries
    older than `jolt_window_s` are dropped.
  - Jolt rule: let `a` be the oldest entry in the window with a heading and `b` the
    newest. If `a` and `b` are different entries, `unexplained = |(b.heading - a.heading) + sum(yaw of entries after a up to b)|`.
    A jolt is `unexplained > jolt_deg`.
  - On a jolt, `doubting = True`. While doubting, a `ONE_EDGE` lane is treated as LOST
    everywhere in the controller.
  - The doubt ends after `recover_frames` frames in a row at `DASHES` or better.
    `forget_motion` also ends it, and Task 4 adds the wait.
  - Sign rule (pinned by a test): a right turn of the car (wheel > 50, speed > 0) gives
    a positive yaw, and the lane's relative heading then drops by the same amount, so
    the two cancel.

- [ ] Write the failing tests, with a helper `lane(conf, heading)` that builds a `LaneEstimate`
  with `target_cm=(0, 9)`, and frames at `dt = 0.05`:
  - `test_sudden_turn_is_a_jolt`: the heading goes 0 → 60 in one frame, so `doubting`
    is set. Then a `ONE_EDGE` frame gives the lost-memory command (speed ≤ `lost_speed`)
    and not a normal one.
  - `test_gradual_push_is_a_jolt`: 0 → 60 over 6 frames, with the commands kept straight
    (wheel 50), sets `doubting`.
  - `test_turn_explained_by_the_commands_is_not_a_jolt`: the controller has been
    commanding full right lock at speed 60 for the window. The heading drops by exactly
    the yaw those commands give over 6 frames. Nothing is set.
  - `test_small_change_is_not_a_jolt`: 0 → 10, and nothing is set.
  - `test_jolt_across_lost_frames`: 0, then LOST, LOST, then 60 within 0.3 s, sets it.
  - `test_a_long_gap_is_not_bridged`: 0, then 1.0 s with nothing (LOST frames), then 60.
    Nothing is set.
  - `test_no_jolt_in_turn_memory`: once turn memory is on (as the existing turn-memory
    tests set it up), a 60° change sets nothing.
  - `test_doubt_ends_with_dashes`: after a jolt, 3 `DASHES` frames clear `doubting`, and
    3 `ONE_EDGE` frames do not.
  - `test_noisy_one_edge_heading_is_not_a_jolt`: 100 `ONE_EDGE` frames, with the heading
    noisy within ±8° around a slow drift, never set it.
- [ ] Run them. Expected: FAIL (no `doubting`).
- [ ] Implement.
- [ ] Run `pytest tests/test_controller.py -q`. Expected: PASS (old tests too).
- [ ] Commit: `feat: the driver notices a push and stops trusting a single edge line`.

### Task 4: The recovery ladder

**Files:**
- modify `driver/controller.py`;
- test in `tests/test_controller.py`.

**Interfaces:**
- **Consumes:** `doubting` and the trusted confidence from Task 3, and `Params.back_s`,
  `search_speed` and `search_s`.
- **Produces:**
  - `Controller(params, can_reverse: bool = True)`.
  - The `Controller.rewinding` property stays True during rewind and back.
  - The new `Controller.searching: bool` property.
  - `Controller.road_side: int`, set when the ladder starts.
  - The steps follow Global Constraints. Back and search are timed with the frames' `t`.
  - After search comes wait. Wait ends, and doubt is dropped, on any non-LOST frame.
    Then normal driving resumes through the usual `recover_frames` gate. A new ladder
    starts only after the lane has been seen and lost again.
  - `forget_motion` ends every step.

- [ ] Write the failing tests:
  - `test_ladder_order_with_reverse`: the history has 10 forward commands at wheel 70,
    then the lane is LOST every frame. The commands show the phases in this order:
    - memory (speed > 0, ≤ `lost_speed`);
    - rewind (negative speed, wheel 70);
    - back (negative speed, wheel at full lock opposite to `road_side`, for `back_s`);
    - search (speed `search_speed`, wheel at full lock toward `road_side`, for `search_s`);
    - stop.
  - `test_ladder_without_reverse`: the same with `can_reverse=False`. No command has a
    negative speed, and the phases are memory, then search, then stop.
  - `test_found_during_search_stops_then_drives`: 3 `BOTH_EDGES` frames during search
    give one stop, then normal commands. `searching` becomes False.
  - `test_road_side_from_heading_then_wheel`: the last lane heading -20 gives -1. With
    no heading, the last wheel 30 gives -1. With neither, it gives +1.
  - `test_road_side_is_fixed_during_the_ladder`: a doubted `ONE_EDGE` frame with heading
    +40 during search does not flip the search wheel.
  - `test_wait_ends_on_any_lane_and_drops_doubt`: after a jolt and a full ladder, a
    `ONE_EDGE` frame ends the wait and `doubting` is False.
  - `test_search_is_not_replayed`: after a search that found the road and then a new
    loss, the rewind replays only normal-driving wheels (not the search lock).
  - `test_jolt_during_the_ladder_does_not_restart_it`: a 60° heading change during back
    does not restart memory or rewind.
  - `test_forget_motion_ends_the_ladder`: during search, `forget_motion` makes
    `rewinding`, `searching` and `doubting` all False.
- [ ] Run them. Expected: FAIL.
- [ ] Implement.
- [ ] Run `pytest tests/test_controller.py tests/test_turn_memory.py -q`. Expected: PASS.
- [ ] Commit: `feat: the recovery ladder: rewind, back up turned, search forward`.

### Task 5: Who can reverse

**Files:**
- modify `driver/driver.py`, `sim/race.py`, `core/car_link.py`, `sim/car_session.py`
  and `sim/pushes.py`;
- test in `tests/test_driver.py`, `tests/sim/test_car_session.py` and
  `tests/sim/test_pushes.py`.

**Interfaces:**
- `Driver(params, camera=None, can_reverse=True)` passes it to the `Controller`.
- `Race(..., can_reverse: bool = True)` passes it to the `Driver`.
- `CarLink.allow_reverse` is a read-only property.
- `CarSession` builds its driver with `can_reverse=getattr(link, "allow_reverse", False)`.
  The test links are fakes, and a missing attribute means no reverse.
- `run_push(..., can_reverse)` passes it to `Race`.

- [ ] Write the failing tests:
  - `test_driver_passes_can_reverse`: `Driver(Params(), can_reverse=False).controller` has
    reverse off.
  - `test_car_session_without_reverse_never_reverses`: use a fake link with
    `allow_reverse = False`, and black frames (always LOST) in Auto, for about 6 s of
    frames. No `link.send` command has a negative speed, and a search command
    (`speed == search_speed`) appears.
  - `test_car_session_with_reverse_lets_the_driver_reverse`: the fake link has
    `allow_reverse = True`, so the controller has reverse on.
  - `test_run_push_without_reverse`: `run_push(Params(), PushScenario("oval", 2.0, -40.0), can_reverse=False)`
    runs, and `Race` got the flag (spy or attribute).
- [ ] Run them. Expected: FAIL.
- [ ] Implement.
- [ ] Run `pytest tests/test_driver.py tests/sim/test_car_session.py tests/sim/test_pushes.py -q`.
  Expected: PASS.
- [ ] Commit: `feat: the driver knows whether the car can reverse`.

### Task 6: The bump key in the window

**Files:**
- modify `sim/session.py` and `sim/broadcast.py` (`KEYS`, `KEY_HELP`);
- test in `tests/sim/test_session.py` and `tests/sim/test_broadcast.py`.

**Interfaces:**
- `Action.PUSH`.
- `Session.handle(Action.PUSH)` calls `self.race.push(angle)`, where
  `angle = side * uniform(40, 120)` from `self._rng = np.random.default_rng(seed)`,
  created in `Session.__init__`. It does nothing when the race is over or the session
  is paused.
- `KEYS[pygame.K_b] = Action.PUSH`, and `KEY_HELP` gets `("B", "bump the car")`.
- `CarSession` has no PUSH: its `handle` ignores unknown actions.

- [ ] Write the failing tests:
  - `test_push_action_turns_the_car`: `|Δheading|` is between 40° and 120°.
  - `test_push_is_ignored_when_paused`.
  - `test_b_key_is_push` (broadcast): `KEYS[pygame.K_b] is Action.PUSH`.
- [ ] Run them. Expected: FAIL.
- [ ] Implement.
- [ ] Run `pytest tests/sim/test_session.py tests/sim/test_broadcast.py tests/sim/test_car_session.py -q`.
  Expected: PASS.
- [ ] Commit: `feat: B bumps the car in the simulator window`.

### Task 7: Closed loop, tuning the defaults, measuring, README

**Files:**
- modify `tests/sim/test_closed_loop.py`, `tests/sim/test_pushes.py`, `README.md` and,
  if the measurements call for it, the defaults in `driver/params.py`.

- [ ] Write the failing closed-loop tests (slow), each with the 40° test's rule (back on
  the road within 5 s + 1 s, not stuck):
  - `test_driver_recovers_from_a_60_degree_push[-60]` and `[+60]` on the oval;
  - `test_driver_recovers_without_reverse`: oval, -60°, `Race(..., can_reverse=False)`.
    If the search alone cannot reach it, ledger it with the measured result, and
    assert what it does reach (for example, not stuck within 8 s at -40°).
  - Flip `test_one_push_reports_stuck_today` to `test_one_push_recovers`: oval at -60°
    is not stuck.
- [ ] Run them. Expected: FAIL only where the defaults fall short. Tune `jolt_deg`,
  `jolt_window_s`, `back_s`, `search_speed` and `search_s` with the probe
  (`python -m sim.pushes`) and the lap tests. Ledger every change and its reason.
- [ ] Run `pytest -q` (the full suite, slow tests included). Expected: all pass.
- [ ] Measure: `python -m sim.pushes --workers 4 --out output/pushes_after.md`,
  `python -m sim.pushes --no-reverse --workers 4`, and
  `python benchmark.py --workers 4 --out output/benchmark_after.md`. Ledger the totals.
  If the race benchmark score or exits for the defaults get worse beyond noise (more
  than 0.05 in the mean score, or a group's exits up by more than 0.2 per race), fix it
  before going on.
- [ ] README:
  - in the driver section, the jolt, the doubt and the ladder (a short paragraph);
  - the push benchmark: how to run it, and the before/after totals, with and without
    reverse;
  - `B` in the window's key table;
  - one line in the real-car steps: push the car by hand on the mat, with and without
    `--allow-reverse`, and watch it recover.
- [ ] Commit: `docs: push recovery in the README, with the push benchmark results`.
