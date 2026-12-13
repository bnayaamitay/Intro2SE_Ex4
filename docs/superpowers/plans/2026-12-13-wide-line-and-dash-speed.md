# Wide line and dash speed Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Get the driver through the real mat's hairpins and faster on steady hand-drawn dashes: a curvature that wobble does not move, a dashes cap that rises when the dashes are steady, the wide line in tight turns, and a loop memory.

**Architecture:** The lane finder (`driver/lane.py`) adds the fit's uncertainty and the bend's side to `LaneEstimate`. The controller (`driver/controller.py`) uses them for the steady dashes cap and the wide-line shift of the steering point. A new `driver/loop_memory.py` learns the loop's turns from the controller's own commands. Every part has a switch and lands off (old behaviour exactly). The last task measures the parts and sets the defaults.

**Tech Stack:** Python 3.13, numpy, OpenCV, pytest. The simulator is `sim/`.

**Spec:** `docs/superpowers/specs/2026-12-13-wide-line-and-dash-speed-design.md`

## Global Constraints

- Every new part lands switched off: with the new parameters at their defaults, the driver behaves exactly as before. The full suite stays green after every task. Defaults change only in Task 6, from measurements.
- At most 4 simulator workers (`sim.pushes.MAX_WORKERS`).
- Never send commands to the real car.
- Write only inside the repo and the scratchpad.
- New parameters live in `driver/params.py`, each with JSON validation (`_POSITIVE` / `_NON_NEGATIVE` / type check by default value).
- Repo text is in English, with minimal mention of the course.
- Commit messages end with `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.
- Branch: `40-real-mat-corner-seam`. Do not push while PR #43 is open: stage 2 commits stay local until the user merges it and approves a push.

## Review Focus

1. **The wide line's outward steer may set off other logic.** Before a turn, the steer away could count as a "tight" frame for the turn memory or as a loop-memory turn, on the wrong side. Expected: no turn memory and no loop event comes from the shift alone (Task 4 test `test_outward_shift_is_not_a_tight_turn`).
2. **A road narrower than the car plus margins, or an unknown width.** Expected: the shift is 0 and never toward the inside (Task 4 test `test_no_shift_without_room_or_width`).
3. **An S-bend flips the bend's side.** Expected: the shift crosses to the other side through the rate limit, never jumping (Task 4 test `test_s_bend_moves_through_the_rate_limit`).
4. **Too few points for a covariance, or a rejected jump that reuses the previous fit.** Expected: the bend counts as 0 unless the sideways march sees a turn. A rejected jump keeps the previous sigma (Task 2 tests `test_too_few_points_count_as_straight`, `test_march_turn_survives_the_uncertainty`).
5. **The loop memory after an exit, a push or manual driving.** Expected: it forgets every time (Task 5 test `test_controller_forgets_the_loop_on_ladder_push_and_manual`).

---

### Task 1: Measuring tools: marshal mode, best lap, recording replay

**Files:**
- Modify: `sim/scenarios.py` (`run_scenario`), `sim/benchmark.py` (`run_benchmark`), `sim/floors.py` (`run_sweep`, `table`, `main`)
- Create: `tools/replay_stats.py`
- Test: `tests/sim/test_floor_sweep.py`, `tests/test_replay_stats.py`

**Interfaces:**
- Produces:
  - `run_scenario(params, scenario, race_seconds=None, mode="headless") -> Summary`;
  - `run_benchmark(param_sets, groups, workers, race_seconds=None, mode="headless")`;
  - `run_sweep(params, groups, floors, workers, race_seconds=None, mode="headless")`;
  - `python -m sim.floors --mode {headless,marshal}`;
  - `replay_stats(frames: Iterable[np.ndarray], params: Params, fps: float, camera: Optional[str] = None) -> Dict[str, float]` with keys `frames`, `share_BOTH_EDGES`, `share_DASHES`, `share_ONE_EDGE`, `share_LOST`, `dashes_median_curvature`, `dashes_mean_speed`, `mean_speed`;
  - `python -m tools.replay_stats --video V [--params P]` prints them.

- [ ] **Step 1: Write the failing tests.**
  - In `tests/sim/test_floor_sweep.py`:
    - `test_table_has_best_lap_column`: `table({"wood": {"board": [Summary(1.5, 1, 12.0, None, 0.0, None), Summary(0.4, 0, None, 3.0, 0.0, None, 1, True)]}})` contains `| Best lap (s) |` in the header and `| 12.0 |` in the row. A group with no finished lap shows `-`.
    - `test_marshal_mode_reaches_the_race`: `main(["--groups", "real_mat", "--floors", "wood", "--seconds", "3", "--workers", "1", "--mode", "marshal"])` returns 0. `main([... "--mode", "bogus"])` exits with argparse error code 2.
  - In `tests/test_replay_stats.py`:
    - `test_replay_counts_confidences_and_speed`: 30 frames of `render_frame(make_bev(P, style="white"), birdseye)` (both edges, straight; build `birdseye` the way `tests/test_driver.py` does). Then `share_BOTH_EDGES > 0.5`, `frames == 30`, `0 < mean_speed <= 70`.
    - `test_replay_of_no_frames_is_empty`: `replay_stats([], P, 20.0)["frames"] == 0`, with no exception.
- [ ] **Step 2: Run** `python -m pytest tests/sim/test_floor_sweep.py tests/test_replay_stats.py -q`. Expected: the new tests FAIL (no column, no `--mode`, no module).
- [ ] **Step 3: Implement.**
  - `mode` is passed through to `Race(..., mode=mode)`.
  - `table` adds a "Best lap (s)" column: the mean of the non-None `best_lap`, formatted `.1f`, or `-`.
  - `--mode` uses `choices=("headless", "marshal")`, default `headless`.
  - `replay_stats` runs a `Driver` over the frames at `t = i / fps`. Its "speed" is `result.command.speed`. Median and mean over an empty set give `nan`.
- [ ] **Step 4: Run** the same tests, then `python -m pytest tests/sim -q`. Expected: PASS.
- [ ] **Step 5: Baselines (measurements, not tests). Save each output and ledger the numbers.**
  - `python -m sim.floors --mode marshal --floors light_wood beige_wood --groups real_mat narrow board --workers 4 --out output/stage2_base_marshal.md`
  - `python -m sim.floors --floors light_wood beige_wood --groups real_mat narrow board --workers 4 --out output/stage2_base.md`
  - `python -m tools.replay_stats --video output/car_20261213_143821_original.mp4` (ledger line `Baseline replay: ...`)
- [ ] **Step 6: Commit** `feat: marshal mode and best lap in the floor sweep; replay stats for a recording (#40)`.

### Task 2: The sure curvature (part 1)

**Files:**
- Modify: `driver/lane.py` (`LaneEstimate`, `LaneFinder.find`, `_estimate`, `_curvature`), `driver/params.py`
- Test: `tests/test_lane_sure_curvature.py`, `tests/test_params.py`

**Interfaces:**
- Produces:
  - `LaneEstimate` gains, after `heading_deg`, with defaults so that existing constructors still work:
    - `curvature_raw: float = 0.0`, today's curvature, including the march;
    - `curvature_sigma: float = 0.0`, in 1/cm; `math.inf` when unknown;
    - `bend: int = 0`, +1 when the road bends right, -1 when it bends left, 0 when straight or unknown.
  - `lane.curvature` = `max(0, curvature_raw_fit - curve_sure_sigmas * curvature_sigma)`, then the march curvature is applied with `max(...)` as today.
  - Param `curve_sure_sigmas: float = 0.0` (`_NON_NEGATIVE`).

- [ ] **Step 1: Write the failing tests** in `tests/test_lane_sure_curvature.py`. Use `finder_with_width` / `find` as in `tests/test_lane_turns.py`, and `P = traced_params(curve_sure_sigmas=2.0)` unless the test says otherwise.
  - `test_wobbly_dashes_read_straight`: dashes only (`edges=()`), with `center_cm=lambda f: 0.5 * math.sin(f / 2.0)` (about 0.5 cm wobble, a 12.6 cm period). With sigmas 0, `est.curvature_raw > 0.01`; this proves the wobble reads as a bend. With sigmas 2, `est.curvature < 0.3 * est.curvature_raw`.
  - `test_real_turn_still_seen`: `right_turn(20.0)`, both edges plus dashes: `est.curvature >= 0.7 * est.curvature_raw` and `est.curvature > 0.02`.
  - `test_clean_straight_unchanged`: a straight road with both edges: `abs(est.curvature - est.curvature_raw) < 0.002`.
  - `test_bend_side`: `right_turn(20)` gives `bend == +1`. The mirror, `lambda f: -right_turn(20)(f)`, gives `bend == -1`.
  - `test_zero_sigmas_is_the_old_curvature`: with `traced_params()` (default 0), `est.curvature == est.curvature_raw` on `right_turn(20)` and on the wobble.
  - `test_too_few_points_count_as_straight`: a lane whose fit has at most `poly_degree + 2` center points. Build it with `edge_until_cm` short enough, or call `_estimate` with 4 points; the executor picks and ledgers. Then `curvature_sigma == math.inf` and `curvature == 0.0` unless the march applies.
  - `test_march_turn_survives_the_uncertainty`: the existing hairpin case where `extra` is used. Reuse a case from `tests/test_lane_hairpins.py` that has a non-empty march. With sigmas 2, `est.curvature >= ` the march curvature.
  - In `tests/test_params.py`: `curve_sure_sigmas: -1` in JSON raises `ValueError`.
- [ ] **Step 2: Run** `python -m pytest tests/test_lane_sure_curvature.py -q`. Expected: FAIL, because the fields do not exist.
- [ ] **Step 3: Implement.**
  - **The fit.** In `find`, fit this frame with `np.polyfit(ys, xs, deg, cov=True)` when `len(ys) > deg + 2`; otherwise the covariance is `None`. Keep the covariance padded to the size of `p.poly_degree + 1`, like the coefficients.
  - **Smoothing and rejected jumps.** On a smoothed frame, the covariance is this frame's (conservative). On a rejected jump, reuse `self.prev_cov` along with `prev_coeffs`. `reset()` clears `prev_cov`.
  - **Sigma.** In `_estimate`, take the Jacobian of `_curvature(coeffs, ...)` with respect to the coefficients by central finite differences (a step of `1e-6 * max(1, |c|)`). Then `sigma = sqrt(J C Jᵀ)`, or `inf` when the covariance is `None`.
  - **The bend's side.** It comes from the same three points: `bend = -sign(cross)`, where `cross = (b-a)×(c-a)` in (lateral, forward) cm. It is 0 when `curvature_raw == 0`.
- [ ] **Step 4: Run** the new tests, then `python -m pytest -q`. Expected: all pass (the default 0 keeps every old test).
- [ ] **Step 5: Measure (ledger the numbers).**
  - Replay the recording with `curve_sure_sigmas` 0, 1, 2 and 3 (write each value to a scratch JSON). Ledger `dashes_median_curvature` and `dashes_mean_speed` for each.
  - Run `python -m sim.floors --floors light_wood beige_wood --groups real_mat narrow board --workers 4 --params <sigmas 2> --out output/stage2_p1.md`.
  - Ledger a `Measure part 1:` line comparing against `stage2_base.md`. The default stays 0 until Task 6.
- [ ] **Step 6: Commit** `feat: lane curvature counts only the bend larger than the fit's uncertainty (#40)`.

### Task 3: The steady dashes cap (part 2)

**Files:**
- Modify: `driver/controller.py` (`_cap`, `_drive`, `forget_motion`), `driver/params.py`
- Test: `tests/test_steady_dashes.py`, `tests/test_params.py`

**Interfaces:**
- Consumes: `LaneEstimate.target_cm`, `heading_deg`, `road_width_cm`, `confidence`.
- Produces:
  - `Controller.steady_frames: int`.
  - Params:
    - `steady_dashes: bool = False`;
    - `steady_shift_frac: float = 0.1`;
    - `steady_heading_deg: float = 5.0`;
    - `steady_min_frames: int = 5`;
    - `cap_dashes_rise: float = 2.0`;
    - `cap_dashes_top: float = 70.0`.
  - All the numeric ones go in `_POSITIVE`.

- [ ] **Step 1: Write the failing tests** in `tests/test_steady_dashes.py`. Use `lane()` as in `tests/test_controller.py`, extended with `heading` and `width`. Use `P = traced_params(steady_dashes=True)`.
  - `test_steady_dashes_raise_the_cap`: 60 frames of straight DASHES at `x_cm=0`, `heading 0`. The final speed is greater than `P.cap_dashes` and at most `P.cap_dashes_top`.
  - `test_cap_rises_gradually`: per-frame caps after `steady_min_frames` grow by at most `cap_dashes_rise` (also bounded by `speed_rise_per_frame`). Compare `c._cap_for(lane)` if exposed, or the speeds.
  - `test_sideways_jump_drops_the_cap_at_once`: after 60 steady frames, a frame shifted sideways by `0.2 * width` gives speed `<= P.cap_dashes`, and `steady_frames == 0`.
  - `test_heading_change_resets`: same, with a heading change of 10°.
  - `test_unknown_width_is_not_steady`: `road_width_cm=None` keeps the cap at `cap_dashes`.
  - `test_one_edge_keeps_its_cap`: steady ONE_EDGE frames stay at or below `cap_one_edge`.
  - `test_switch_off_is_the_old_cap`: with `traced_params()` (default off), 60 steady DASHES frames end at `cap_dashes` exactly.
  - In `tests/test_params.py`: `steady_min_frames: 0` raises, and `steady_dashes: "yes"` raises.
- [ ] **Step 2: Run** `python -m pytest tests/test_steady_dashes.py -q`. Expected: FAIL.
- [ ] **Step 3: Implement.**
  - **Steady frame.** In `_drive`, after the lane is accepted, update `steady_frames`. A frame is steady when its confidence is at least DASHES, the width is known, the previous frame was accepted, `|Δtarget lateral| <= steady_shift_frac * road_width_cm`, and `|Δheading| <= steady_heading_deg`. A None heading counts as not steady. Any other frame sets `steady_frames` to 0, and so do LOST frames, the ladder, the turn memory and `forget_motion`.
  - **The cap.** The DASHES cap is `cap_dashes` until `steady_frames >= steady_min_frames`. After that it is `min(cap_dashes_top, cap_dashes + cap_dashes_rise * (steady_frames - steady_min_frames + 1))`.
- [ ] **Step 4: Run** the new tests, then `python -m pytest -q`. Expected: all pass.
- [ ] **Step 5: Measure.**
  - Replay the recording, and run the light/beige sweep (as in Task 2), with `steady_dashes` on × `cap_dashes` 25 and 40. Use `curve_sure_sigmas` at the best value of Task 2.
  - Ledger a `Measure part 2:` line.
- [ ] **Step 6: Commit** `feat: the dashes speed cap rises while the dashed line stays steady (#40)`.

### Task 4: The wide line (part 3a)

**Files:**
- Modify: `driver/controller.py` (`_drive`, `forget_motion`, the ladder start, the turn memory start), `driver/params.py`
- Test: `tests/test_wide_line.py`, `tests/test_params.py`

**Interfaces:**
- Consumes: `LaneEstimate.curvature_raw`, `curvature_sigma`, `bend`, `road_width_cm`, `heading_deg`, `target_cm`; `car_specs.CAR_WIDTH_CM`.
- Produces:
  - `Controller.wide_offset_cm: float`, the signed shift: + moves the steering point right.
  - `Controller._wide_target(lane) -> Tuple[float, float]`, used by `_drive` in place of `lane.target_cm`.
  - Params:
    - `wide_line: bool = False`;
    - `wide_sure_sigmas: float = 1.0` (`_NON_NEGATIVE`);
    - `wide_min_curvature: float = 0.0286`;
    - `wide_full_curvature: float = 0.0667`;
    - `wide_margin_cm: float = 1.0` (`_NON_NEGATIVE`);
    - `wide_step_cm: float = 0.5`;
    - `wide_return_cm: float = 0.3`;
    - the remaining ones go in `_POSITIVE`.
  - `load_params` raises unless `wide_full_curvature > wide_min_curvature`.

- [ ] **Step 1: Write the failing tests** in `tests/test_wide_line.py`. Use `P = traced_params(wide_line=True)`. Build lanes with `curvature_raw`, `curvature_sigma=0`, `bend`, `road_width_cm=12.4` and `heading 0`.
  - `test_straight_has_no_shift`: 20 straight frames give `wide_offset_cm == 0` and the same wheel as with the switch off.
  - `test_tight_right_bend_shifts_left`: 30 frames of `curvature_raw=0.07`, `bend=+1`. Then `wide_offset_cm == pytest.approx(-((12.4 - 3.0) / 2 - 1.0))`, and the wheel is lower than with the switch off on the same lane.
  - `test_ramp_between_min_and_full`: a curvature halfway between min and full gives an offset of about half of full, after settling.
  - `test_shift_is_rate_limited`: on the first tight frame `|wide_offset_cm| <= wide_step_cm`. When the bend ends, each frame lowers `|offset|` by at most `wide_return_cm`.
  - `test_s_bend_moves_through_the_rate_limit`: 30 frames of `bend +1`, then `bend -1`. Each frame's offset change is at most `wide_step_cm`, and the offset ends positive.
  - `test_no_shift_without_room_or_width`: `road_width_cm=4.0` or `None` gives an offset of 0.
  - `test_uncertain_bend_does_not_shift`: `curvature_raw=0.07` with `curvature_sigma=0.06` and `wide_sure_sigmas=1` gives 0.01, which is below min, so the offset is 0.
  - `test_off_in_turn_memory_and_ladder`: once the turn memory starts (the sequence of `tests/test_turn_memory.py::test_sudden_straight_in_a_tight_turn_keeps_turning_slowly`, with the bend set), `wide_offset_cm == 0`. The same holds after `forget_motion`.
  - `test_outward_shift_is_not_a_tight_turn`: during 10 frames of approach (a straight with a tight bend ahead, `curvature_raw=0.07`, `x_cm=0`), `tight_frames` stays 0 and `in_turn_memory` is False.
  - In `tests/test_params.py`: `wide_full_curvature <= wide_min_curvature` raises.
- [ ] **Step 2: Run** `python -m pytest tests/test_wide_line.py -q`. Expected: FAIL.
- [ ] **Step 3: Implement.**
  - **The bend.** `kappa = max(0, curvature_raw - wide_sure_sigmas * curvature_sigma)`, treating `inf` as making `kappa` 0.
  - **The ramp.** It is `clip((kappa - min) / (full - min), 0, 1)` when `kappa >= min`, and 0 otherwise.
  - **The wanted offset.** `room = max(0, (W - CAR_WIDTH_CM) / 2 - wide_margin_cm)`. The wanted offset is `-bend * ramp * room`.
  - **The rate limit.** Move `wide_offset_cm` toward the wanted offset by at most `wide_step_cm` when `|wanted| > |current|` on the same side (or the side changes), and by at most `wide_return_cm` otherwise.
  - **The target.** It is moved along the right-normal of the heading: `(cos h, -sin h) * offset`, with `h = heading_deg` (0 if None).
  - **Resets.** The offset is reset to 0 on LOST, at the start of the turn memory and of the ladder, and in `forget_motion`.
  - **If the outward-shift test fails,** exclude the frames where the wheel's side is opposite to `bend` (the outward approach) from `tight_frames`, and ledger it as a Ruling.
- [ ] **Step 4: Run** the new tests, then `python -m pytest -q`. Expected: all pass.
- [ ] **Step 5: Measure.**
  - Run the light/beige sweep, headless and marshal, with parts 1 and 2 at their best values, `wide_line` on, and `wide_sure_sigmas` 0, 1 and 2.
  - Ledger a `Measure part 3a:` line. The key number is whether `real_mat` stuck falls below 100 % and where the races end.
- [ ] **Step 6: Commit** `feat: the wide line: steer toward the outside of a tight turn ahead (#40)`.

### Task 5: The loop memory (part 3c)

**Files:**
- Create: `driver/loop_memory.py`
- Modify: `driver/controller.py` (feed it, use it, forget it), `driver/params.py`
- Test: `tests/test_loop_memory.py`

**Interfaces:**
- Consumes: `Controller.wide_offset_cm` and the wanted-offset logic of Task 4; `turn_commit_wheel`, `recover_frames`.
- Produces:
  - `LoopMemory(params)`, with `observe(wheel: float, dist_cm: float) -> None`, `known -> bool`, `next_turn() -> Optional[Tuple[int, float]]` (side, cm left), `forget() -> None` and `events: List[Tuple[int, float]]` (side, gap cm).
  - Params:
    - `loop_memory: bool = False`;
    - `loop_match_turns: int = 3`;
    - `loop_tolerance: float = 0.25`;
    - `loop_prepare_cm: float = 25.0`;
    - all in `_POSITIVE`.

Rules (the spec leaves the matching rule to the builder; these are the plan's decisions):
- **Distance.** `dist_cm = speed / 100 * car_specs.MAX_SPEED_CM_S * dt` per driving frame. These are nominal cm: the scale is the same on every lap.
- **A turn event.** `|wheel - 50| >= turn_commit_wheel` on one side for `recover_frames` frames in a row opens a turn of that side. It closes after `recover_frames` frames that are not tight. Each opening is an event `(side, gap)`, where `gap` is the distance since the previous opening. The first event's gap is not compared.
- **The loop.** It is known when, for the smallest `P >= 2` with `n >= P + loop_match_turns`, the last `loop_match_turns` events match the events `P` earlier. They match when the sides are equal and `|gap_i - gap_{i-P}| <= loop_tolerance * max(gap_i, gap_{i-P})` (the gaps are compared only when `i - P >= 1`).
- **The prediction.** The next turn is event `n - P`. The distance left is its gap minus the distance since the last event.
- **Forgetting.** A mismatch forgets: an event whose side differs from the prediction, or whose gap is off by more than the tolerance, or a distance since the last event beyond `(1 + tol) * predicted gap`. The new event is then kept as the first of a fresh record. The controller also calls `forget()` at the ladder start, when the push is detected (`_doubting` set), and in `forget_motion`.
- **Use.** When `loop_memory` and `wide_line` are on, the memory is known, and the next turn is within `loop_prepare_cm`, the controller's wanted offset is `-side * room` (a full ramp) if the camera's own wanted offset is 0. The camera's wanted offset wins when it is not 0.

- [ ] **Step 1: Write the failing tests** in `tests/test_loop_memory.py`. A helper `drive(mem, turns)` feeds a synthetic loop: a straight of `gap` cm at 1 cm per frame, then a tight turn of 8 frames.
  - `test_learns_a_loop_and_predicts_the_next_turn`: the loop `[(+1, 40), (-1, 25), (+1, 60), (+1, 30)]`, repeated twice. After that, `known` is True and `next_turn()` gives `(+1, ~40 - straight driven)`.
  - `test_no_loop_from_the_first_lap`: after one lap, `known` is False.
  - `test_mismatch_forgets`: a learned loop, then a turn of the wrong side, gives `known` False and a record of 1 event.
  - `test_a_turn_that_never_comes_forgets`: a learned loop, then driving `1.5 * gap` with no turn, gives `known` False.
  - `test_short_wobble_is_not_a_turn`: `recover_frames - 1` tight frames give no event.
  - `test_controller_forgets_the_loop_on_ladder_push_and_manual`: a `Controller` with `loop_memory=True` and a known loop (inject the events), then each of `_start_ladder`, a detected push and `forget_motion` gives `known` False.
  - `test_memory_starts_the_shift_before_the_turn_is_seen`: a known loop whose next turn is `+1` within `loop_prepare_cm`, with a straight lane (`curvature_raw 0`). The wanted offset is negative, and `wide_offset_cm` moves toward `-room`.
  - `test_switch_off_records_nothing`: with `loop_memory=False`, `controller.loop.events == []` after driving.
- [ ] **Step 2: Run** `python -m pytest tests/test_loop_memory.py -q`. Expected: FAIL.
- [ ] **Step 3: Implement** `LoopMemory` per the rules above, and wire it into `Controller.step` for driving frames only (never the ladder).
- [ ] **Step 4: Run** the new tests, then `python -m pytest -q`. Expected: all pass.
- [ ] **Step 5: Measure.**
  - Run the light/beige sweep in marshal mode, parts 1, 2 and 3a on, `loop_memory` off and on.
  - Ledger a `Measure part 3c:` line, with laps, exits and best lap.
- [ ] **Step 6: Commit** `feat: loop memory: learn the loop's tight turns and move outside before they come into view (#40)`.

### Task 5b: Look-ahead that grows with speed (part 0, added in spec Revision 1)

**Files:**
- Modify: `driver/controller.py` (`pursuit_cm`), `driver/driver.py` (hand it to the finder), `driver/lane.py` (`LaneFinder.pursuit_cm`, `_target`), `driver/params.py`
- Test: `tests/test_pursuit_lookahead.py`, `tests/test_params.py`

**Interfaces:**
- `Controller.pursuit_cm() -> float`.
- `LaneFinder.pursuit_cm: Optional[float]`: when None, `_target` uses `steer_lookahead_cm`.
- Params: `steer_lookahead_per_speed_s: float = 0.0` (`_NON_NEGATIVE`) and `steer_lookahead_max_cm: float = 25.0` (`_POSITIVE`).

- [ ] **Step 1: Write the failing tests.**
  - `test_lookahead_is_the_base_when_off_or_stopped`: `pursuit_cm()` is the base when the switch is off, and also when stopped with it on.
  - `test_lookahead_grows_with_speed_and_is_capped`: with `k=0.2` at speed 70, `pursuit_cm()` is `9 + 0.2 * 0.7 * MAX_SPEED_CM_S` under the cap, and exactly the cap at `k=1`.
  - `test_reverse_does_not_grow_it`: a reverse command gives the base.
  - `test_finder_target_uses_the_given_distance`: on a straight traced road, `pursuit_cm=30` puts `hypot(target_cm)` at about 30. `None` puts it at about `steer_lookahead_cm`.
  - `test_driver_hands_it_over`: after a frame with `controller.last` at speed 70 and k > 0, `driver.lane_finder.pursuit_cm == driver.controller.pursuit_cm()` as used for that frame.
  - The params checks.
- [ ] **Step 2: Run** the tests. Expected: FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** the tests, then the full suite. Expected: all pass.
- [ ] **Step 5: Measure.** Use `k` 0.1, 0.2 and 0.3 with the max 20 and 30, headless on light/beige (12 workers allowed on 2026-12-13), then the best two in marshal mode. Ledger a `Measure part 0:` line. Parts 1-3 are measured again on top of the best part 0 in Task 6.
- [ ] **Step 6: Commit** `feat: the steering point moves farther ahead as the car goes faster (#40)`.

### Task 6: Defaults from the measurements, the 80 % straight and the README

**Files:**
- Modify: `driver/params.py` (defaults), tests that pin old defaults (e.g. `tests/test_controller.py::test_confidence_caps`), `README.md`, the spec (a "Revision 1" with the numbers)
- Test: the full suite

- [ ] **Step 1: Measure the 80 % straight.** Use the chosen set with the speed table's straight row at 80 and `cap_dashes_top` 80, headless on light/beige, all three groups. Ledger a `Measure 80:` line.
- [ ] **Step 2: Decide each default with the spec's rule.**
  - A part is on when it helps on `real_mat` / narrow (on `beige_wood` and `light_wood` first) and the boards are no worse: laps within 0.1 of the baseline, exits not up.
  - Parts 1 and 2 may also qualify by the replay alone, with neutral simulator numbers.
  - **Stop and ask the user** when results are mixed, when `cap_dashes` 40 brings more exits than 25, or for the 80 % straight; the spec says those go to the user. Ledger each decision as a Ruling.
- [ ] **Step 3: Update the tests whose pinned values change with the new defaults.** Run `python -m pytest -q`. Expected: all pass.
- [ ] **Step 4: Run the final sweep.** `python -m sim.floors --workers 4 --out output/floors_stage2.md` (all floors, headless) and the marshal run on light/beige.
- [ ] **Step 5: Write the results.**
  - In the README, add "### Stage 2 (2026-12-..)" before "Floor sweep": what each part does and its switch, then the before/after table for real_mat, narrow and board, and the replay numbers.
  - In the spec, add Revision 1 with the measured values and the chosen defaults.
- [ ] **Step 6: Commit** `feat: stage 2 defaults from the floor sweep; README and design results (#40)`.
