# Simple driver (#48) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A second driver, chosen with `--driver simple`, that builds one center path from both
edges and the dashes, carries it in one memory moved by the car's own commands, follows it with
pure pursuit at a speed set by the path's curvature, and draws the road it believes in on the
camera image.

**Architecture:** A new package `driver/simple/` with one module per stage (points, path, memory,
control) and a `SimpleDriver` with the same interface as `Driver` (`step`, `forget_motion`,
returning `DriveResult`). The recovery ladder moves out of `Controller` into `driver/recovery.py`,
and both drivers use it. `DriveResult` gains an optional road view that the overlay draws.

**Tech Stack:** Python 3, NumPy, OpenCV, pytest.

**Spec:** `docs/superpowers/specs/2026-12-15-simple-driver-design.md`

## Global Constraints

- The old driver's behavior does not change: the full suite (752 passed, 6 xfailed on this
  branch at 640408a) stays green after every task.
- Old files are untouched apart from moving the ladder out (`driver/controller.py`), the optional
  road fields (`driver/driver.py`), the overlay (`driver/overlay.py`, `sim/broadcast.py`) and the
  `--driver` plumbing. Old pure functions may be imported (`steer_to_wheel`, `travel_cm_s`,
  `line_mask`, `BirdsEye`).
- No per-case rules (one corner, one track, one drive). Every new parameter has a physical unit.
- Car frame everywhere in `driver/simple/`: `(lateral cm, + right; forward cm from the camera's
  ground point)`, the convention of `LaneEstimate.target_cm`.
- Measured radii come from `core/car_specs.py` through `Params` (`wheelbase_cm`, `max_steer_deg`,
  `max_steer_left_deg`): about 11 cm right and 15.4 cm left at full lock.
- `--driver` defaults to `classic` (the old driver) everywhere.
- Full suite: `python -m pytest -q` (about 6 minutes). Single files run in seconds.

## Review Focus

1. **The path folds back in a hairpin.** A path `lateral = f(forward)` cannot hold a road that
   turns more than 90 degrees. Expected: the far points of a hairpin are dropped as outliers and
   the path stays on the near part, not bent into a wrong S. Test in Task 3
   (`test_fit_keeps_the_near_part_of_a_hairpin`).
2. **One edge seen, taken for the wrong side.** With a bad guide, a right edge can be classified
   as left, which puts the center a full road width off. Expected: with a carried path the
   classification follows it. Test in Task 4 (`test_one_edge_side_follows_the_guide`).
3. **A path seen only a few cm ahead.** Expected: slow, not full speed into the unknown. Test in
   Task 6 (`test_short_path_is_slow`).
4. **Reverse while the ladder runs.** The memory must move backward with a negative speed, not
   forward. Test in Task 5 (`test_reverse_moves_points_forward`).
5. **The frame shows no road at all** (black frame, first frame). Expected: stop, state `LOST`,
   no band drawn, no exception. Test in Task 7 (`test_black_frame_stops_and_draws_nothing`).

---

## File Structure

| File | Responsibility |
|---|---|
| `driver/recovery.py` (new) | `RecoveryLadder`: history, rewind, back, search, wait |
| `driver/controller.py` | uses `RecoveryLadder`; no other change |
| `driver/simple/__init__.py` (new) | empty |
| `driver/simple/params.py` (new) | `SimpleParams`, the new driver's 15 parameters |
| `driver/simple/path.py` (new) | `Path`, `fit_path`, cm <-> BEV px |
| `driver/simple/points.py` (new) | stage 1 `find_points`, and `center_estimates` (point -> center) |
| `driver/simple/memory.py` (new) | `move_points` (odometry), `PathMemory` |
| `driver/simple/control.py` (new) | steering point, speed from curvature |
| `driver/simple/driver.py` (new) | `SimpleDriver`: the four stages, the ladder, the road views |
| `driver/road_view.py` (new) | `RoadView` dataclass (what the overlay draws) |
| `driver/driver.py` | `DriveResult.road`, `DriveResult.road_bev` (optional, default None) |
| `driver/overlay.py` | draws the road view; `state_text` |
| `driver/choose.py` (new) | `make_driver(name, params, camera)` |
| CLIs and sim | `--driver` on `simulate.py`, `benchmark.py`, `drive.py`, `tools/replay_stats.py` |

---

### Task 1: The recovery ladder in its own module

**Files:**
- Create: `driver/recovery.py`
- Modify: `driver/controller.py`
- Test: `tests/test_recovery.py`

**Interfaces:**
- Produces: `class RecoveryLadder(params: Params)` with
  - `remember(cmd: Command, frame_dt: float) -> None` (forward commands only; keeps
    `ceil(params.rewind_s / frame_dt)` of them, as `Controller._remember` does now)
  - `clear_history() -> None`, property `has_history -> bool`
  - `start(t: float, road_side: int, back_first: bool) -> Command` (the first ladder command)
  - `frame(seen: bool, t: float) -> Command`: in `wait`, always `Command.stop()` (the caller
    ends a wait); otherwise counts seen frames in a row, and at `params.recover_frames` returns
    `Command.stop()` and becomes inactive; else the current step's command
  - `end() -> None` (inactive, no command)
  - properties `active -> bool`, `step -> Optional[str]` (`"rewind"`, `"back"`, `"search"`,
    `"wait"`, None), `rewinding`, `searching`, `road_side -> int`

- [ ] **Step 1: Write the failing tests** (`tests/test_recovery.py`), with `P = Params()` and
  `dt = 0.05`:
  - `test_rewind_replays_history_backward`: remember `Command(70, 40)` then `Command(30, 40)`;
    `start(0.0, 1, False)` returns `Command(wheel=30, speed=-P.rewind_speed)` and `rewinding`.
  - `test_back_then_search_then_wait`: empty history, `start(0, 1, False)`; then
    `frame(False, t)` gives `Command(0, -P.rewind_speed)` during `back` (wheel at full lock away
    from road side +1), `Command(100, P.search_speed)` after `P.back_s`, and `Command.stop()`
    with `step == "wait"` after `P.back_s + P.search_s`.
  - `test_back_first_skips_the_rewind`: with history, `start(0, -1, True)` gives
    `Command(100, -P.rewind_speed)` and `step == "back"`.
  - `test_seen_frames_end_the_ladder`: `P.recover_frames` calls of `frame(True, t)`: the last
    returns `Command.stop()`, then `active` is False.
- [ ] **Step 2:** Run `python -m pytest tests/test_recovery.py -q`. Expected: FAIL (no module).
- [ ] **Step 3:** Move `_remember`, `_rewind_step`, `_enter`, `_ladder_command` and the
  found-frames part of `_ladder_frame` from `Controller` into `RecoveryLadder`, unchanged in
  behavior. `Controller` keeps `_decide_road_side`, the push doubt, `lost_since` and the
  turn-memory resets, and calls `self.ladder.*`. `Controller.rewinding`, `.searching` and
  `.road_side` become properties that read the ladder. The wait-ends-on-any-lane check in
  `Controller.step` calls `self.ladder.end()`. On recovery (`frame` left the ladder inactive)
  the controller resets `lost_since`, `good_frames` and the turn memory as `_ladder_frame` does
  now.
- [ ] **Step 4:** Run `python -m pytest tests/test_recovery.py tests/test_controller.py tests/test_turn_memory.py tests/sim/test_session.py -q`. Expected: all pass.
- [ ] **Step 5:** Run `python -m pytest -q`. Expected: 752 + 4 passed, 6 xfailed.
- [ ] **Step 6: Commit** `refactor: the recovery ladder in its own module (#48)`.

### Task 2: Parameters and the path

**Files:**
- Create: `driver/simple/__init__.py`, `driver/simple/params.py`, `driver/simple/path.py`
- Test: `tests/simple/__init__.py`, `tests/simple/test_path.py`

**Interfaces:**
- Produces: `@dataclass SimpleParams` with these fields and defaults:

  | Field | Default | Meaning |
  |---|---|---|
  | `road_width_cm` | 12.0 | line to line (pink mat 11-13 cm) |
  | `dash_offset_cm` | 0.0 | the dashes are this far right of the center (pink mat: centered; white sheet: 0.8) |
  | `edge_weight` | 1.0 | fit weight of an edge's center estimate |
  | `dash_weight` | 1.0 | fit weight of a dash's center estimate |
  | `outlier_cm` | 3.0 | estimates farther than this from the first fit are dropped |
  | `curve_min_span_cm` | 6.0 | points spanning less forward distance fit a straight line |
  | `memory_cm` | 30.0 | a carried sample is forgotten after this much driving |
  | `memory_weight` | 0.5 | weight of a fresh carried sample (falls linearly to 0 at `memory_cm`) |
  | `delay_s` | 0.15 | camera delay: the path is moved ahead by this much driving |
  | `lookahead_cm` | 12.0 | distance of the steering point from the camera |
  | `lateral_accel_cm_s2` | 20.0 | sideways acceleration limit on the path ahead |
  | `preview_cm` | 25.0 | how far ahead the curvature counts for the speed |
  | `reach_s` | 0.5 | the car takes at least this long to reach the end of the path |
  | `min_speed` | 25.0 | % while a path is followed (the car does not move below ~18 %) |
  | `max_speed` | 100.0 | % cap |

- Produces: `@dataclass Path` with `coeffs: np.ndarray` (lateral = `np.polyval(coeffs, forward)`),
  `y0: float`, `y1: float` (forward range of the points it was fitted to), `seen0`, `seen1:
  Optional[float]` (forward range of this frame's points among them; None when only carried
  points), methods `lateral(y)`, `curvature(y)` (signed, + bends right:
  `x'' / (1 + x'^2) ** 1.5`), `max_abs_curvature(lo, hi) -> float` (sampled every 0.5 cm within
  `[max(lo, y0), min(hi, y1)]`, 0 when empty), `samples(step_cm=0.5) -> np.ndarray (N, 2)` from
  `y0` to `y1`, near first.
- Produces: `fit_path(xy: np.ndarray, weight: np.ndarray, seen: np.ndarray, sp: SimpleParams) -> Optional[Path]`.
- Produces: `cm_to_bev(birdseye, xy) -> np.ndarray` and `bev_to_cm(birdseye, px) -> np.ndarray`
  (`x_px = width_px / 2 + lateral * px_per_cm`, `row = forward_cm_to_row(forward)`).

- [ ] **Step 1: Write the failing tests** (`tests/simple/test_path.py`):
  - `test_fit_a_straight_line`: points on `lateral = 2.0` from forward 8 to 30 cm -> `lateral(20)
    == approx(2.0, abs=0.05)`, `curvature(20) == approx(0, abs=1e-3)`.
  - `test_fit_a_circle`: points on a right circle of radius 40 cm tangent at the origin
    (`lateral = 40 - sqrt(40**2 - y**2)`, forward 8..25) -> `curvature(15) == approx(1/40, rel=0.15)`.
  - `test_outliers_are_dropped_once`: the straight-line points plus three at `lateral = 9` ->
    `lateral(20) == approx(2.0, abs=0.1)`.
  - `test_short_span_fits_a_line`: points from forward 8 to 12 on a curve -> `len(coeffs) == 2`.
  - `test_too_few_points_is_none`: two points -> None.
  - `test_seen_range`: 10 seen points at forward 8..15 and 10 unseen at 16..30 -> `seen0 == 8`,
    `seen1 == 15`, `y1 == 30`; all unseen -> `seen0 is None`.
  - `test_fit_keeps_the_near_part_of_a_hairpin` (Review Focus 1): center points of a right
    hairpin of radius 9 cm (the near half circle, so the far points come back toward the car)
    -> the path's `lateral` at forward 10 is within 1.5 cm of the true center there.
  - `test_cm_bev_round_trip`: `bev_to_cm(be, cm_to_bev(be, xy))` equals `xy` for
    `BirdsEye(Params(), Params().calibration("car"))`.
- [ ] **Step 2:** Run `python -m pytest tests/simple/test_path.py -q`. Expected: FAIL.
- [ ] **Step 3:** Implement. `fit_path`: needs 3 or more points and a forward span of at least
  1 cm, else None. Degree 2, or 1 when the span is under `curve_min_span_cm`.
  `np.polyfit(y, x, deg, w=np.sqrt(weight))`, then drop points with `|residual| > outlier_cm` and
  fit once more (if 3 or more remain; else None).
- [ ] **Step 4:** Run `python -m pytest tests/simple/test_path.py -q`. Expected: PASS.
- [ ] **Step 5: Commit** `feat: the simple driver's parameters and path fit (#48)`.

### Task 3: Stage 1 and the center estimates

**Files:**
- Create: `driver/simple/points.py`
- Test: `tests/simple/test_points.py`

**Interfaces:**
- Consumes: `Path`, `SimpleParams`, `bev_to_cm` (Task 2); `line_mask` (`driver/lines.py`).
- Produces: `LEFT, RIGHT, DASH = 0, 1, 2`; `@dataclass Points` with `xy: (N, 2)` cm,
  `kind: (N,) int8`, `tangent: (N, 2)` unit vectors along the line (forward component >= 0).
- Produces: `find_points(bev, valid, params: Params, sp: SimpleParams, birdseye, guide: Optional[Path]) -> Points`.
- Produces: `center_estimates(points: Points, sp: SimpleParams) -> Tuple[np.ndarray, np.ndarray]`
  (center xy (N, 2), weight (N,)).

- [ ] **Step 1: Write the failing tests** (`tests/simple/test_points.py`), frames from
  `tests.synth.make_bev(Params(), width_cm=12.0, line_cm=0.6, outside="surface", ...)` with
  `valid` all True:
  - `test_straight_road_gives_both_edges_and_dashes`: kinds LEFT, RIGHT and DASH are all present;
    LEFT points near lateral -6, RIGHT near +6, DASH near 0 (abs 0.5 cm).
  - `test_center_estimates_meet_in_the_middle`: on the straight road, every estimate's lateral
    is within 0.6 cm of 0.
  - `test_edge_estimates_move_along_the_normal`: a road curving right with radius 30 cm: the
    estimates from the left edge at forward 20 are within 0.8 cm of the true center there.
  - `test_dash_offset_moves_dash_estimates`: `dash_offset_cm=0.8`, dashes drawn 0.8 cm right
    of the center (`dash_offset_cm=0.8` in `make_bev`) -> dash estimates within 0.4 cm of 0.
  - `test_one_edge_side_follows_the_guide` (Review Focus 2): only the right edge drawn
    (`edges=("right",)`), the road center at lateral -3; with a guide `Path` at lateral -3 the
    edge points are RIGHT; their estimates are within 0.8 cm of -3.
  - `test_far_neighbor_edge_is_ignored`: a second road beside it (`neighbor_offset_cm=20.0` in
    `make_bev`, so its left edge is at lateral +14) gives no points beyond lateral 12.
- [ ] **Step 2:** Run `python -m pytest tests/simple/test_points.py -q`. Expected: FAIL.
- [ ] **Step 3:** Implement `find_points`:
  1. `mask = line_mask(bev, valid, params)`; `W = sp.road_width_cm * px_per_cm`.
  2. Dashes: the connected blobs of `mask` that pass the old shape test with the old fields
     (`dash_min_len_frac`, `dash_max_len_frac`, `dash_max_thick_frac`, `dash_min_aspect`,
     `dash_max_angle_deg`, all times `W`), with the angle measured against the guide's direction
     at the blob (straight ahead without a guide), and not touching the side of the view (the
     same test as `LaneFinder._dash_shapes`; a copy, without the chain and gap checks).
  3. Edges: the blobs of `mask & ~dashes` that reach `params.edge_min_len_frac * W` forward or
     span `params.edge_min_span_frac * W` (a copy of `LaneFinder._long_lines`).
  4. Points: per type, cells of 0.5 cm; each cell with pixels gives one point (their mean, in
     cm); its tangent is the main axis (PCA) of the same type's pixels in the 3 x 3 cells around
     it, turned so its forward part is >= 0.
  5. Edge sides: `offset = x - guide.lateral(y)` (`guide` None: `x`); LEFT if `offset < 0`, else
     RIGHT; keep only `0.25 W <= |offset| <= W` (in cm). Dashes: keep only `|offset| <= W / 2`.

  `center_estimates`: `n` = the unit normal of the tangent with lateral part >= 0 (points right).
  LEFT: `p + n * road_width_cm / 2`; RIGHT: `p - n * road_width_cm / 2`; DASH:
  `p - n * dash_offset_cm`. Weights `edge_weight` / `dash_weight`.
- [ ] **Step 4:** Run `python -m pytest tests/simple/test_points.py -q`. Expected: PASS.
- [ ] **Step 5: Commit** `feat: stage 1, typed points from both edges and the dashes (#48)`.

### Task 4: Stage 3, the memory

**Files:**
- Create: `driver/simple/memory.py`
- Test: `tests/simple/test_memory.py`

**Interfaces:**
- Consumes: `Path`, `fit_path`, `SimpleParams` (Task 2); `travel_cm_s` (`driver/controller.py`);
  `car_specs.steer_deg`.
- Produces: `move_points(xy, wheel: float, distance_cm: float, params: Params) -> np.ndarray`:
  the same floor points in the car's frame after it drives `distance_cm` (negative = reverse)
  at `wheel`, on an arc around its rear axle (`camera_to_rear_axle_cm` behind the camera) of
  radius `wheelbase_cm / tan(steer)`; straight when the steer is under 0.1 degrees.
- Produces: `class PathMemory(sp: SimpleParams, params: Params)` with
  `advance(cmd: Command, dt: float) -> None` (moves the samples by `travel_cm_s(cmd) * dt`, signed
  by the speed; ages them by the distance's size; drops those older than `memory_cm` or behind
  the rear axle), `carried() -> Tuple[xy, weight, seen]` (`weight = memory_weight * (1 - age /
  memory_cm)`, `seen` all False), `guide() -> Optional[Path]` (`fit_path` of `carried()`),
  `store(path: Path) -> None` (the path's samples between `seen0` and `seen1` with age 0, plus
  the old samples outside that range; nothing new when `seen0` is None), `clear()`, property
  `lost -> bool` (no samples).

- [ ] **Step 1: Write the failing tests** (`tests/simple/test_memory.py`), `P = Params()`:
  - `test_straight_moves_points_back`: wheel 50, 5 cm -> `(1, 20)` becomes `(1, 15)`.
  - `test_reverse_moves_points_forward` (Review Focus 4): wheel 50, -5 cm -> `(1, 15)`.
  - `test_turn_center_stays_put`: wheel 100, a quarter circle of the right radius
    `R = P.wheelbase_cm / tan(radians(P.max_steer_deg))`: the point `(R, -P.camera_to_rear_axle_cm)`
    does not move (abs 1e-6), and `(0, 100)` ends at lateral below -80.
  - `test_left_radius_is_wider`: the same with wheel 0 and `P.max_steer_left_deg`: the point
    `(-R_left, -camera_to_rear_axle_cm)` stays put, and `R_left == approx(15.4, abs=0.2)`.
  - `test_memory_ages_and_forgets`: store a straight path seen from forward 8 to 30; `advance`
    at a speed and dt that drive 10 cm -> samples shifted by 10 cm, weights `memory_weight *
    (1 - 10 / memory_cm)`; after `memory_cm` more -> `lost`.
  - `test_store_keeps_old_samples_outside_the_seen_range`: old samples at forward 8..30, a new
    path seen 8..15 -> samples beyond 15 keep their age.
- [ ] **Step 2:** Run `python -m pytest tests/simple/test_memory.py -q`. Expected: FAIL.
- [ ] **Step 3:** Implement as in the Interfaces block.
- [ ] **Step 4:** Run `python -m pytest tests/simple/test_memory.py -q`. Expected: PASS.
- [ ] **Step 5: Commit** `feat: stage 3, the path memory moved by the car's own commands (#48)`.

### Task 5: Stage 4, control

**Files:**
- Create: `driver/simple/control.py`
- Test: `tests/simple/test_control.py`

**Interfaces:**
- Consumes: `Path`, `SimpleParams`; `steer_to_wheel` (`driver/controller.py`);
  `car_specs.SPEED_TABLE`.
- Produces: `target_point(samples: np.ndarray, lookahead_cm: float) -> Optional[Tuple[float, float]]`
  (the first sample, near to far, at least `lookahead_cm` from the camera; else the farthest;
  None when empty).
- Produces: `pct_for_speed(v_cm_s: float) -> float` (the speed table read backward, from its
  first moving point; 100 above the top).
- Produces: `speed_pct(path: Path, sp: SimpleParams) -> float`:
  `kappa = path.max_abs_curvature(0, sp.preview_cm)`; `v = min(sqrt(lateral_accel_cm_s2 /
  kappa), path.y1 / reach_s)` (no curvature limit when kappa < 1e-6); clamped to
  `[min_speed, max_speed]`.

- [ ] **Step 1: Write the failing tests** (`tests/simple/test_control.py`):
  - `test_target_is_at_lookahead`: samples on `lateral = 0`, forward 6..30 -> target forward
    `approx(12, abs=0.5)`.
  - `test_target_falls_back_to_the_farthest`: samples up to forward 9 -> the forward-9 sample.
  - `test_straight_long_path_is_max_speed`: a straight path to forward 40 -> `max_speed`.
  - `test_tight_curve_is_slow`: a path of curvature 1/11 -> below 40 and at least `min_speed`.
  - `test_short_path_is_slow` (Review Focus 3): a straight path to forward 8 -> equals
    `pct_for_speed(8 / reach_s)`, clamped.
  - `test_pct_for_speed_inverts_the_table`: `pct_for_speed(car_specs.speed_cm_s(45)) ==
    approx(45, abs=0.5)`.
- [ ] **Step 2:** Run `python -m pytest tests/simple/test_control.py -q`. Expected: FAIL.
- [ ] **Step 3:** Implement as in the Interfaces block.
- [ ] **Step 4:** Run `python -m pytest tests/simple/test_control.py -q`. Expected: PASS.
- [ ] **Step 5: Commit** `feat: stage 4, pure pursuit on the path and speed from its curvature (#48)`.

### Task 6: The simple driver

**Files:**
- Create: `driver/road_view.py`, `driver/simple/driver.py`
- Modify: `driver/driver.py` (two optional fields)
- Test: `tests/simple/test_simple_driver.py`

**Interfaces:**
- Consumes: Tasks 1-5.
- Produces: `@dataclass RoadView` with `left: (N, 2)`, `right: (N, 2)` (the path's borders, the
  path plus and minus `road_width_cm / 2` along its normal, near to far, in pixels),
  `seen: (N,) bool` (the sample is between `seen0` and `seen1`), `points: Dict[str, (M, 2)]`
  (keys `"left"`, `"right"`, `"dash"`, pixels), `state: str`.
- Produces: `DriveResult.road: Optional[RoadView] = None` (the input frame's pixels) and
  `DriveResult.road_bev: Optional[RoadView] = None` (BEV pixels).
- Produces: `class SimpleDriver(params: Params, camera: Optional[str] = None, simple: Optional[SimpleParams] = None)`
  with `step(frame, t) -> DriveResult` and `forget_motion(running: Command) -> None` (clears the
  memory and the ladder's history, ends the ladder, takes `running` with speed >= 0 as the last
  command).

Per frame, `step`: resize to 640 x 360 and warp; `memory.advance(last, dt)`; `guide =
memory.guide()`; `find_points`; `center_estimates`; `fit_path` of this frame's estimates
(`seen` True) together with `memory.carried()`; `memory.store(path)`; no path, or a lost memory
-> lost. For control, the path's samples are moved ahead by `move_points(samples, last.wheel,
travel_cm_s(last) * delay_s)`; the drawn path is not moved (it must sit on the image).

The ladder: when the path is lost and `ladder.has_history`, `ladder.start(t, road_side,
back_first=False)` and `memory.clear()`; `road_side` is the sign of the last path's lateral at
its far end (when at least 1 cm), else the side of the last forward wheel, else +1. While the
ladder is active, `seen` for `ladder.frame` is "this frame's points made a path"; in `wait`, a
seen frame ends the ladder (`end()`) and the frame is driven. Forward driving commands go into
`ladder.remember`.

`state`: `"SEEN"` (this frame's points made the path), `"MEMORY"` (only carried samples), the
ladder step in capitals, or `"LOST"`. `confidence` for the old consumers (race statistics,
`replay_stats`): `BOTH_EDGES` when both LEFT and RIGHT points made it into the path,
else `DASHES` when DASH points did, else `ONE_EDGE` when an edge did, else `LOST` (a memory-only
frame is `LOST`: the camera saw nothing). `center_offset` = target lateral / (`bev_width_cm` /
2), None when lost. `lane` = a `LaneEstimate` with the path's BEV center, the confidence, the
offset, the target, `path.max_abs_curvature(0, preview_cm)` and `road_width_cm`.

- [ ] **Step 1: Write the failing tests** (`tests/simple/test_simple_driver.py`); camera frames
  from `tests.synth.render_frame(make_bev(...), birdseye)`, `D = SimpleDriver(Params(), "car")`:
  - `test_straight_road_drives_straight_and_fast`: 10 frames 0.05 s apart -> wheel within 3 of
    50, speed `max_speed`, `result.road.state == "SEEN"`, `confidence == BOTH_EDGES`.
  - `test_curve_steers_toward_it`: a right curve of radius 30 cm -> wheel above 55.
  - `test_memory_carries_a_blank_frame`: 5 road frames, then 1 frame with no lines -> state
    `"MEMORY"`, speed > 0, wheel within 5 of the frame before.
  - `test_lost_long_enough_starts_the_ladder`: road frames, then blank frames until the memory
    is driven past `memory_cm` -> a command with speed < 0 and state `"REWIND"`.
  - `test_black_frame_stops_and_draws_nothing` (Review Focus 5): a fresh driver, a black frame
    -> `Command.stop()`, state `"LOST"`, `road.left` empty.
  - `test_road_view_borders_are_a_road_width_apart`: on the straight road, `road_bev.left` and
    `road_bev.right` at the same row are `road_width_cm * px_per_cm` apart (abs 2 px).
  - `test_forget_motion_clears_the_memory`: after road frames, `forget_motion(Command.stop())`
    then a blank frame -> state `"LOST"`.
- [ ] **Step 2:** Run `python -m pytest tests/simple/test_simple_driver.py -q`. Expected: FAIL.
- [ ] **Step 3:** Implement as above.
- [ ] **Step 4:** Run `python -m pytest tests/simple -q tests/test_driver.py tests/test_overlay.py`. Expected: PASS.
- [ ] **Step 5: Commit** `feat: the simple driver, one path from both edges and the dashes (#48)`.

### Task 7: The visual road on the camera image

**Files:**
- Modify: `driver/overlay.py`, `sim/broadcast.py`
- Test: `tests/test_overlay.py`

**Interfaces:**
- Consumes: `RoadView`, `DriveResult.road`, `DriveResult.road_bev` (Task 6).
- Produces: `draw_road(out: np.ndarray, view: RoadView, scale) -> None` (in place);
  `state_text(result: DriveResult) -> str` (`result.road.state` when there is a road view, else
  `result.confidence.name`). Colors (BGR): `ROAD_SEEN = (80, 200, 80)`,
  `ROAD_MEMORY = (0, 160, 255)`, band opacity 0.35, borders in the same colors at full strength;
  points `LEFT_POINT = (255, 140, 0)`, `RIGHT_POINT = (200, 0, 200)`, `DASH_POINT = (255, 255, 0)`.

`draw_center` draws the road view first (when `result.road` is set), then the center line and
the steering point on top, as today. `draw_debug` does the same on the BEV with `road_bev`.
`draw` and `sim/broadcast._top_texts` show `state_text(result)` where they show the confidence
name today. The band is one filled polygon per run of samples with the same `seen` value (the
left border, then the right border reversed), blended with `cv2.addWeighted`.

- [ ] **Step 1: Write the failing tests** (`tests/test_overlay.py`), on a black 640 x 360 frame
  with a hand-made `RoadView` (left border x = 200, right x = 440, rows 350 to 200):
  - `test_road_band_tints_between_the_borders`: pixel (320, 300) is no longer black and its
    green is its largest channel; pixel (100, 300) stays black.
  - `test_memory_part_has_the_memory_color`: `seen` False for rows above 260 -> pixel (320, 230)
    has red above blue (orange); pixel (320, 320) is green.
  - `test_points_are_drawn_in_their_colors`: a `"dash"` point at (320, 280) -> that pixel is
    `DASH_POINT` (abs 30 per channel).
  - `test_no_road_view_draws_as_before`: `result.road` None -> the output equals today's
    `draw_center` (the existing tests stay green).
  - `test_state_text`: `"MEMORY"` with a road view; `"BOTH_EDGES"` without.
- [ ] **Step 2:** Run `python -m pytest tests/test_overlay.py -q`. Expected: the new tests FAIL.
- [ ] **Step 3:** Implement as above.
- [ ] **Step 4:** Run `python -m pytest tests/test_overlay.py tests/sim/test_broadcast.py -q`. Expected: PASS.
- [ ] **Step 5: Commit** `feat: the simple driver draws the road it believes in on the camera image (#48)`.

### Task 8: Choosing the driver

**Files:**
- Create: `driver/choose.py`
- Modify: `simulate.py`, `benchmark.py`, `drive.py`, `tools/replay_stats.py`, `sim/run.py`,
  `sim/session.py`, `sim/car_session.py`, `sim/race.py`, `sim/scenarios.py`, `sim/benchmark.py`
- Test: `tests/test_choose.py`

**Interfaces:**
- Produces: `DRIVER_NAMES = ("classic", "simple")`;
  `make_driver(name: str, params: Params, camera: Optional[str] = None)` -> `Driver` or
  `SimpleDriver`; `ValueError` naming the choices for any other name.
- Produces: a `driver: str = "classic"` keyword on `Race`, `Session`, `CarSession`,
  `run_scenario`, `run_benchmark` and `replay_stats`, passed down to `make_driver`; `--driver
  {classic,simple}` (default `classic`) on the five command lines (with `python -m sim.run`). The benchmark labels each
  set `"<name> (<driver>)"`.

- [ ] **Step 1: Write the failing tests** (`tests/test_choose.py`):
  - `test_make_driver_by_name`: `classic` -> `Driver`, `simple` -> `SimpleDriver`.
  - `test_unknown_driver_is_an_error`: `make_driver("fast", Params())` raises `ValueError`
    whose text contains `classic` and `simple`.
  - `test_race_uses_the_chosen_driver`: `Race(load_track("real_mat"), driver="simple").driver`
    is a `SimpleDriver`.
  - `test_drive_cli_accepts_driver`: `drive.main(["--video", <a 3-frame synthetic mp4 in
    tmp_path>, "--driver", "simple", "--out-dir", str(tmp_path)])` returns 0 and writes the
    overlay video.
- [ ] **Step 2:** Run `python -m pytest tests/test_choose.py -q`. Expected: FAIL.
- [ ] **Step 3:** Implement as above.
- [ ] **Step 4:** Run `python -m pytest -q`. Expected: all pass (the old count plus the new
  tests), 6 xfailed.
- [ ] **Step 5: Commit** `feat: --driver picks the old or the simple driver (#48)`.

### Task 9: Check on the recordings and the sim, then hand over

No new code unless a check shows a bug. A bug is fixed in the stage it belongs to, with a test
(anti-goal: no per-case rule).

- [ ] **Step 1:** Replays with the visual road, for each recording:
  `python drive.py --driver simple --video output/car_20261215_131111_original.mp4 --out-dir output/simple48 --debug`
  (and `_144231`, `_150044`). Expected: three `_overlay.mp4` with the band on the road.
- [ ] **Step 2:** Shares: `python -m tools.replay_stats --driver simple --video <each original>`,
  next to the classic driver's. Expected: the simple driver's `share_LOST` (frames with nothing
  seen) is no higher than the classic driver's, on each recording.
- [ ] **Step 3:** One sim race on the real mat: `python -m sim.run --track real_mat --driver simple`
  (60 s). Report laps, exits and best lap next to the classic driver's.
- [ ] **Step 4:** Report to the user: the three overlay videos, the numbers, and the open item
  that the speed table was measured at 0xA0: the next real drive with `--record` re-measures it
  at 0xFF. The user drives the real mat; nothing is sent to the car without approval.
