# Steady Road Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** The simple driver's path is steady in the simulator, and its road drawing reads like a calm road.

**Architecture:** The driver measures the road width from frames that show both edges and keeps it
between frames (`driver/simple/width.py`). Each frame it hands stages 1-2 a copy of its params
with that width. A repo tool measures the path against the simulator's true center. Only if
the path still jumps after the width fix, the memory blends a new fit into the carried path
per cm driven. The overlay then draws one calm band, solid or dashed borders and the yellow
center line.

**Tech Stack:** Python 3.13, numpy, OpenCV, pytest.

**Spec:** `docs/superpowers/specs/2026-12-15-steady-road-design.md`

## Global Constraints

- No smoothing of the drawing alone: the picture shows the path the driver uses.
- No lower speeds to get stability.
- No per-case rules.
- The yellow center line stays as it is. There is no second center line. The red steering point stays.
- The classic driver does not change.
- Never run `simulate.py --car`. At most 4 simulator processes at once.

## Review Focus

1. A road wider than the gate allows at the start (the side gate uses the current width; a
   26 cm road with a 12 cm start width): the driver should still learn the width, or report
   that it can't. Task 1 test: `test_width_learned_on_a_wide_road`.
2. One edge only, for the whole drive (the width is never measured): the start width
   stays. Task 1 test: `test_width_stays_without_both_edges`.
3. A false pair (a neighbor road's edge, or a line outside the road) gives a silly width: it
   is bounded to [width_min_cm, width_max_cm], and one frame moves the width only by
   width_gain. Task 1 test: `test_a_wild_width_is_bounded_and_damped`.
4. The car stopped (no distance driven) while the blend is on (Task 3): the path must
   still update. Task 3 test: `test_blend_updates_when_stopped`.
5. Memory-only frames in the drawing: dashed borders, the same band color, no blinking.
   Task 4 test: `test_memory_border_is_dashed`.

---

### Task 1: The driver measures the road width

**Files:**
- Create: `driver/simple/width.py`
- Modify: `driver/simple/params.py`, `driver/simple/driver.py`
- Test: `tests/simple/test_width.py`, `tests/simple/test_simple_driver.py`

**Interfaces:**
- Consumes: `Points(xy, kind, tangent)`, `LEFT`, `RIGHT` from `driver/simple/points.py`.
- Produces:
  - `measure_width(points: Points, sp: SimpleParams) -> Optional[float]`: the width in cm.
    It is None without both edges over an overlap of at least `width_min_overlap_cm` forward.
  - `class RoadWidth(sp)` with `value: float` (it starts at `sp.road_width_cm`),
    `update(measured: Optional[float]) -> None` and `reset() -> None`.
  - `SimpleParams` gains `width_min_cm = 8.0`, `width_max_cm = 28.0`, `width_gain = 0.2`
    and `width_min_overlap_cm = 4.0`. `road_width_cm` becomes the start width.
  - `SimpleDriver.width: RoadWidth`. Each frame it gets `sp_now = dataclasses.replace(self.sp, road_width_cm=self.width.value)`,
    which goes to `find_points`, `center_estimates`, `_views` and the `LaneEstimate` width.

- [ ] **Step 1: Write the failing tests** in `tests/simple/test_width.py`
  - `test_two_straight_edges_give_their_distance`: LEFT points at x=-8 and RIGHT points at
    x=+8, y 5..30 every 0.5 cm, tangents (0, 1). `measure_width(...) == approx(16.0, abs=0.1)`.
  - `test_slanted_edges_give_the_perpendicular_width`: the same lines rotated 20° about
    (0, 0), tangents rotated too. Expect `approx(16.0, abs=0.3)`.
  - `test_one_edge_gives_none`: LEFT only gives None. Two edges whose forward ranges
    overlap by 2 cm also give None.
  - `test_road_width_moves_by_the_gain`: `RoadWidth(SimpleParams())`, then `update(16.0)`,
    gives `value == approx(12 + 0.2 * 4)`. `update(None)` leaves it unchanged.
  - `test_a_wild_width_is_bounded_and_damped`: from 12, `update(80.0)` gives
    `value == approx(12 + 0.2 * (28 - 12))`.
- [ ] **Step 2: Run** `python -m pytest tests/simple/test_width.py -q`. Expected: FAIL (no module).
- [ ] **Step 3: Implement** `driver/simple/width.py`.
  - Fit `lateral = f(forward)` per edge, degree 2 when its span is at least `curve_min_span_cm`, else 1.
  - Over the overlap, sample every 0.5 cm:
    `(right(y) - left(y)) / sqrt(1 + slope_mid(y)^2)`, where `slope_mid` is the mean of the two slopes.
  - Return the median, clipped to `[width_min_cm, width_max_cm]`.
  - `update` moves `value` by `width_gain * (clip(measured) - value)`.
- [ ] **Step 4: Run** the same tests. Expected: PASS.
- [ ] **Step 5: Write the failing driver tests** in `tests/simple/test_simple_driver.py`
  - `test_width_learned_from_both_edges`: drive 30 frames of `frame(width_cm=16.0, dashes=False)`.
    Expect `d.width.value == approx(16.0, abs=1.0)`.
  - `test_a_learned_width_centers_one_edge`: after the frames above, step
    `frame(width_cm=16.0, edges=("left",), dashes=False)`. Expect
    `abs(d._last_path.lateral(12.0)) <= 1.0`. With the fixed 12 cm it is about -2.
  - `test_width_stays_without_both_edges`: 30 frames with the left edge only. Expect
    `d.width.value == SP.road_width_cm`.
  - `test_width_learned_on_a_wide_road`: 60 frames of `frame(width_cm=22.0, dashes=False)`.
    Expect `d.width.value == approx(22.0, abs=1.5)`. If the side gate blocks the far edge at
    the 12 cm start, the gate uses `max(width.value, ...)` per the ruling; ledger it.
  - `forget_motion` keeps the width: the road did not change.
- [ ] **Step 6: Run** `python -m pytest tests/simple -q`. Expected: the new tests FAIL.
- [ ] **Step 7: Wire it in `SimpleDriver.step`.** After `find_points`, call `self.width.update(measure_width(points, sp_now))`.
  This frame's estimates use `sp_now`. The new width counts from the next frame, so a
  frame never fits with a width measured from itself.
- [ ] **Step 8: Run** `python -m pytest tests/simple tests/test_choose.py tests/test_overlay.py -q`. Expected: PASS.
- [ ] **Step 9: Commit**: `feat: the simple driver measures the road width from both edges and keeps it (#48)`.

### Task 2: A tool that measures the path against the true road

**Files:**
- Create: `tools/steady_road.py`
- Test: `tests/test_steady_road.py`

**Interfaces:**
- Produces: `measure(track: str, frames: int, sim_overrides: dict, simple_overrides: dict) -> Dict[str, float]`,
  with these keys:
  - `err12_median`, `err12_p90`, `err25_median`, `err25_p90`: |path lateral - true center lateral|, in cm.
  - `jump12_share`, `jump25_share`: the share of frames whose error changes by more than 0.5 cm.
  - A CLI, `python tools/steady_road.py --track board:7 --frames 400`, prints these.

How it works:
- A perfect controller drives the car: pure pursuit to the true center 20 cm ahead, speed 45 %.
- The video and command delays are 0, so each frame is drawn from the pose the car has when it steps.
- The simple driver only watches, and `ran(cmd)` is fed the controller's command.
- The true center at forward f is the first track sample, beyond 10 cm of arc behind the car,
  whose forward distance from the camera reaches f. That keeps hairpins from matching the far branch.
- The code goes from the scratch `truth.py` into the repo as is, with the fix above.

- [ ] **Step 1: Failing test** `test_measure_on_a_straight_oval_is_small`: `measure("oval", 60, {}, {})`.
  All keys are present, and `err12_median < 1.5`.
- [ ] **Step 2: Run** it. Expected: FAIL (no module).
- [ ] **Step 3: Implement** `tools/steady_road.py`.
- [ ] **Step 4: Run** it. Expected: PASS.
- [ ] **Step 5: Measure** board:7 and random:7 at 400 frames: the base `2fb84dc` (by checkout into the
  scratchpad) and HEAD. Write both into the ledger.
- [ ] **Step 6: Commit**: `feat: tools/steady_road.py measures the simple driver's path against the true road (#48)`.

### Task 3: Steadiness per cm driven (only if needed)

Run it only if the Task 2 numbers at HEAD show `jump12_share > 0.10` on board:7 or random:7.
Otherwise ledger `Task 3: skipped — <numbers>`, and go to Task 4.

**Files:**
- Modify: `driver/simple/memory.py`, `driver/simple/params.py`, `driver/simple/driver.py`
- Test: `tests/simple/test_memory.py`

**Interfaces:**
- `SimpleParams` gains `settle_cm = 3.0` and `settle_min = 0.2`.
- `PathMemory.store(path, step_cm: float = 0.0)`: where carried samples exist, the stored
  lateral is `old + g * (new - old)`, with `g = max(settle_min, 1 - exp(-step_cm / settle_cm))`.
  Where none exist, it is `new`.
- The driver then refits from the stored samples plus this frame's estimates:
  `path = memory.steady_path()`, a fit of the stored samples with `seen0`/`seen1` of the
  frame's path. That is the path it steers by and draws.

- [ ] **Step 1: Failing tests**
  - `test_blend_moves_part_way`: carried at x=0, new at x=2, `step_cm=1`. Expect the stored
    x `approx(2 * (1 - exp(-1/3)), abs=0.05)`.
  - `test_blend_updates_when_stopped`: `step_cm=0`. Expect `approx(2 * 0.2)`.
  - `test_no_memory_takes_the_new_path`.
- [ ] **Step 2: Run** them. Expected: FAIL.
- [ ] **Step 3: Implement.** `step_cm` is the distance from `memory.advance` this frame. `advance` returns it.
- [ ] **Step 4: Run** `python -m pytest tests/simple -q`. Expected: PASS. The turn tests must
  still pass: a fresh frame has no memory, so it takes the new path.
- [ ] **Step 5: Measure** with `tools/steady_road.py`, the same as in Task 2, and ledger it. Keep the
  change only if `jump12_share` drops and `err12_median` does not grow by more than 0.3 cm.
  Otherwise revert and ledger a ruling.
- [ ] **Step 6: Commit**: `feat: the simple driver's path changes at most so much per cm driven (#48)`.

### Task 4: The road drawing

**Files:**
- Modify: `driver/overlay.py`
- Test: `tests/test_overlay.py`

**Interfaces:**
- `draw_road(out, view, scale=1.0, points=True)`. `draw_center` calls it with `points=False`.
  `draw_debug` keeps the points.
- Constants:
  - `ROAD = (200, 160, 90)` (BGR, a calm blue). It replaces `ROAD_SEEN` and `ROAD_MEMORY` as the band color.
  - `ROAD_ALPHA_NEAR = 0.35` and `ROAD_ALPHA_FAR = 0.08`. The band fades linearly from near
    to far, over at most 8 slices.
  - `BORDER = (255, 255, 255)`.
  - `DASH_PX = (10, 8)` (on, off) times `h / 360`.

- [ ] **Step 1: Failing tests** (replace `test_memory_part_has_the_memory_color` and update
  `test_points_are_drawn_in_their_colors` to use `draw_debug` or `draw_road(..., points=True)`):
  - `test_band_has_one_color_seen_or_memory`: a seen view and a memory view give the same
    tint at the same pixel, within 10.
  - `test_band_fades_toward_the_far_end`: the tint's distance from the frame is larger near
    than far.
  - `test_seen_border_is_solid`: along the left border's pixels, the share that is near
    `BORDER` is above 0.9.
  - `test_memory_border_is_dashed`: the same share on a memory view is between 0.3 and 0.8.
  - `test_draw_center_has_no_line_points`: no pixel near `DASH_POINT` in `draw_center`.
  - `test_yellow_center_line_stays`: `draw_center` with a road and a center still has
    yellow pixels on the center line.
- [ ] **Step 2: Run** `python -m pytest tests/test_overlay.py -q`. Expected: the new tests FAIL.
- [ ] **Step 3: Implement.** The dashes go along the border's arc length.
- [ ] **Step 4: Run** `python -m pytest tests/test_overlay.py tests/sim/test_broadcast.py tests/simple -q`. Expected: PASS.
- [ ] **Step 5: Make one image** for the user. Draw a sim frame from board:7 with
  `--driver simple` into the scratchpad, and check it by eye: a calm band, white borders,
  the yellow center line and the red dot.
- [ ] **Step 6: Commit**: `feat: the simple driver's road drawn as one calm band with solid or dashed borders (#48)`.

## Closing checks

- Full suite: `python -m pytest -q`. Expected: all pass, 6 xfailed.
- `tools/steady_road.py` on board:7 and random:7. Before and after go in the final message.
- Sim races, marshal, 60 s, on board:2000 and board:2001: laps and exits, against 1/9 and 3/4.
