# Corner Turn Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** The driver finds a sharp 90 degree corner ahead and turns at full lock at the distance that puts the car on the road after it; the real car's top speed is capped.

**Architecture:** The lane finder casts rays straight ahead across the lane on the edge-line pixels, fits the line they hit, and reports its distance and the side the road goes on (`LaneEstimate.corner_cm`, `corner_side`). The controller holds a full-lock turn from `corner_turn_cm` until a straight lane with no corner line is seen; `speed_max` caps every command.

**Tech Stack:** Python 3, numpy, OpenCV, pytest.

**Spec:** `docs/superpowers/specs/2026-12-13-corner-turn-design.md`

## Global Constraints

- Parameters (`driver/params.py`), all off or neutral by default: `corner` False, `corner_max_cm` 40.0, `corner_max_angle_deg` 35.0, `corner_turn_cm` 14.0, `corner_speed` 30.0, `corner_done_deg` 25.0, `corner_min_s` 1.0, `corner_max_s` 8.0, `speed_max` 100.0 (all positive).
- Rays: 9 across the lane (lane center at the steering point +-0.4 road widths), on the edge-line pixels (`edge_px`), from the bottom of the view up to `corner_max_cm`; a corner line has >= 6 hits on a refit line (hits within 1.5 cm) at most `corner_max_angle_deg` from across; side rays 0.6 - 1.2 road widths out, 7 per side: >= 60 % on the line on one side and <= 30 % on the other.
- `params/real_speeds.json`: `corner` true, `speed_max` 35.

## Review Focus

- A straight road whose sheet ends ahead (a line across, no side): no corner, no turn.
- A corner line seen in one frame and not the next while turning: the turn goes on (it ends only on a straight lane with no corner line).
- The turn's start frame: the push check and the turn memory do not fire on the turn's own heading change.
- `speed_max` also caps the ladder's and the turn memory's commands? Only normal driving and the corner turn (the ladder's speeds are already low); noted, not changed.
- A corner on the right gives side +1 (mirror of the left).

---

### Task 1: Find the corner (lane finder)

**Files:** Modify `driver/lane.py`, `driver/params.py`. Test `tests/test_corner.py`.

**Interfaces:** Produces `LaneEstimate.corner_cm: Optional[float] = None`, `LaneEstimate.corner_side: int = 0`; `LaneFinder._corner(edge_px, valid, c0: float, W: float) -> Tuple[Optional[float], int]`.

- [ ] Step 1: tests on drawn views (white style, road 30 cm, the line across 50 cm ahead, `corner_max_cm` 80 for the traced scale): `test_left_corner_is_found` (side -1, distance 50 +- 2 cm), `test_right_corner_is_found` (+1), `test_straight_road_has_no_corner`, `test_line_across_with_road_both_ways_has_no_side` (a T), `test_switch_off_finds_nothing`.
- [ ] Step 2: run, expect failures (unknown parameter).
- [ ] Step 3: implement `_corner` and fill the two fields in `find` when `corner` is on.
- [ ] Step 4: run, expect 5 passed; run `tests/test_lane*.py`, expect all passed.
- [ ] Step 5: replay `output/car_20261213_214638` frames 150 - 200: the corner appears at 198 - 200 at 13 - 15 cm, side -1, none on the straight before.
- [ ] Step 6: commit `feat: find a sharp corner ahead: the line across the road and the side the road goes on (#40)`.

### Task 2: Turn at the corner (controller)

**Files:** Modify `driver/controller.py`. Test `tests/test_corner.py`.

**Interfaces:** Consumes `corner_cm`, `corner_side` (Task 1). Produces `Controller.in_corner: bool`.

- [ ] Step 1: tests: `test_far_corner_does_not_turn_yet`, `test_corner_at_the_distance_turns_full_lock_to_its_side` (wheel 0 for a left corner, speed <= `corner_speed`), `test_turn_holds_through_lost_frames`, `test_turn_ends_on_a_straight_lane_after_min_time` (not before `corner_min_s`), `test_turn_ends_after_max_time`, `test_speed_max_caps_driving`, `test_switch_off_ignores_corners`.
- [ ] Step 2: run, expect failures.
- [ ] Step 3: implement: corner state in `Controller`, checked first in `_drive`; the push check skips while in a corner; `speed_max` in the normal speed.
- [ ] Step 4: run `tests/test_corner.py tests/test_controller.py tests/test_turn_memory.py`, expect all passed.
- [ ] Step 5: commit `feat: turn at full lock at a sharp corner; speed_max (#40)`.

### Task 3: Real settings and the whole suite

- [ ] Step 1: `params/real_speeds.json`: `corner` true, `speed_max` 35; load check.
- [ ] Step 2: replay the recording with the settings: the full-lock left turn starts at frame 198 - 200.
- [ ] Step 3: full suite, expect all passed.
- [ ] Step 4: commit `feat: params/real_speeds.json: corner turns, top speed 35 (#40)`.
