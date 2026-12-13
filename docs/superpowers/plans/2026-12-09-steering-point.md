# Steering Point Dot Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** draw a dot at the driver's steering point on the camera picture, in the broadcast window and in the overlay videos.

**Architecture:** `Driver.step` converts `LaneEstimate.target_cm` to frame pixels the same way it converts the lane center, and stores the result in `DriveResult.target_image`. `overlay.draw_center` draws the dot after the yellow line.

**Tech Stack:** Python 3, NumPy, OpenCV, pytest.

**Spec:** [docs/superpowers/specs/2026-12-09-steering-point-design.md](../specs/2026-12-09-steering-point-design.md)

## Global Constraints

- `DriveResult.target_image` is added as the last field, with the default `None`, so the existing positional constructors (in the tests) keep working.
- The dot is a red disc (BGR `(58, 54, 216)`, the window's curb red) inside a white ring. Its radius is `max(3, round(h / 70))` and the ring is `max(1, round(h / 240))` wide, where h is the frame height.
- Commits end with `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.

## Review Focus

1. Frames of other sizes (848x478, 1920x1080, 360x640): the dot is scaled like the center line. Test in Task 1.
2. A steering point outside the frame (a very short or sideways lane): no dot, no crash. Test in Task 1.
3. A lost lane: no dot. Test in Task 1.

---

### Task 1: The steering point in the picture, and the dot

**Files:**
- modify `driver/driver.py` and `driver/overlay.py`;
- test in `tests/test_driver.py` and `tests/test_overlay.py`.

**Interfaces:**
- **Produces:** `DriveResult.target_image: Optional[Tuple[float, float]] = None`, the steering point in the input frame's pixels.
- **Used by:** `draw_center(frame, result)` draws the dot when it is not None.

- [ ] Write the failing tests:
  - `test_target_image_lies_on_the_center_line` (`tests/test_driver.py`). It runs on a straight frame and on the right-curve frame, at 640x360 and 1920x1080. Check that `r.target_image` is not None, that it is inside the frame, and that its distance to the nearest point of `r.center_image` is below 1.5 % of the frame width.
  - `test_no_target_image_when_the_lane_is_lost` (`tests/test_driver.py`). On a black frame, `r.confidence == Confidence.LOST` and `r.target_image is None`.
  - `test_draw_center_draws_the_steering_dot` (`tests/test_overlay.py`). For `result()` with `target_image=(330.0, 250.0)`, check that the pixel at (250, 330) is near BGR `(58, 54, 216)` and that some pixels within 12 px are near white.
  - `test_no_dot_without_a_target` (`tests/test_overlay.py`). With `target_image=None`, the output has no red pixels.
- [ ] Run `python -m pytest tests/test_driver.py tests/test_overlay.py -q`. Expected: the new tests FAIL (no `target_image`).
- [ ] Implement it:
  - In `Driver.step`, when `lane.target_cm` is not None, find the BEV pixel: column `width_px / 2 + lateral * px_per_cm`, and row `forward_cm_to_row(forward)`.
  - Then apply `bev_to_image`, scale it to the frame size, and keep it only if it is inside the frame.
  - In `draw_center`, after the line, draw `cv2.circle` twice: the white ring first, then the red disc.
- [ ] Run `python -m pytest -q`. Expected: all pass.
- [ ] Commit — `feat: a dot at the driver's steering point`
