# Tight Turns Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** The default driver drives the dark mat, the white board and the A0 oval in the simulator without leaving the track, and is not worse on the real videos.

**Architecture:** Two changes in `driver/lane.py` (one-edge center along the edge normal; target at a fixed distance on the center curve), one in `driver/controller.py` (turn memory), new parameters and lower turn speeds in `driver/params.py`. The simulator's closed-loop tests are the acceptance test.

**Tech Stack:** Python 3.13, numpy, opencv, pytest.

**Spec:** [docs/superpowers/specs/2026-12-06-tight-turns-design.md](../specs/2026-12-06-tight-turns-design.md) (issue #6)

## Global Constraints

- Branch `6-tight-turns`; commit at the end of each task; messages end with `Refs #6`.
- `center_offset` keeps its meaning (lateral center at the look-ahead row); `LaneEstimate` field order stays `(center_bev, confidence, center_offset, target_cm, curvature, road_width_cm)`.
- New `Params` fields and starting values: `turn_commit_wheel=15.0`, `turn_commit_drop=12.0`, `turn_commit_s=0.6`, `turn_commit_ramp=3.0`, `turn_commit_speed=20.0`. New default speeds: `speed_table=[[0.0, 70.0], [0.02, 45.0], [0.06, 20.0]]`, `cap_one_edge=15.0`, `cap_dashes=25.0`.
- Real-video check: `python drive.py --video <each of the 4 FPV videos>`; vs the README table, `LOST` share not higher and `BOTH_EDGES`+`DASHES` share not lower, by more than 3 points.
- The simulator is not changed to make a test pass.

## Review Focus

- An S-bend (tight right straight into tight left) with both edges seen → the turn memory must not start; the driver follows the new direction at once (Task 3).
- A one-edge row whose edge has fewer than 3 points in the frame → center falls back to the sideways offset, no exception (Task 1).
- A center curve that never reaches the look-ahead distance → the target is the farthest point, never an extrapolated one (Task 2).
- Turn memory that never sees the lane agree again → it ends after `turn_commit_s` and normal steering (or memory mode, if lost) takes over; the car does not spin forever (Task 3).
- A params JSON with the new keys set to 0 or negative → clear error (Task 3).

---

### Task 1: One-edge center along the edge's normal

**Files:** Modify `driver/lane.py` (`_Row` gets `cy: Optional[float] = None`; after `_bridge_dash_gaps`, recompute one-edge centers; `pts` uses `cy` when set). Test: `tests/test_lane_turns.py`.

**Interfaces:** Produces `LaneFinder._normal_centers(rows, W)` (private). No public change.

- [ ] **Step 1: Write the failing tests**

```python
import math, numpy as np, pytest
from driver.params import Params
from driver.lane import LaneFinder, Confidence
from tests.synth import make_bev

P = Params()
PPC = 4.0

def right_turn(R):                 # center curving right, starting 8 cm ahead
    return lambda f: R - math.sqrt(max(R * R - (f - 8) ** 2, 0.0))

def finder_with_width(w_cm=30.0):
    lf = LaneFinder(P, PPC, P.bev_near_cm)
    lf.width_px = w_cm * PPC
    return lf

def find(lf, img, times=3):
    valid = np.ones(img.shape[:2], bool)
    for _ in range(times):
        est = lf.find(img, valid)
    return est

def test_outer_edge_only_gives_a_center_on_the_true_curve():
    R = 30.0
    est = find(finder_with_width(), make_bev(P, style="white", center_cm=right_turn(R), edges=("left",), dashes=False))
    assert est.confidence == Confidence.ONE_EDGE
    x, f = est.target_cm
    assert math.hypot(x - R, f - 8) == pytest.approx(R, abs=1.5)     # on the center circle

def test_straight_one_edge_is_unchanged():
    est = find(finder_with_width(), make_bev(P, style="white", edges=("left",), dashes=False))
    assert est.center_offset == pytest.approx(0.0, abs=0.04)
```

- [ ] **Step 2: Run** `python -m pytest tests/test_lane_turns.py -q` — Expected: the first test FAILS (center off the circle), the second passes.
- [ ] **Step 3: Implement.** For each side, the edge points of this frame `(row, x)`; for each one-edge row of that side with ≥ 3 edge points, fit a line through the nearest 5 (by row) and move the edge point by `W/2` along the normal into the road (left edge → right normal, right edge → left normal), setting `center` and `cy`. Fewer than 3 points → keep the sideways center.
- [ ] **Step 4: Run** `python -m pytest tests/test_lane_turns.py tests/test_lane.py tests/test_lane_temporal.py tests/test_real_frames.py -q` — Expected: all pass.
- [ ] **Step 5: Commit** `feat(driver): one-edge center along the edge normal`.

---

### Task 2: Target at a distance on the center curve

**Files:** Modify `driver/lane.py` (`_estimate`). Test: `tests/test_lane_turns.py`.

- [ ] **Step 1: Add the failing test**

```python
def test_target_is_at_the_lookahead_distance_on_the_curve():
    R = 30.0
    est = find(finder_with_width(), make_bev(P, style="white", center_cm=right_turn(R), edges=("left",), dashes=False))
    assert math.hypot(*est.target_cm) == pytest.approx(P.steer_lookahead_cm, abs=1.0)

def test_short_curve_targets_its_farthest_point():
    est = find(finder_with_width(), make_bev(P, style="white", edges=("left", "right"), edge_until_cm=20.0, dashes=False))
    assert est.target_cm is not None and math.hypot(*est.target_cm) <= 21.0
```

- [ ] **Step 2: Run** — Expected: the first new test FAILS.
- [ ] **Step 3: Implement** per the spec: sample the fitted curve every row from the nearest data row to the farthest; first sample with distance from the camera ground point ≥ `steer_lookahead_cm`, else the farthest sample.
- [ ] **Step 4: Run** `python -m pytest tests/test_lane_turns.py tests/test_lane.py tests/test_lane_temporal.py tests/test_driver.py tests/test_real_frames.py -q` — Expected: all pass.
- [ ] **Step 5: Commit** `feat(driver): pure pursuit target at the look-ahead distance`.

---

### Task 3: Turn memory and new parameters

**Files:** Modify `driver/params.py` (new fields, `_POSITIVE` gets `turn_commit_drop`, `turn_commit_s`, `turn_commit_speed`; `turn_commit_wheel` and `turn_commit_ramp` must be ≥ 0), `driver/controller.py`. Test: `tests/test_turn_memory.py`, `tests/test_params.py`.

**Interfaces:** `Controller.in_turn_memory -> bool` (property).

- [ ] **Step 1: Write the failing tests**

```python
import numpy as np, pytest
from driver.params import Params, load_params
from driver.lane import LaneEstimate, Confidence
from driver.controller import Controller

P = Params()

def lane(x, f, conf=Confidence.ONE_EDGE):
    if conf == Confidence.LOST:
        return LaneEstimate(np.zeros((0, 2)), conf, None, None, 0.0, 30.0)
    return LaneEstimate(np.zeros((5, 2)), conf, x / 40, (x, f), 0.05, 30.0)

def into_turn(c, n=10):
    out = None
    for i in range(n):
        out = c.step(lane(15.0, 15.0), i * 0.04)
    return out, n * 0.04

def test_sudden_straight_in_a_tight_turn_keeps_turning_slowly():
    c = Controller(P)
    turn, t = into_turn(c)
    assert turn.wheel > 75
    cmd = c.step(lane(1.0, 25.0), t)
    assert c.in_turn_memory and cmd.wheel >= turn.wheel and cmd.speed <= P.turn_commit_speed

def test_both_edges_are_believed_at_once():
    c = Controller(P)
    turn, t = into_turn(c)
    cmd = c.step(lane(-10.0, 20.0, Confidence.BOTH_EDGES), t)
    assert not c.in_turn_memory and cmd.wheel < 50

def test_memory_ends_after_its_time():
    c = Controller(P)
    _, t = into_turn(c)
    for i in range(int(P.turn_commit_s / 0.04) + 2):
        cmd = c.step(lane(1.0, 25.0), t + i * 0.04)
    assert not c.in_turn_memory and cmd.wheel < 60

def test_memory_ends_when_the_lane_agrees_again():
    c = Controller(P)
    _, t = into_turn(c)
    c.step(lane(1.0, 25.0), t)
    for i in range(1, P.recover_frames + 1):
        c.step(lane(15.0, 15.0), t + i * 0.04)
    assert not c.in_turn_memory

def test_lost_in_a_tight_turn_keeps_turning():
    c = Controller(P)
    turn, t = into_turn(c)
    cmd = c.step(lane(0, 0, Confidence.LOST), t)
    assert cmd.wheel >= turn.wheel and 0 < cmd.speed <= P.turn_commit_speed

@pytest.mark.parametrize("key", ["turn_commit_s", "turn_commit_speed", "turn_commit_drop"])
def test_new_params_must_be_positive(tmp_path, key):
    (tmp_path / "p.json").write_text('{"%s": 0}' % key)
    with pytest.raises(ValueError, match=key):
        load_params(tmp_path / "p.json")
```

- [ ] **Step 2: Run** `python -m pytest tests/test_turn_memory.py -q` — Expected: FAIL (`turn_commit_speed` / `in_turn_memory` missing).
- [ ] **Step 3: Implement** per the spec (start, ramp toward full lock in the turn's direction, speed cap, the three ways to end; `LOST` during a tight turn uses the turn memory first, then the existing memory mode).
- [ ] **Step 4: Run** `python -m pytest tests/test_turn_memory.py tests/test_controller.py tests/test_params.py -q` — Expected: all pass.
- [ ] **Step 5: Commit** `feat(driver): turn memory for hairpins whose exit is out of view`.

---

### Task 4: Turn speeds, closed loop, real videos, docs

**Files:** Modify `driver/params.py` (new default speeds), `tests/test_controller.py` (speed-table expectations), `tests/sim/test_closed_loop.py` (remove `xfail`), `README.md` (results table, "Current limit" paragraph), `docs/superpowers/specs/2026-12-04-lane-following-design.md` (example speeds line).

- [ ] **Step 1:** Change the speed defaults; update `test_speed_table_matches_spec_examples` to the new values (0 → 70, 0.06 → 20, 1.0 → 20). Remove the three `xfail` marks.
- [ ] **Step 2: Run** `python -m pytest tests/sim/test_closed_loop.py -q` — Expected: 4 passed. If not: diagnose with the race trace (target vs true centerline, as in the spike), and adjust only the spec's starting values (Task 3 parameters, speeds); never the simulator. Ledger every change.
- [ ] **Step 3: Real videos.** Run `drive.py` on the four FPV videos in `C:\Users\Bnaya\Downloads` and compare the shares with the README table under the Global Constraints rule. Update the table (and its date) with the new numbers.
- [ ] **Step 4: Docs.** README: replace "Current limit: tight turns" with the result (laps and best lap on `dark_mat`, `white_board`, `oval`, `wide_oval` from `python -m sim.run`), keep the camera-height caveat.
- [ ] **Step 5: Run** `python -m pytest -q` — Expected: all pass, no xfail.
- [ ] **Step 6: Commit** `feat(driver): drive hairpins; lower default turn speeds`.
