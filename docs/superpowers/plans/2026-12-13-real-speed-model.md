# Real Speed Model Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** The simulated car and the driver turn a speed command into cm/s with the speed table measured on the real car, and the simulated car answers the speed command late, like the real one.

**Architecture:** One table in `core/car_specs.py` read by a function `speed_cm_s(pct)`; the simulator's car (`sim/car.py`) and the driver's distance estimates (`driver/controller.py`) both call it. The simulated car gets a speed-only delay and slower speed-up and slow-down. A small tool measures the table from a recording.

**Tech Stack:** Python 3, numpy, OpenCV, pytest.

**Spec:** `docs/superpowers/specs/2026-12-13-real-speed-model-design.md`

## Global Constraints

- `SPEED_TABLE` = `(0, 0), (18, 0), (22, 1.8), (30, 3.0), (40, 12.0), (50, 20.0), (60, 25.0), (100, 50.0)`; the 100 % point is commented as a guess.
- `speed_cm_s(pct)`: straight lines between the table's points; negative pct uses the table by size with the sign kept; above 100 is 100.
- `MAX_SPEED_CM_S = speed_cm_s(100)`.
- Simulator: `speed_delay_s = 0.5` (speed only, not the steering), `speed_tau_up_s = 0.8`, `speed_tau_down_s = 0.4`; `max_speed_cm_s` stays as the camera-blur scale, default `speed_cm_s(100)`.
- Tests that assume the old straight line are updated to the new model (longer times, not weaker checks); a test is changed only with a ledgered ruling.
- Repo text in English, little mention of the course.

## Review Focus

- A speed command that changes every frame: the delayed speed is the command from 0.5 s before, not an average.
- The first 0.5 s of a race: no earlier command exists; the car stands (speed 0).
- Reverse (manual and the driver backing up): limited by `reverse_max_pct`, then the table by size.
- `speed_delay_s = 0` gives exactly the old timing (the race's frame delays stay whole frames).
- The tool on a recording where the car is lifted (no dashes): those frames give no reading, not a jump.

---

### Task 1: The speed table

**Files:**
- Modify: `core/car_specs.py`
- Test: `tests/test_car_specs_speed.py`

**Interfaces:**
- Produces: `SPEED_TABLE: Tuple[Tuple[float, float], ...]`, `speed_cm_s(pct: float) -> float`, `MAX_SPEED_CM_S: float`.

- [ ] **Step 1: Write the failing tests**

```python
def test_table_points_are_kept(): assert speed_cm_s(30) == 3.0 and speed_cm_s(50) == 20.0
def test_dead_zone(): assert speed_cm_s(10) == 0.0 and speed_cm_s(18) == 0.0
def test_straight_lines_between_points(): assert speed_cm_s(35) == pytest.approx(7.5)
def test_reverse_keeps_the_sign(): assert speed_cm_s(-30) == -3.0
def test_above_100_is_100(): assert speed_cm_s(150) == speed_cm_s(100) == MAX_SPEED_CM_S == 50.0
```

- [ ] **Step 2: Run them, expect ImportError** — `pytest tests/test_car_specs_speed.py -q`
- [ ] **Step 3: Implement** with `numpy.interp` over the table (pct clipped to 0..100, sign restored).
- [ ] **Step 4: Run, expect 5 passed.**
- [ ] **Step 5: Commit** `feat: measured speed table: speed_cm_s(pct) (#40)`

### Task 2: The simulated car

**Files:**
- Modify: `sim/car.py`, `sim/params.py`
- Test: `tests/sim/test_car.py`, `tests/sim/test_sim_params.py`

**Interfaces:**
- Consumes: `speed_cm_s` (Task 1).
- Produces: `SimParams.speed_delay_s: float = 0.5` (non-negative); `Car` uses the command speed from `speed_delay_s` before.

- [ ] **Step 1: Write the failing tests** (in `tests/sim/test_car.py`)
  - `test_speed_follows_the_table`: speed 40 for 10 s with no delay and no noise -> `state.speed == approx(12.0, rel=0.02)`.
  - `test_below_the_dead_zone_the_car_stands`: speed 15 for 3 s -> `state.x == 0`.
  - `test_speed_command_arrives_late`: `speed_delay_s=0.5`, speed 60 from t = 0: speed is 0 at 0.48 s and above 0 at 0.6 s.
  - `test_steering_does_not_wait`: with `speed_delay_s=0.5`, wheel 100 for one frame -> `steer_deg` as with no delay.
  - `test_the_car_rolls_on_after_a_stop`: speed 60 for 5 s then 0: the car still moves 0.4 s after the stop.
  - `test_speed_delay_must_not_be_negative` (in `test_sim_params.py`).
- [ ] **Step 2: Run, expect failures** (the new field is missing).
- [ ] **Step 3: Implement**: `Car` keeps its own clock and a deque of `(time, pct)`; the applied pct is the newest entry at least `speed_delay_s` old (0 before any); target speed `speed_cm_s(pct) * noise`; the taus and `max_speed_cm_s` defaults as in the constraints; `speed_delay_s` in the non-negative check.
- [ ] **Step 4: Update the old car tests** to the new model: the ones that check a time constant or reverse speed use `speed_delay_s=0` and `speed_cm_s(...)`, `speed_tau_up_s`/`speed_tau_down_s` from `SimParams()`.
- [ ] **Step 5: Run `pytest tests/sim/test_car.py tests/sim/test_sim_params.py tests/sim/test_race.py -q`, expect all passed.**
- [ ] **Step 6: Commit** `feat: simulated car: measured speed table, late speed command, slower speed changes (#40)`

### Task 3: The driver's distances

**Files:**
- Modify: `driver/controller.py` (the four `speed / 100 * MAX_SPEED_CM_S`)
- Test: `tests/test_pursuit_lookahead.py`, `tests/test_controller.py`, `tests/test_turn_memory.py`

**Interfaces:**
- Consumes: `speed_cm_s` (Task 1).

- [ ] **Step 1: Write the failing test** `test_look_ahead_uses_the_measured_speed` in `tests/test_pursuit_lookahead.py`: at speed 30 the look-ahead grows by `k * 3.0` cm (not `k * 0.3 * MAX_SPEED_CM_S`).
- [ ] **Step 2: Run, expect FAIL.**
- [ ] **Step 3: Implement**: `car_specs.speed_cm_s(x)` in the four places.
- [ ] **Step 4: Update the tests that compute distance with the old line** (`test_controller.py:229`, `test_turn_memory.py:146`, `test_pursuit_lookahead.py:32`) to `speed_cm_s`.
- [ ] **Step 5: Run the three files, expect all passed.**
- [ ] **Step 6: Commit** `feat: the driver turns speed into distance with the measured table (#40)`

### Task 4: The measuring tool

**Files:**
- Create: `tools/speed_from_video.py`
- Test: `tests/test_speed_from_video.py`

**Interfaces:**
- Produces: `dash_shift_cm(prev: np.ndarray, cur: np.ndarray) -> Optional[float]` (dash centers in cm, (N, 2) x/y; the median forward shift of dashes matched within 1.5 cm sideways and -0.7 .. 6 cm forward; None with fewer than 2 matches); `speed_per_command(times, commands, shifts) -> Dict[int, float]` (cm/s per command, from the summed distance over the frames with a reading); CLI `python -m tools.speed_from_video --video V --csv C`.

- [ ] **Step 1: Write the failing tests**
  - `test_shift_of_moved_dashes`: three dashes moved 0.5 cm forward -> 0.5.
  - `test_no_shift_without_matches`: empty current frame -> None.
  - `test_speed_per_command_sums_distance`: 10 frames at 0.1 s, command 30, shift 0.3 each -> `{30: 3.0}`.
  - `test_frames_without_a_reading_are_left_out`: half the shifts None -> the speed from the frames with a reading only.
- [ ] **Step 2: Run, expect ImportError.**
- [ ] **Step 3: Implement** (dash centers from `line_mask` blobs 0.8 - 7 cm long and at most 1.2 cm thick in the bird's-eye view, as measured for the design).
- [ ] **Step 4: Run, expect 4 passed; run the CLI on `output/car_20261213_212856` and compare with the design's table.**
- [ ] **Step 5: Commit** `feat: tools/speed_from_video: speed per command from a recording (#40)`

### Task 5: The whole suite

- [ ] **Step 1: Run the full suite** (`pytest -q`).
- [ ] **Step 2: For each failure from the slower car**: a test about the simulator's or the driver's behaviour gets a longer race or faster commands so it checks the same thing; each change is a ledgered ruling.
- [ ] **Step 3: Run the full suite again, expect all passed (the two render-speed tests may be noisy under load).**
- [ ] **Step 4: Commit** `test: the simulator tests follow the slower real car (#40)`
