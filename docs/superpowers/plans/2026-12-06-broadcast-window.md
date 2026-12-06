# Broadcast Window Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** `python simulate.py` opens a race-broadcast window where the real driver races on simulated tracks, with a menu, and a person can switch to manual and drive by keyboard, including reverse.

**Architecture:** (The spec's code layout puts the state in `sim/broadcast.py`; it goes in its own `sim/session.py` instead, so it can be tested without pygame.) Three layers on top of the existing `sim.race.Race` (marshal mode, `control` hook, shared `Recorder`): (1) the car model accepts a signed manual speed; (2) `sim/session.py` holds all window state and logic with no pygame (testable); (3) `sim/broadcast.py` only turns key and mouse events into session actions and draws the session with pygame. `simulate.py` is the command line.

**Tech Stack:** Python 3.13, numpy, OpenCV, pygame 2.6.1 (new), pytest.

**Spec:** [docs/superpowers/specs/2026-12-06-broadcast-window-design.md](../specs/2026-12-06-broadcast-window-design.md) (builds on [2026-12-06-simulator-design.md](../specs/2026-12-06-simulator-design.md))

## Global Constraints

- The driver, `core.controls.Command` (speed 0..100, no reverse) and the headless race behave exactly as before; all existing tests keep passing.
- Window default 1280 × 720; real time at 25 fps (`SimParams.fps`); a slow frame slows the simulation, never skips physics steps.
- On the camera frame only the yellow lane center; no green `Wheel` / `Speed` text in the window. Recordings (overlay video) keep the green text.
- The wheel gauge is labelled in percent (`wheel 55%`); the speed gauge in percent, `R 20%` in reverse.
- Opens on `dark_mat`, in Auto. Track order for `T`: `dark_mat`, `white_board`, `random:1`, `random:2`, ...
- Reverse only in manual, down to `reverse_max_pct` (new `SimParams`, default 30.0).
- Manual ramps: speed setting 2 % per frame while `W`/`S` is held (stays when released); wheel 4 per frame toward 0/100 while `A`/`D` is held, back toward 50 at 4 per frame when released.
- `ESC` opens/closes the menu, never quits. Menu items, in order: `Resume`, `Restart`, `Next track`, `Quit`.
- Colours: asphalt grey `#2b3140`, curb red `#d8363a`, white, lane yellow `#ffd23f`.
- Repo text in English, professional tone (no course references).

## Review Focus

- Closing the window (or Quit) while recording: the video and CSV files must be closed and readable. Test in Task 4.
- Keys pressed while the menu is open (`W`, `A`, `M`, `R`, ...): they must not drive or act; only menu navigation and `ESC` work. Test in Task 4.
- Leaving the track in manual with the throttle set: the marshal puts the car back stopped, so the manual speed setting resets to 0 (otherwise the car shoots off again). Test in Task 4.
- `T` or `R` while paused, in the menu or after the race is over: the new race starts running (not paused, menu closed). Test in Task 4.
- `P` while the menu is open or after the race is over: ignored. Test in Task 4.

---

### Task 1: Signed manual speed in the car model

**Files:**
- Modify: `sim/car.py`, `sim/params.py`, `sim/race.py:70` (type hint of `control`)
- Test: `tests/sim/test_car.py`, `tests/sim/test_sim_params.py`

**Interfaces:**
- Produces: `sim.car.ManualCommand(wheel: float, speed: float)`: frozen dataclass; `wheel` 0..100; `speed` percent, negative = reverse; no clamping in the class (the car clamps).
- Produces: `SimParams.reverse_max_pct: float = 30.0` (must be > 0 when loaded).
- Produces: `Car.step(cmd: Union[Command, ManualCommand], dt) -> CarState`: target speed clamped to `[-reverse_max_pct, 100]` percent of `max_speed_cm_s`; a `Command` can never reverse (its speed is ≥ 0).
- Produces: `Race(..., control: Optional[Callable[[DriveResult], Union[Command, ManualCommand]]])`.

- [ ] **Step 1: Write the failing tests** in `tests/sim/test_car.py`:

```python
def test_manual_negative_speed_drives_backward():
    car = Car(SimParams(speed_noise=0.0), CarState(0.0, 0.0, 0.0), np.random.default_rng(0))
    for _ in range(25):
        car.step(ManualCommand(50, -20), 0.04)
    assert car.state.x < -2.0 and car.state.speed < 0

def test_reverse_is_limited_to_reverse_max_pct():
    sim = SimParams(speed_noise=0.0, reverse_max_pct=30.0)
    car = Car(sim, CarState(0.0, 0.0, 0.0), np.random.default_rng(0))
    for _ in range(100):
        car.step(ManualCommand(50, -100), 0.04)
    assert car.state.speed == pytest.approx(-0.30 * sim.max_speed_cm_s, rel=0.02)

def test_reversing_with_the_wheel_right_turns_the_heading_the_other_way():
    car = Car(SimParams(speed_noise=0.0, steer_offset_max_deg=0.0), CarState(0.0, 0.0, 0.0), np.random.default_rng(0))
    for _ in range(25):
        car.step(ManualCommand(100, -20), 0.04)
    assert car.state.heading < 0
```

and in `tests/sim/test_sim_params.py` a test that `reverse_max_pct: 0` in a JSON file raises `ValueError` naming the key (copy the pattern of the existing positive-value test there).

- [ ] **Step 2: Run** `python -m pytest tests/sim/test_car.py tests/sim/test_sim_params.py -q` — expected: the new tests fail (`ManualCommand` not defined / unknown key).

- [ ] **Step 3: Implement** `ManualCommand`, `reverse_max_pct` (add under `# --- car` in `SimParams`; it is validated as > 0 automatically since it is not in `_MAY_BE_ZERO`), the clamp in `Car.step` (replace the `max(0.0, ...)` target speed), and the `control` type hint. Update the `Car` module docstring line "never backwards" to say reverse is for manual driving only.

- [ ] **Step 4: Run** `python -m pytest -q -m "not slow"` — expected: all pass.

- [ ] **Step 5: Commit** `feat(sim): manual reverse in the car model`.

### Task 2: Lane-center-only overlay

**Files:**
- Modify: `driver/overlay.py`
- Test: `tests/test_overlay.py` (new)

**Interfaces:**
- Produces: `driver.overlay.draw_center(frame: np.ndarray, result: DriveResult) -> np.ndarray`: a copy of the frame with only the yellow lane center (same colour and thickness as now). `draw` calls it and then adds the text, unchanged in output.

- [ ] **Step 1: Write the failing tests:** build a `DriveResult` with a 3-point `center_image` on a black 640×360 frame; `draw_center` output has yellow pixels (`(0, 255, 255)` within ±40 per channel) along the line and **no** green text pixels (none within ±40 of `(80, 230, 80)`); `draw` output equals `draw_center` output everywhere except the text region (bottom-right quarter).
- [ ] **Step 2: Run** `python -m pytest tests/test_overlay.py -q` — expected: fail (`draw_center` missing).
- [ ] **Step 3: Implement** `draw_center`; `draw` starts from `draw_center(frame, result)`.
- [ ] **Step 4: Run** `python -m pytest -q -m "not slow"` — expected: all pass (`tests/test_drive_cli.py` proves the recorded overlay is unchanged).
- [ ] **Step 5: Commit** `refactor(driver): overlay draws the lane center on its own`.

### Task 3: Manual control and track order

**Files:**
- Create: `sim/session.py` (first part)
- Test: `tests/sim/test_session.py` (new)

**Interfaces:**
- Produces: `Held` — dataclass `(faster: bool = False, slower: bool = False, left: bool = False, right: bool = False)`.
- Produces: `ManualControl(sim: SimParams)` with attributes `wheel: float` (starts 50), `speed: float` (starts 0); `start_from(cmd: Command) -> None` (copies wheel and speed); `stop() -> None` (speed 0, wheel kept); `update(held: Held) -> ManualCommand` (one frame: speed ±2 within `[-sim.reverse_max_pct, 100]`, wheel ±4 within `[0, 100]`, back toward 50 by 4 when neither left nor right is held, never overshooting 50). Module constants `SPEED_STEP = 2.0`, `WHEEL_STEP = 4.0`.
- Produces: `track_after(name: str) -> str` and `FIRST_TRACK = "dark_mat"`: `dark_mat → white_board → random:1 → random:2 → ...`; any other name (e.g. `oval`) → `random:1`.

- [ ] **Step 1: Write the failing tests:**

```python
def test_speed_rises_while_held_and_stays_when_released():
    m = ManualControl(SimParams())
    for _ in range(10): m.update(Held(faster=True))
    assert m.update(Held()).speed == pytest.approx(20.0)

def test_slower_goes_into_reverse_down_to_the_limit():
    m = ManualControl(SimParams(reverse_max_pct=30.0))
    for _ in range(100): cmd = m.update(Held(slower=True))
    assert cmd.speed == pytest.approx(-30.0)

def test_wheel_turns_while_held_and_returns_to_straight():
    m = ManualControl(SimParams())
    for _ in range(5): cmd = m.update(Held(right=True))
    assert cmd.wheel == pytest.approx(70.0)
    for _ in range(4): cmd = m.update(Held())
    assert cmd.wheel == pytest.approx(54.0)
    for _ in range(3): cmd = m.update(Held())
    assert cmd.wheel == pytest.approx(50.0)

def test_manual_starts_from_the_driver_command():
    m = ManualControl(SimParams()); m.start_from(Command(70, 25))
    cmd = m.update(Held())
    assert (cmd.wheel, cmd.speed) == (pytest.approx(66.0), pytest.approx(25.0))

@pytest.mark.parametrize("name, nxt", [("dark_mat", "white_board"), ("white_board", "random:1"),
                                       ("random:1", "random:2"), ("random:9", "random:10"), ("oval", "random:1")])
def test_track_order(name, nxt):
    assert track_after(name) == nxt
```

- [ ] **Step 2: Run** `python -m pytest tests/sim/test_session.py -q` — expected: fail (module missing).
- [ ] **Step 3: Implement** the interfaces above in `sim/session.py`.
- [ ] **Step 4: Run** the same command — expected: pass.
- [ ] **Step 5: Commit** `feat(sim): manual control ramps and track order`.

### Task 4: The session (all window logic, no pygame)

**Files:**
- Modify: `sim/session.py`
- Test: `tests/sim/test_session.py`

**Interfaces:**
- Consumes: `ManualCommand`, `Race(..., mode="marshal", control=...)`, `StepInfo`, `Recorder(out_dir, stem, fps, (FRAME_WIDTH, FRAME_HEIGHT), original=True)`, `Held`, `ManualControl`, `track_after`, `FIRST_TRACK`.
- Produces: `Action` — `Enum` with `TOGGLE_MODE, RESTART, NEXT_TRACK, TOGGLE_RECORD, TOGGLE_PAUSE, TOGGLE_MENU, MENU_UP, MENU_DOWN, MENU_SELECT, QUIT`.
- Produces: `MENU_ITEMS = ("Resume", "Restart", "Next track", "Quit")`.
- Produces: `Session(track: str = FIRST_TRACK, sim: SimParams | None = None, params: Params | None = None, seed: int = 0, out_dir: str = "output", record: bool = False)` with:
  - attributes read by the drawing code: `track_name: str`, `race: Race`, `manual: ManualControl`, `mode: str` (`"auto"` / `"manual"`), `paused: bool`, `menu_open: bool`, `menu_index: int`, `recording: bool`, `quit: bool`, `last: Optional[StepInfo]`, `wanted: Command | ManualCommand` (the command chosen this frame), `trail: Deque[Tuple[float, float]]` (car x, y in cm, `maxlen=75`), `off_track_until: float` (race time until which "OFF TRACK" shows; 1.0 s after an off-track);
  - `race_over -> bool` (property: `race.finished`), `clock -> float` (property: race time in s), `best_lap -> Optional[float]`;
  - `handle(action: Action) -> None`;
  - `tick(held: Held) -> Optional[StepInfo]`: one race frame unless paused, menu open, or race over (then `None`); in manual, `held` drives `ManualControl`; records the frame when recording; after an off-track in manual calls `ManualControl.stop()`;
  - `close() -> None`: stops a running recording (closes the files).
- Behaviour pinned by the spec: `TOGGLE_MODE` to manual calls `start_from(last driver command)`; `RESTART` / `NEXT_TRACK` build a new `Race` (new `Driver`), keep mode and seed, set `paused = menu_open = False`, stop a recording; while `menu_open`, every action except `TOGGLE_MENU`, `MENU_UP`, `MENU_DOWN`, `MENU_SELECT`, `QUIT` is ignored and `tick` ignores `held`; `TOGGLE_PAUSE` is ignored while the menu is open or the race is over; `MENU_SELECT` runs the item at `menu_index` (`Resume` closes the menu); `MENU_UP/DOWN` wrap around; `QUIT` sets `quit` and closes a recording. Recording stem: `f"{track_name.replace(':', '_')}_{seed}_{time.strftime('%Y%m%d_%H%M%S')}"`; each recorded frame is written with `Recorder.write(info.frame, dataclasses.replace(info.result, command=wanted), info.t, info.index)` so the CSV holds the manual command (negative speed in reverse).

- [ ] **Step 1: Write the failing tests** (use `SimParams(effects=False, race_seconds=2.0)` to keep them fast):
  - `test_auto_drives_with_the_driver_command`: after 10 ticks in auto, `session.wanted == session.last.result.command`.
  - `test_manual_takes_over_from_the_driver`: tick 10, `TOGGLE_MODE`, tick with `Held(right=True)`; `wanted` is a `ManualCommand` with wheel = last driver wheel + 4 (capped at 100).
  - `test_pause_and_menu_stop_the_race`: `TOGGLE_PAUSE` → `tick` returns `None` and `race.index` unchanged; same for `TOGGLE_MENU`.
  - `test_keys_do_nothing_while_the_menu_is_open`: open menu; `TOGGLE_MODE`, `RESTART`, `NEXT_TRACK`, `TOGGLE_RECORD`, `TOGGLE_PAUSE` change nothing (`mode`, `track_name`, `race` object, `recording`, `paused`).
  - `test_menu_navigation_wraps_and_selects`: open, `MENU_UP` → index 3 (`Quit`); `MENU_DOWN` → 0; `MENU_DOWN` ×2 → `Next track`; `MENU_SELECT` → `track_name == "white_board"` and menu closed.
  - `test_restart_and_next_track_start_running`: pause, `RESTART` → not paused, `race.index == 0`, same mode; after the race is over (tick until `race_over`), `NEXT_TRACK` → new track, `race_over` False.
  - `test_pause_ignored_in_menu_and_after_the_race`.
  - `test_race_over_stops_ticking`: tick until `race_over`; next `tick` returns `None`.
  - `test_off_track_in_manual_resets_the_throttle`: manual, set `session.manual.speed = 60`, `wheel = 100` (via attributes), tick until `last.off_track`; then `session.manual.speed == 0` and `off_track_until > clock`.
  - `test_recording_writes_closed_files_with_the_manual_speed` (`tmp_path` as `out_dir`): manual, reverse a few frames, `TOGGLE_RECORD`, tick 5, `QUIT`; three files exist, the CSV has 5 rows and a negative `speed`, the overlay video opens with `cv2.VideoCapture` and has 5 frames.
  - `test_close_stops_recording`: `record=True`, tick 3, `close()`; CSV file can be read and has 3 rows.
- [ ] **Step 2: Run** `python -m pytest tests/sim/test_session.py -q` — expected: the new tests fail.
- [ ] **Step 3: Implement** `Session` and `Action` in `sim/session.py`.
- [ ] **Step 4: Run** `python -m pytest -q -m "not slow"` — expected: all pass.
- [ ] **Step 5: Commit** `feat(sim): broadcast session logic (modes, menu, recording)`.

### Task 5: The pygame window and `simulate.py`

**Files:**
- Create: `sim/broadcast.py`, `simulate.py`
- Modify: `requirements.txt` (add `pygame`)
- Test: `tests/sim/test_broadcast.py`, `tests/sim/test_simulate_cli.py` (new)

**Interfaces:**
- Consumes: `Session`, `Action`, `Held`, `MENU_ITEMS`, `draw_center`, `sim.draw.Texture.world_to_px`, `race.camera.tex`.
- Produces: `sim.broadcast.KEYS: Dict[int, Action]` (pygame key → action: `M` TOGGLE_MODE, `R` RESTART, `T` NEXT_TRACK, `V` TOGGLE_RECORD, `P` TOGGLE_PAUSE, `ESC` TOGGLE_MENU, `UP`/`DOWN` MENU_UP/MENU_DOWN, `RETURN` MENU_SELECT); held keys `W`/`S`/`A`/`D` read with `pygame.key.get_pressed()` into `Held`.
- Produces: `Layout(size: Tuple[int, int])` with `pygame.Rect` attributes `menu_button`, `mode_switch`, `menu_items: List[Rect]` (one per `MENU_ITEMS`), and `click(session, pos) -> Optional[Action]` (menu button → `TOGGLE_MENU`; switch → `TOGGLE_MODE` when the menu is closed; a menu item → selects it, i.e. sets `menu_index` and returns `MENU_SELECT`).
- Produces: `render(screen: pygame.Surface, session: Session, layout: Layout) -> None` (whole picture per the spec's window and menu sections; the mini map image is built once per race from `race.camera.tex.image`, cached by race object).
- Produces: `run_window(session: Session, size=(1280, 720), max_frames: Optional[int] = None) -> None`: event loop; `pygame.QUIT` → `Action.QUIT`; `clock.tick(session.race.sim.fps)` each frame; stops when `session.quit` or after `max_frames` loop iterations; calls `session.close()` and `pygame.quit()` on the way out.
- Produces: `simulate.py main(argv=None) -> int` with `--track` (default `dark_mat`), `--params`, `--sim-params`, `--seed` (default 0), `--record`, `--out-dir` (default `output`); invalid values print `error: ...` to stderr and return 2, like `sim/run.py` (reuse its checks; `--seed` ≥ 0).

- [ ] **Step 1: Install** `python -m pip install pygame==2.6.1`; add `pygame` to `requirements.txt`.
- [ ] **Step 2: Write the failing tests.** In `tests/sim/test_broadcast.py` set `os.environ["SDL_VIDEODRIVER"] = "dummy"` before importing pygame (`pygame = pytest.importorskip("pygame")`):
  - `test_window_runs_in_auto_and_manual`: `Session(sim=SimParams(effects=False, race_seconds=3))`, `run_window(session, max_frames=30)` returns; `session.race.index > 0`; then a fresh session with `mode` switched by `handle(Action.TOGGLE_MODE)` also runs 30 frames.
  - `test_render_draws_hud_without_green_text`: after 5 ticks, `render` on a 1280×720 surface; the top-centre chip area is not one flat colour; the bottom-right 300×120 corner has no green `(80, 230, 80)` ± 40 pixels.
  - `test_clicks_hit_the_buttons`: `Layout((1280, 720)).click(session, layout.menu_button.center) == Action.TOGGLE_MENU`; after opening the menu, clicking `menu_items[1].center` returns `MENU_SELECT` with `menu_index == 1`.
  - `test_record_flag_writes_files` (`tmp_path`): session with `record=True`, `run_window(max_frames=10)`; the three files exist and the CSV has 10 rows.
  In `tests/sim/test_simulate_cli.py` (pattern of `tests/sim/test_run_cli.py`): unknown track, `--seed -1` and a bad params file each exit with code 2 and an `error:` line, no traceback.
- [ ] **Step 3: Run** `python -m pytest tests/sim/test_broadcast.py tests/sim/test_simulate_cli.py -q` — expected: fail (modules missing).
- [ ] **Step 4: Implement** `sim/broadcast.py` and `simulate.py`. Frame: `draw_center` on the 640×360 frame, convert BGR→RGB, scale to the window. Top-centre chips: `Lap {laps + 1}`, `Best {best:.1f} s` (or `Best -`), `{m}:{ss.s} / {m}:{ss}` race clock, and the driver's confidence name. Gauges and chips follow option B of the sketch (round dark panels, yellow arc for speed, wheel rotated by `(wheel − 50) / 50 × 90°`, label `wheel {round(wheel)}%`; speed label `{round(speed)}%`, `R {round(-speed)}%` when negative). Banners: "OFF TRACK" while `clock < off_track_until`; "PAUSED" when paused; "Race over: {laps} laps, best {best:.1f} s" when `race_over`; a red "REC" dot while recording.
- [ ] **Step 5: Run** `python -m pytest -q -m "not slow"` — expected: all pass.
- [ ] **Step 6: Look at it.** Run `python simulate.py`, check by eye against the spec (layout, menu, manual driving, reverse, `T`, `V`); save one screenshot with `pygame.image.save` (or a key the implementer adds temporarily) to `docs/images/broadcast.png`. Measure the frame rate over about 10 s with a temporary print of `clock.get_fps()` at exit (not committed); expected ≥ 24.
- [ ] **Step 7: Commit** `feat(sim): broadcast window and simulate.py`.

### Task 6: Documentation and full check

**Files:**
- Modify: `README.md` (new section "Broadcast window" after the simulator section: the command, the screenshot `docs/images/broadcast.png`, the keys table and the menu, manual reverse), `docs/superpowers/specs/2026-12-06-broadcast-window-design.md` (`Status: approved`).

- [ ] **Step 1: Write the README section** (English, professional tone; keys table copied from the spec).
- [ ] **Step 2: Run** `python -m pytest -q` — expected: all pass, including the slow closed-loop races.
- [ ] **Step 3: Commit** `docs: broadcast window in the README`.
