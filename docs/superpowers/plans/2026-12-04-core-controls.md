# Core Controls Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** One shared module that defines wheel/speed units, their ranges, and their conversion to the real car's UDP packet.

**Architecture:** A single pure-Python module `core/controls.py` (no I/O, no OpenCV) holding constants, a validated `Command` value, unit conversions, and packet building. Everything else in the project (sim, controller, overlay, CSV, car sender) imports from it.

**Tech Stack:** Python 3.8+, standard library only for `core/`; `pytest` for tests.

**Spec:** [docs/superpowers/specs/2026-12-04-core-controls-design.md](../specs/2026-12-04-core-controls-design.md)

## Global Constraints

- `wheel` range 0–180, 90 = straight, 0 = full left, 180 = full right.
- `speed` range 0–100, 0 = stopped, no reverse.
- Steering bytes: 0 → `0x40`, 90 → `0x80`, 180 → `0xC0` (linear); `STEERING_REVERSED` flips it.
- Throttle bytes: speed 0 → `0x80`, speed 100 → `SPEED_MAX_BYTE` (default `0xA0`), linear.
- Packet template `ca 47 d5 00 00 00 00 00 66 80 80 80 00 00 80 99`; byte 9 steering, byte 10 throttle, byte 14 = XOR of bytes 9, 10, 11.
- Out-of-range values are clamped, never wrapped.
- Loop constants: `COMMAND_RATE_HZ = 20`, `FRAME_WIDTH = 640`, `FRAME_HEIGHT = 360`, `CSV_COLUMNS = ("time", "frame", "wheel", "speed", "center_offset")`.
- `center_offset`: lane center relative to image middle, −1 (left edge) … 0 (middle) … +1 (right edge); `None` (no lane detected) is written as an empty string, never 0.
- Overlay text format: `Wheel: 99° (55%)` and `Speed: 60%` (integers, rounded).
- `core/` must not import `cv2` or `numpy`.
- `starter/beginner_car_control.py` stays unchanged.

## Review Focus

- NaN or infinite wheel/speed from a buggy controller → `Command` raises `ValueError` (never sends garbage to the car).
- Out-of-range values (wheel −30 or 500, speed 150 or −5) → clamped to the nearest limit.
- Non-integer values (wheel 99.6) → byte is rounded, not truncated, and always an `int` in 0–255.
- `STEERING_REVERSED = True` → wheel 0 maps to `0xC0` and 180 to `0x40`, 90 still `0x80`.
- Our packet must equal the starter script's packet for the same bytes (the starter is known to drive the car).
- Frame where no lane was found → `center_offset` cell is empty, not 0 (0 would read as "perfectly centered" in the benchmark).

Each item has a test in Task 1 or Task 2.

---

### Task 1: Constants, `Command`, and unit helpers

**Files:**
- Create: `core/__init__.py` (empty)
- Create: `core/controls.py`
- Create: `tests/__init__.py` (empty), `tests/test_controls.py`
- Modify: `requirements.txt` (add `pytest`)

**Interfaces:**
- Produces (all in `core.controls`):
  - Constants: `WHEEL_MIN = 0`, `WHEEL_CENTER = 90`, `WHEEL_MAX = 180`, `SPEED_MIN = 0`, `SPEED_MAX = 100`, `COMMAND_RATE_HZ = 20`, `FRAME_WIDTH = 640`, `FRAME_HEIGHT = 360`, `CSV_COLUMNS`.
  - `@dataclass(frozen=True) class Command: wheel: float = 90; speed: float = 0` — `__post_init__` raises `ValueError` on NaN/inf, then clamps both fields (use `object.__setattr__`).
  - `Command.stop() -> Command` (classmethod): wheel 90, speed 0.
  - `wheel_to_percent(wheel: float) -> float`: `wheel / 180 * 100`.
  - `overlay_text(cmd: Command) -> tuple[str, str]`.
  - `csv_row(time_s: float, frame: int, cmd: Command, center_offset: Optional[float] = None) -> dict` with keys exactly `CSV_COLUMNS`; `None` → `""`; a non-finite `center_offset` raises `ValueError`. Not clamped (it is a measurement, not a command).

- [ ] **Step 1: Write the failing tests** in `tests/test_controls.py`

```python
import math, pytest
from core.controls import Command, wheel_to_percent, overlay_text, csv_row, CSV_COLUMNS

def test_defaults_are_straight_and_stopped():
    assert Command() == Command(wheel=90, speed=0) == Command.stop()

@pytest.mark.parametrize("wheel,expected", [(-30, 0), (500, 180), (45, 45)])
def test_wheel_is_clamped(wheel, expected):
    assert Command(wheel=wheel).wheel == expected

@pytest.mark.parametrize("speed,expected", [(-5, 0), (150, 100), (60, 60)])
def test_speed_is_clamped(speed, expected):
    assert Command(speed=speed).speed == expected

@pytest.mark.parametrize("bad", [math.nan, math.inf, -math.inf])
def test_non_finite_values_raise(bad):
    with pytest.raises(ValueError):
        Command(wheel=bad)
    with pytest.raises(ValueError):
        Command(speed=bad)

def test_wheel_to_percent():
    assert wheel_to_percent(0) == 0
    assert wheel_to_percent(90) == 50
    assert wheel_to_percent(180) == 100
    assert wheel_to_percent(99) == pytest.approx(55)

def test_overlay_text_matches_assignment_format():
    assert overlay_text(Command(wheel=99, speed=60)) == ("Wheel: 99° (55%)", "Speed: 60%")

def test_csv_row_has_exact_columns():
    row = csv_row(1.5, 45, Command(wheel=99, speed=60), center_offset=-0.25)
    assert tuple(row) == CSV_COLUMNS == ("time", "frame", "wheel", "speed", "center_offset")
    assert row == {"time": 1.5, "frame": 45, "wheel": 99, "speed": 60, "center_offset": -0.25}

def test_csv_row_missing_center_is_empty_not_zero():
    assert csv_row(0.0, 0, Command())["center_offset"] == ""

def test_csv_row_rejects_non_finite_center():
    with pytest.raises(ValueError):
        csv_row(0.0, 0, Command(), center_offset=math.nan)
```

- [ ] **Step 2: Run to verify they fail**

Run: `python -m pytest tests/test_controls.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'core'`

- [ ] **Step 3: Implement** the Task 1 interfaces in `core/controls.py`, with a short module docstring explaining the units (the README audience is non-CS students). Add `pytest` to `requirements.txt`.

- [ ] **Step 4: Run to verify they pass**

Run: `python -m pytest tests/test_controls.py -v`
Expected: all PASS

- [ ] **Step 5: Commit**

```bash
git add core/ tests/ requirements.txt
git commit -m "feat: add shared control units (wheel 0-180, speed 0-100)"
```

---

### Task 2: Conversion to car bytes and packet

**Files:**
- Modify: `core/controls.py`
- Create: `tests/test_packet.py`

**Interfaces:**
- Consumes: `Command` from Task 1.
- Produces (in `core.controls`):
  - Calibration constants: `STEERING_BYTE_LEFT = 0x40`, `STEERING_BYTE_CENTER = 0x80`, `STEERING_BYTE_RIGHT = 0xC0`, `STEERING_REVERSED = False`, `THROTTLE_STOP_BYTE = 0x80`, `SPEED_MAX_BYTE = 0xA0`.
  - Packet constants: `BASE_PACKET` (bytes from Global Constraints), `STEERING_BYTE_OFFSET = 9`, `THROTTLE_BYTE_OFFSET = 10`, `CHECKSUM_BYTE_OFFSET = 14`, `CHECKSUM_INPUT_OFFSETS = (9, 10, 11)`.
  - `wheel_to_byte(wheel: float, reversed_: bool = STEERING_REVERSED) -> int`
  - `speed_to_byte(speed: float, max_byte: int = SPEED_MAX_BYTE) -> int`
  - `build_packet(cmd: Command) -> bytes` (16 bytes)

Both byte functions take an already-valid value (from `Command`), use `round()`, and clamp the result to 0–255. When `reversed_` is true, mirror around center: `2 * STEERING_BYTE_CENTER - byte`.

- [ ] **Step 1: Write the failing tests** in `tests/test_packet.py`

```python
import importlib.util, pathlib, pytest
from core.controls import Command, wheel_to_byte, speed_to_byte, build_packet

@pytest.mark.parametrize("wheel,byte", [(0, 0x40), (90, 0x80), (180, 0xC0), (99, 134)])
def test_wheel_to_byte(wheel, byte):
    assert wheel_to_byte(wheel) == byte

def test_wheel_to_byte_rounds_not_truncates():
    assert wheel_to_byte(99.6) == 135  # 64 + 99.6 * 128/180 = 134.83
    assert isinstance(wheel_to_byte(99.6), int)

def test_wheel_reversed():
    assert wheel_to_byte(0, reversed_=True) == 0xC0
    assert wheel_to_byte(180, reversed_=True) == 0x40
    assert wheel_to_byte(90, reversed_=True) == 0x80

@pytest.mark.parametrize("speed,byte", [(0, 0x80), (100, 0xA0), (60, 147)])
def test_speed_to_byte(speed, byte):
    assert speed_to_byte(speed) == byte

def test_speed_to_byte_custom_max():
    assert speed_to_byte(100, max_byte=0xC0) == 0xC0

def test_stop_packet_is_template_with_checksum():
    p = build_packet(Command.stop())
    assert len(p) == 16
    assert p[9] == 0x80 and p[10] == 0x80
    assert p[14] == p[9] ^ p[10] ^ p[11]

def _load_starter():
    path = pathlib.Path(__file__).parent.parent / "starter" / "beginner_car_control.py"
    spec = importlib.util.spec_from_file_location("starter_car", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

@pytest.mark.parametrize("cmd", [Command(), Command(wheel=0, speed=100), Command(wheel=137, speed=33)])
def test_packet_matches_starter_script(cmd):
    starter = _load_starter()  # needs opencv-python installed (it imports cv2)
    expected = starter.build_packet(wheel_to_byte(cmd.wheel), speed_to_byte(cmd.speed))
    assert build_packet(cmd) == bytes(expected)
```

- [ ] **Step 2: Run to verify they fail**

Run: `python -m pytest tests/test_packet.py -v`
Expected: FAIL with `ImportError: cannot import name 'wheel_to_byte'`

- [ ] **Step 3: Implement** the Task 2 interfaces in `core/controls.py`.

- [ ] **Step 4: Run the whole suite**

Run: `python -m pytest -v`
Expected: all PASS (Task 1 and Task 2 tests)

- [ ] **Step 5: Document** the units in `README.md`: add `core/controls.py` and `tests/` to "Repository layout", and a short "Control units" section (wheel 0–180 / 90 straight / higher = right, speed 0–100 %, overlay shows `Wheel: 99° (55%)`).

- [ ] **Step 6: Commit**

```bash
git add core/controls.py tests/test_packet.py README.md
git commit -m "feat: convert commands to car UDP packet"
```
