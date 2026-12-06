# Wheel as a Percent Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans. Steps use checkbox (`- [ ]`) syntax.

**Goal:** Change `wheel` from 0–180 (90 straight) to 0–100 (50 straight, above 50 = right) everywhere.

**Architecture:** One constant change in `core/controls.py` drives clamping and bytes; the controller and overlay follow; tests and docs updated to the new numbers.

**Tech Stack:** Python, pytest.

**Spec:** [docs/superpowers/specs/2026-12-06-wheel-percent-design.md](../specs/2026-12-06-wheel-percent-design.md)

## Global Constraints

- Branch `bnaya`, one commit at the end.
- `WHEEL_MIN = 0`, `WHEEL_CENTER = 50`, `WHEEL_MAX = 100`; above 50 = right.
- Overlay `Wheel: 55%`; bytes 0/50/100 → `0x40`/`0x80`/`0xC0`.

## Review Focus

- Any leftover `90`/`180` wheel assumption (e.g. a default or a test) → would steer hard left at "straight".
- `Command()` default must be straight (50), so a lost lane at start still means straight + stopped.

---

### Task 1: Switch the wheel scale

**Files:**
- Modify: `core/controls.py`, `driver/controller.py`, `README.md`, `docs/superpowers/specs/2026-12-04-lane-following-design.md` (the 0–180 mentions)
- Test: `tests/test_controls.py`, `tests/test_packet.py`, `tests/test_controller.py`, `tests/test_driver.py`

- [ ] **Step 1: Update the tests to the new scale** (they must fail first)
  - `test_controls.py`: default `Command(wheel=50, speed=0)`; clamping `(-30→0), (500→100), (45→45)`; remove `test_wheel_to_percent`; `overlay_text(Command(wheel=55, speed=60)) == ("Wheel: 55%", "Speed: 60%")`; CSV row with `wheel=55`.
  - `test_packet.py`: `(0, 0x40), (50, 0x80), (100, 0xC0), (55, 134)`; rounding `wheel_to_byte(55.4) == 135` (128 + 5.4·64/50 = 134.9); reversed 0→`0xC0`, 100→`0x40`, 50→`0x80`; asymmetric/center tests use 50/100; `Command(wheel=76, speed=33)` in the starter comparison.
  - `test_controller.py`: straight → `50.0`; right target > 50 > left target.
  - `test_driver.py`: straight road → `wheel ≈ 50 (abs 2)`; right curve → `wheel > 52`.
  - New in `test_controls.py`: `test_default_command_is_straight` — `Command().wheel == 50`.
- [ ] **Step 2: Run** `python -m pytest -q` → Expected: FAIL in those files.
- [ ] **Step 3: Implement** the constants, remove `wheel_to_percent`, `overlay_text` → `f"Wheel: {round(cmd.wheel)}%"`, controller formula from the spec, docstrings/comments; README "Control units" table and overlay example; lane-following spec mentions.
- [ ] **Step 4: Run** `python -m pytest -q` and `grep -rn "180\|99°" core driver tests drive.py README.md` → Expected: all PASS, no leftover wheel 180/99° references.
- [ ] **Step 5: Commit** `refactor: wheel is 0-100 with 50 straight, like the assignment`.
