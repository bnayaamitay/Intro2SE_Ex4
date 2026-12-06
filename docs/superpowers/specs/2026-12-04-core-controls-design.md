# Core controls: shared definitions for wheel, speed and the control loop

Date: 2026-12-04
Status: approved in conversation (short design)

## Intent

Every later part of the project (simulation, controller, video overlay, CSV log,
sending commands to the real car) must speak the same language for "how much to
steer" and "how fast to go". This module is that single shared definition, so the
same controller can drive the simulation and the real car without changes.

## Goals

- One place that defines the control units, their ranges and their meaning.
- Conversion from those units to the real car's UDP packet bytes.
- Shared constants for the loop rate, frame size and CSV log format.
- Works even if the real car turns out to have only left / straight / right steering.

## Non-goals

- Reverse driving (not required by the assignment).
- Physical units (real degrees, m/s): unknown until the car is measured; can be
  added later as a calibration table.
- Perception or control logic: this module only defines the data, not the driving.

## Decisions

### Wheel: 0–180, 90 = straight (user's decision)

> **Superseded on 2026-12-06** by [2026-12-06-wheel-percent-design.md](2026-12-06-wheel-percent-design.md):
> `wheel` is now 0–100, 50 = straight, above 50 = right, overlay `Wheel: 55%`.

- `wheel` is a number from 0 to 180, servo-style.
- 90 = straight. Increases clockwise when picturing a half circle in front of the car:
  0 = full left (9 o'clock), 90 = straight (12 o'clock), 180 = full right (3 o'clock).
  *(Interpretation of "clockwise" is Claude's call; flipping it is one constant.)*
- It is a scale, not real wheel degrees (the physical wheels turn far less), so the
  name is `wheel`, not `angle_deg`.
- The overlay shows both forms to match the assignment's example, e.g.
  `Wheel: 99° (55%)`, where `percent = wheel / 180 * 100`.

### Speed: 0–100 %

- `speed` is a number from 0 to 100. 0 = stopped, 100 = the calibrated max speed.
- No reverse.

### Mapping to the car (from the course starter script)

| Value | Packet byte | Mapping |
|---|---|---|
| wheel 0 / 90 / 180 | byte 9 | linear to `0x40` / `0x80` / `0xC0` |
| speed 0 → 100 | byte 10 | linear `0x80` (stop) → `SPEED_MAX_BYTE` |
| checksum | byte 14 | XOR of bytes 9, 10, 11 |

Values outside the ranges are clamped, never wrapped.

### Calibration constants (filled in once we have the car)

- `STEERING_REVERSED`: flips the wheel direction if byte < `0x80` turns out to be right.
- `SPEED_MAX_BYTE`: starts conservative at `0xA0`, raised after testing.
- Steering byte limits (`0x40` / `0xC0`) kept as constants in case the car's real
  range differs.

### Shared loop constants

- Command rate: 20 Hz (the starter's heartbeat rate).
- Frame size: 640 × 360.
- CSV log columns: `time, frame, wheel, speed, center_offset`, one row per original
  video frame. The first four are the assignment's required columns, in its order.
- `center_offset` (user's idea; units are Claude's call): where the detected lane
  center is relative to the middle of the image, from −1 (left edge) through 0
  (middle) to +1 (right edge). Resolution-independent, so sim and real logs compare
  directly. Empty when no lane was detected in that frame (never 0, which would look
  like "perfectly centered"). Used later for the benchmark (how far the car drifts).

## Approaches considered

1. **Percent units everywhere, converted to bytes at the edge (chosen, with wheel as
   0–180).** The simulation and controller stay independent of the specific car, and
   the units match the assignment's overlay.
2. **Raw packet bytes everywhere.** Rejected: ties the simulation and controller to one
   car's protocol and is unreadable for non-CS students.
3. **Physical units (degrees, m/s).** Rejected for now: needs measurements we don't have yet.

## Layout

- `core/controls.py`: the constants, a small `Command(wheel, speed)` type, clamping,
  wheel-to-percent conversion, and command-to-packet conversion.
- Tests for the conversions and clamping.

## Left to the builder

- Exact function names and whether `Command` is a dataclass or a named tuple.
- How a discrete-steering car would be handled (e.g. snapping to left / straight /
  right) is deferred until the car is tested; the constants above must not block it.
