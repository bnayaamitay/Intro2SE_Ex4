# Wheel as a percent, like the assignment (small change)

Date: 2026-12-06
Status: approved in conversation (user chose option 1)
Supersedes: the "Wheel: 0–180" section of [2026-12-04-core-controls-design.md](2026-12-04-core-controls-design.md)

## Why

The assignment shows `Wheel: 55%` and explains it as "a bit right of forward". Our 0–180
scale with `Wheel: 99° (55%)` worked, but the user prefers the assignment's own scale so
that what we draw reads exactly like the assignment's example, before the simulator is
built on top of it.

## Decision

- `wheel` is 0–100: **50 = straight, above 50 = right, below 50 = left**
  (0 = full left, 100 = full right). Same direction as before, new range.
- Overlay text: `Wheel: 55%` (no degrees), `Speed: 60%` unchanged.
- Bytes: wheel 0 / 50 / 100 → `0x40` / `0x80` / `0xC0` (two linear pieces through the
  center, as now); `STEERING_REVERSED` and the clamping rules unchanged.
- CSV column `wheel` now holds 0–100.
- `wheel_to_percent` is removed (the wheel already is a percent).
- Controller: `wheel = 50 + steer_gain · (δ / max_steer_deg) · 50`.

## Approaches considered

1. 0–100 with above 50 = right, matching the assignment (chosen by the user).
2. 0–100 with 0 = right and 100 = left (the user's first idea): rejected because it reads
   opposite to the assignment's example.

## Not changing

Speed (0–100), the packet format, `center_offset`, the driver's algorithm.
Old plans in `docs/superpowers/plans/` stay as the record of what was done then.
