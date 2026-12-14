# The simulator as a real indicator

Issue #44. Builds on #40 (the measured speed model). Short design, written and built on
the night of 2026-12-15 under the user's approval to work alone; the calls marked
**(my call)** are for the user to check.

## Why

On the random A0 and board tracks (wide loops around the sheet, 15-24 cm roads) the
default driver laps with no exits, while on the real pink mat the real car does not make a
full lap without being lifted. The simulator said "fine" where the real car fails, so its
numbers did not tell whether a change helps on the real mats.

What makes it optimistic, by how much it hurt:

1. The image: real far lines are thin and faint and break into dots, dashes are missed,
   glare, the floor and the sheet edge. (Not in this issue.)
2. Speed and delay: the simulated car was 3-9 times faster than the real one, with no
   delay. Fixed in #40 (`core.car_specs.speed_cm_s`, `speed_delay_s`).
3. The tracks that count: wide loops instead of the real mats' 12 cm roads and 10 cm turns.

## Goals

- The benchmark that counts runs the tracks like the real ones, the way the user drives
  (the car put back on the road when it leaves it), with the real car's settings, and
  reports exits per lap.
- A baseline of where the real settings stand in the simulator now.

## Non-goals (this night)

- Re-tuning the driver's default speeds for the measured car (the user decides when).
- A white-sheet track: needs an overhead photo of the real white sheet.
- The car's turn at full lock: the video suggests the real car turns slower than the
  model (7-12°/s at 30 %, left slower than right), but that estimate comes from the room's
  shift in the video and is rough; a measuring drive (full circles at full lock each way,
  timed) should come first.

## Approaches (for the indicator)

- **A: real-like groups by default, the others on request (chosen, my call).**
  `benchmark.py` runs `real_mat` and `narrow` unless asked for more (`--groups all` or a
  list); the board and A0 groups stay as a regression check.
- **B: drop the board and A0 groups.** Loses a cheap check that nothing basic broke.
- **C: weight the groups in one score.** One number hides which surface got worse.

## The design

1. `sim/benchmark.py`: `REAL_GROUPS = ("real_mat", "narrow")`; `benchmark_scenarios(groups)`
   returns those by default, all with `"all"`, or a given list (an unknown name is an
   error that names it).
2. `benchmark.py`: `--groups` (default the real groups), `--mode marshal|headless`
   (default **marshal**, my call: the user puts the car back when it leaves the road, and
   headless ends a race at the first long exit, which on the real mats is almost every
   race), `--seconds` default 120 for the slow car (my call), and `--params` adds sets as
   before.
3. The Markdown table gets **exits per lap** (all exits over all laps driven in the
   group), the number that says how often the user would have to lift the car.
4. A baseline table (defaults and `params/real_speeds.json`, measured car) in the README's
   tuning section, replacing nothing else.

## Left to the builder

Column order and wording of the table; how the baseline is run (workers <= 4).
