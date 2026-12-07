# Longer, more varied tracks: design

## Why

The random tracks are short (one lap is 1.6-2.2 m on an A0 sheet, a few seconds of
driving) and mostly look alike: 4-7 rounded corners of 15.75-22.5 cm radius. Two things
suffer:

- **Manual driving** in the broadcast window is not fun: the lap is over before it starts.
  Even the traced dark mat (9.4 m) feels a little short.
- **Tuning**: the first tuning run (issue #15) improved the random tracks and the dark mat
  but lost the white board (0/10 lapped vs 7/10). The white board has 13 cm turns and an S
  straight into a hairpin; no training track has either, so the tuner never had to handle
  them.

## Goals

- `long:<n>`: long random tracks for driving, the same number always giving the same track.
  Lap of roughly 15-20 m on a large mat (3 x 4 m), every kind of turn: hairpins,
  S-bends, chicanes, long sweepers, tight corners and long straights.
- Every `long:` track has at least one hairpin and one S-bend (checked, re-drawn if not).
- `random:<n>` (A0, used for training and the benchmark) also gets tighter and more varied
  turns, down to 13 cm radius, so the next tuning run sees white-board-like turns.
- A few named long tracks, picked by hand from the generated ones after a test drive, so
  they are easy to come back to (`--track <name>`).
- Everything that takes a track name (`simulate.py`, `python -m sim.run`, `benchmark.py`,
  the T key in the window) accepts `long:<n>` and the named tracks.

## Non-goals

- No new tuning run here (that is issue #15, run when the user says so).
- No change to the driver.
- No piece-by-piece track builder (option C below).

## Anti-goals

- Tracks that cross or touch themselves, leave the sheet, or have turns tighter than the
  car can take (`check_track` stays the gate).
- Long tracks that are just a bigger oval.
- The white board and dark mat becoming training tracks (they stay held out for the benchmark).

## Approaches

- **A. Extend the random generator (chosen).** Same rounded-polygon generator, with a sheet
  size, more corners, and a per-corner radius drawn from a mix (tight / medium / wide), plus
  a variety check. Many tracks for free (training needs dozens), built on tested code. Risk:
  variety depends on chance, hence the hairpin + S check.
- B. Hand-drawn fixed tracks. The most attractive, but only a handful; does not fix training.
- C. A builder that chains pieces (straight, hairpin, S, chicane, sweeper). Guarantees
  variety, but closing the loop on the sheet without self-crossing is hard; much more work
  and risk.

The user picked A.

## Design

- `generate_track(seed, kind="a0" | "long")` in `sim/generate.py`; `load_track` maps
  `random:<n>` to `a0` and `long:<n>` to `long`.
- **long**: sheet 300 x 400 cm, road width 18-26 cm, mostly the dark-mat style (the user
  liked the first track's look), sometimes white paper. The corners are the outline of a
  random shape grown from 45 cm grid cells: growth mostly extends "arms" of the shape, and
  each arm becomes a hairpin, each dent an S-bend; every corner is moved up to 4 cm so not
  all turns are 90 degrees. Per-corner radius from the same mix as below, capped by the
  room each corner has (half of its shorter side).

  *Changed during building:* the first try (250 x 350 cm, 10-16 corners spread around the
  edge, as for A0) gave laps of only 7-10 m, because a loop around the edge cannot be much
  longer than the sheet's perimeter; 16+ corners mostly failed the crossing check. The
  grid outline gives 13-20 m (median about 16.5 m) with 15-29 corners, in under 0.1 s.
- **a0**: minimum radius 13 cm (was 15); per-corner radius from a mix: 35 % tight
  (13.5-16 cm), 45 % medium (18-30 cm), 20 % wide (35-60 cm), re-drawn when the corners do
  not fit; the rest as today.
- **Variety check** (long only): a hairpin = heading change of at least 150 degrees within
  one corner; an S = two consecutive corners turning opposite ways, at least 60 degrees
  each, less than ~40 cm of straight between them. No hairpin or no S: draw again.
- Start on the straightest place, as now (issue #9).
- **Named tracks**: after the user drives a few `long:` seeds, the ones they like are saved
  as JSON in `sim/tracks/` under a name (like `dark_mat.json`) and added to `load_track`.
- The T key cycles dark mat, white board, the named tracks, then `long:1`, `long:2`, ...
  (instead of `random:`).

## Things that change because of this

- Every `random:<n>` track changes, so the README sentence "the default driver laps 21 of
  random:1..30" and the benchmark's random row are re-measured; the white board / dark mat
  numbers do not change.
- Generation may need more attempts on the big sheet; it must stay fast enough for the
  window (well under a second per track).

## Left to the builder

Exact numbers inside the ranges above, how the variety check measures a corner, the
maximum number of attempts, and the fallback track if nothing fits (today: a stadium).
