# Pink hand-drawn boards: design

## Intent

The real race is expected on about 10 hand-drawn tracks. Some are on light pink boards, some
on boards of about 100 x 70 cm, and the lines are most likely dark. The simulator only has
dark mats and white A0 sheets, so the driver has never been tested on such boards. Add these
boards to the simulator, run the driver on them and fix what fails, before the real race.

## Goals

- A new random track kind, `board:<n>` (the same number is always the same board):
  - the board is 70 x 100 cm once sized for the car;
  - 1 in 2 boards are light pink in different shades, the others white;
  - lines are hand-drawn with ink, as on the white sheets today (mostly black, some blue,
    red or green), with wobble and uneven thickness;
  - 3 in 4 boards have a dashed center line, the others have none;
  - the road is 15-24 cm wide;
  - the floor around the board is dark, tiles or wood, as for the other tracks;
  - the tightest turn is sized from the car's turning circle, as for the other tracks.
- The benchmark gets a `board` group of 20 boards.
- Run the driver on 40 boards (one lap, seed 0) and investigate every kind of failure.

## Non-goals

- Changing `random:<n>`, `long:<n>` or the traced tracks: the tuner's training tracks and
  the benchmark's earlier groups must stay comparable with earlier results.
- Adding boards to the tuner's training set (a later decision, once the failures are known).

## Approaches

1. **A new kind `board:<n>` (chosen).** It leaves the existing tracks untouched.
2. **A pink paper color mixed into `random:<n>`.** It is less code, but it changes the
   training tracks and breaks the comparison with earlier tuning runs.

## Design

- `Track` gets `center_line: bool = True`, stored at the end of the fields. `scaled()` and
  the start-on-straight step keep it.
- `sim/draw.py`:
  - a new style, `pink_paper`, drawn by the same function as `white_paper`, but with a
    light pink base color: about BGR (193-230, 182-220, 245-255), lighter or darker;
  - the dashes are drawn only when `track.center_line` is true.
- `sim/generate.py`:
  - a new kind `board`. Its sheet is 70 x 100 cm and its road 15-24 cm once scaled for the
    car, so the unscaled values are divided by `SIZE_FOR_CAR`. It has 4-6 corners, the same
    corner bands as A0, and a minimum lap that suits the smaller board;
  - its random numbers come from their own seed stream (`[seed, 2]`), and the style and the
    center line are drawn only for boards. So `random:<n>` and `long:<n>` give exactly the
    same tracks as before.
- `sim/track.py`: `load_track("board:<n>")`, and `TRACK_NAMES` lists it.
- `sim/benchmark.py`: a group `board` with `board:2000` ... `board:2019`.

## Tests

- `random:7`, `random:2000` and `long:3` are identical to before: the point and width sums
  are recorded now and checked.
- Over boards 1-40:
  - each passes `check_track`;
  - the sheet is 70 x 100 cm (±0.5);
  - the widths are within 15-24 cm (±0.5);
  - both styles occur, with about half `pink_paper`;
  - both center line options occur, with about 3 in 4 having one.
- A `pink_paper` texture's board pixels are pink: red at least 20 above green and above blue.
- A board without a center line has no ink on the center line, and one with it has.
- The benchmark has the `board` group with 20 boards.

## Left to the builder

- The exact pink range and the minimum lap length of a board.
