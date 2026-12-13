# Real car: a speed floor, and both edges near the car (issue #39)

## Why

On the first drive on the pink mat (recording `car_20261213_115842`, 90 s) the driver never
lost the road, but the car hardly moved:

- It sent 15 % for most of the drive and 25 % for most of the rest. At 15 % the car stood
  still (66-81 s: the frames barely change); at 25 % it crawled. Only at 31 s, at 69 %, did it
  really drive. Speed maps linearly from `0x80` (stop) to `0xA0` (100 %), so 15 % is `0x84`.
- The speed stays at those caps (`cap_one_edge` 15, `cap_dashes` 25) because the lane finder
  reports BOTH_EDGES in only 1 % of the frames (replay with `--camera car`: DASHES 49 %,
  ONE_EDGE 49 %, LOST 0 %).

The bird's-eye view is right: 12 cm ahead the road measures 12.2-12.7 cm with the dashes in
the middle. The cause is the view near the car. The car drives on the dashes, so each edge is
about 6.2 cm to its side; the camera (3 cm high, ~93° wide) sees only about ±7 cm at 7 cm
ahead. In the rows 6.6-9 cm ahead the right edge sits at the border of the picture and is not
found, but `_missing_edges_out_of_view` does not call those rows blind (its margin is
`max(3 px, 0.1 W)`), so they vote DASHES, and the frame's confidence is its worst voting row.
Example, 35 s: rows 9.6-12.1 cm are BOTH_EDGES, rows 6.6-9.1 cm are DASHES -> the frame is
DASHES.

Also seen: the learned road width started at 18.5 cm (the edge paired with the next road's
line) and took ~30 s to settle on 12.4 cm.

## Goals

- Every positive speed the driver sends moves the real car.
- Rows whose missing edge would fall at the border of the view do not vote, so a frame with
  both edges seen where they can be seen is BOTH_EDGES.

## Non-goals

- The sheet's border taken as an edge (seen before the recording; noted on #39). It needs a
  recording of it first; then `edge_check = "learned_far"` from #37 is the first candidate.
- Raising the speed caps or the top speed (`SPEED_MAX_BYTE`).
- Driving in a lane instead of the middle of the road.

## Anti-goals

- No change to the simulator's motion model: the floor is in the car's byte mapping only.
- No regression in the race benchmark (weighted mean down by more than 0.05, or a group's mean
  exits up by more than 0.2) or in the push benchmark.

## Approaches

**Speed** (the user picked A):
- A. A floor in `speed_to_byte`: a positive speed maps linearly from a measured floor byte to
  `SPEED_MAX_BYTE`; 0 stays `0x80`. Fixes driving, search and rewind at once.
- B. Higher caps for the car only: does not help the search or the rewind (15 %).
- C. A higher `SPEED_MAX_BYTE`: scales the whole range, the top speed too.

**View** (the user picked A):
- A. Widen the out-of-view rule: a missing edge counts as out of view when the band where it
  could be (its expected place ± a margin that covers the line and the error of the expected
  place) is not fully in view. The margin becomes a parameter, chosen by measurement.
- B. Take the confidence only from rows far enough for both edges to show: a fixed distance
  that fits one road width.

## Design

**Speed floor (core/controls.py).**
- `SPEED_FLOOR_BYTE`: the smallest throttle byte that starts the car moving on the mat,
  measured by the user (Manual, short taps on `W`, reading the speed gauge: percent `p` in
  today's mapping -> byte `0x80 + p * 0x20 / 100`, rounded up). Until it is measured, the value
  from the recording: 25 % -> `0x88`.
- `speed_to_byte`: speed `s > 0` -> `SPEED_FLOOR_BYTE + s * (max_byte - SPEED_FLOOR_BYTE) /
  100`; `s == 0` -> `0x80`. Reverse (only with `allow_reverse`) gets the mirrored floor
  (my call: the rewind runs at the same low speeds; reverse is still unchecked on the car).
- The window, the overlay and the CSV keep showing percent.

**View near the car (driver/lane.py).**
- `_missing_edges_out_of_view` uses a margin of `blind_margin_frac * W` (new parameter,
  today's value 0.1) instead of the fixed 0.1.
- The value is chosen on the recording and the benchmarks: the smallest margin that lifts
  BOTH_EDGES on the replay, with no regression in the race and push benchmarks. A larger
  margin hides real trouble (a missing edge in view), so the smallest that works wins.
- The slow start of the learned width is looked at; fixed here only if it is a small change,
  otherwise written up on #39.

## Done when

- `speed_to_byte` tests: 0 -> stop; the smallest positive speed -> the floor; 100 -> max;
  monotonic; reverse mirrored, and none without `allow_reverse`.
- A lane test: an edge near the border of the view in the near rows does not lower BOTH_EDGES.
- The recording replayed before and after: the share of BOTH_EDGES, DASHES, ONE_EDGE, LOST.
- Race and push benchmarks: no regression.
- README: the floor, how to measure it, and the new parameter.

## Left to the builder

The exact test images, where the parameter sits in `Params`, and the grid of margin values.

## Revision 1 (2026-12-13): the view part is dropped

Measured on the recording, the premise explains only a small part:

- Replay by `blind_margin_frac` (BOTH_EDGES / DASHES / ONE_EDGE, LOST 0 % for all): 0.1 1/49/49 %;
  0.15 1/57/41 %; 0.2 2/54/44 %; 0.25 3/37/60 %; 0.3 8/33/59 %. No value lifts BOTH_EDGES
  clearly, and ONE_EDGE grows.
- Only 26 % of the frames have any row with both edges within `near_window_cm` (18 cm); the
  nearest such row is 8-11.6 cm ahead. On this mat (12.4 cm road, tight turns, camera 3 cm
  high, the car on the dashes) most frames do not show both edges: DASHES / ONE_EDGE is the
  honest state, not a lane-finder error.
- From a fresh start (width unknown) a short piece of an edge seen only 9.6-12 cm ahead is
  taken as a dash, which is why the learned width settles slowly.

The user chose to drop the view change (no `blind_margin_frac`) and keep the speed floor.
Next: a drive with the floor and a measured `SPEED_FLOOR_BYTE`; the speed caps for the car
are decided from that drive, not before.
