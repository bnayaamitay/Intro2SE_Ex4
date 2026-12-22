# One full lap on the real mat: corners and U-turns (#47)

## Why
The car leaves the real pink mat at corners. On the simulator's real_mat with the measured
car and the real settings, 8 runs of 180 s clockwise leave the track 71 times.

## Geometry (measured car, road ~12.4 cm, islands ~6 cm)
- Full lock: right radius ~11 cm, left ~15.5 cm.
- A U-turn around an island needs 2R across: 22 cm to the right, 31 cm to the left. The mat
  gives at most ~28 cm, so U-turns work only as right turns: **drive clockwise** (islands on
  the car's right).
- A right U-turn fits only if the car enters ~2 cm on the road's outer side and starts full
  lock within a few cm of the right moment.
- 90-degree corner, line across the road at turn start (from the lens): right 8.6-16.7 cm,
  left 13.1-19.0 cm.

## Changes (each a parameter, off by default; on in params/real_speeds.json)
1. `corner_turn_left_cm`: the turn distance for a left corner (0 = `corner_turn_cm`).
   Real: right 12, left 16.
2. `corner_out_right_cm`, `corner_out_from_cm`: with a right corner's line across within
   `corner_out_from_cm`, aim this far to the road's left (outer) side. Real: 5 cm from 25 cm.
3. `corner_pre_wheel`: meanwhile steer at most this far (wheel units from center) toward the
   corner; the full-lock turn does the turning. Real: 10. Default 50 (no limit).
4. `corner_done_confidence`: a corner turn ends only on a lane at least this sure.
   Real: DASHES (2). Default ONE_EDGE (1, as today).
5. `corner_done_line_cm`: a line across farther than this does not keep a corner turn going
   (the next corner seen ahead). Real: 14. Default 0 (any line keeps it going, as today).
6. `corner_rest_same_side`: the rest after a corner turn holds back only a turn to the same
   side. Real: true.
7. Real `corner_max_s` 20 (a U-turn at ~13 deg/s takes ~14 s).

## Results (simulator, real_mat clockwise, 8-12 runs of 180 s)
real settings 71 exits in 8 runs; with 1-4, 6, 7: 5 exits in 8 runs; with 5 too: 2 exits in
12 runs (10 clean).

## Not in this change
The dash memory (keep the dashes' offset from the edge when they blur out) comes next, on
the same issue.
