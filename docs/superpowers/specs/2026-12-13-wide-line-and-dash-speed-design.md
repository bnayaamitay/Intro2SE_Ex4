# The wide line in tight turns and speed on hand-drawn dashes (#40, stage 2)

**Status, 2026-12-23:** the wide line, the sure curvature and the loop memory were removed: no
parameter file turned them on. The shift to the outside before a turn stays, for the far point
([2026-12-22-classic-far-point-design.md](2026-12-22-classic-far-point-design.md)).

## Why

On the real pink mat (`real_mat`) the driver gets stuck at the bottom-right hairpin in
every simulated race, 30-43 % into the first lap. On narrow boards it is stuck in 70-100 %
of the races. The hairpins have a center-line radius of about 11 cm (tighter spots of
6-8 cm where the lines were drawn by hand), and the car turns no tighter than about 11 cm
(`car_specs.MIN_TURN_RADIUS_CM`, at the rear axle). On the center line these turns are at
or beyond what the car can do.

On the real car, in the recording `car_20261213_143821`, the driver saw only the dashed
center line, or only one edge, in 80-95 % of the frames. With dashes only, the speed is
capped at `cap_dashes` (25 %), which is a crawl, and the curvature read from the wobbly
hand-drawn dashes is about 1/40 cm on straights that read about 1/300 cm from both edges.

The goal is the fastest lap with the fewest exits: get through the mat's hairpins, and
drive faster where the dashed line is steady.

## Goals

1. **A curvature estimate that hand-drawn wobble does not move.** Only the part of the
   bend that is larger than the uncertainty of the fit counts.
2. **A higher speed cap when the dashes are steady.** The cap with dashes only starts at
   40 % and rises gradually while the dashed line stays steady.
3. **The wide line in tight turns.** (a) When a tight turn shows up ahead, steer toward
   the outside of the road and stay there through the turn. (c) After the first lap, a
   memory of the loop's turns lets the car move to the outside before the turn comes into
   view.

Built and measured in this order (1, 2, 3a, 3c): the wide line and the cap both read the
curvature, so it is fixed first.

## Non-goals

- The seam between the sheet and the floor, and `edge_check` (stage 3). The outer edge
  line is about 2 cm from the sheet edge, so the wide line brings the car close to the seam;
  stage 3 deals with that.
- A full racing line (outside, apex, outside). In a 90-degree corner it would give a much
  wider arc (about 35 cm against about 14 cm on the outside), but that is speed, not
  getting through: 14 cm is already wider than the car's 11 cm. Possible later.
- `cap_one_edge` and the other tuned values stay as they are. The speed table changes
  only through the measurement below (its straight row at 80).
- No commands to the real car; the user drives it.

## Numbers that bound the design

- Road 11.5-13.3 cm wide (mean 12.4), car 3.0 cm wide: the car's center can move about
  3-4 cm from the road's center toward the outside and keep its wheels inside the edge
  line (0.6 cm thick).
- In a hairpin (180 degrees), staying on the outside is the widest arc possible: radius
  about 11 + 3.5 = 14.5 cm. In the hand-drawn tight spots, about 10-12 cm: borderline.
- Moving 4 cm sideways takes about 13-20 cm of travel; the camera sees a tight turn about
  14-17 cm ahead. So (3a) alone may start the move late, which is why (3c) exists. (3c)
  helps from the second lap only; the car is stuck in the first lap today, so (3a) must
  get it through on its own, or at least further.

## Approaches (chosen by the user)

**Curvature.** (Chosen) Subtract the fit's uncertainty from the bend. Rejected: a fixed
threshold below which a bend counts as straight (cuts real gentle turns, and does not
follow how much the line actually wobbles); longer smoothing over frames (slow to see a
real turn, which the wide line needs early).

**Speed cap.** (Chosen) A cap that rises while the dashes are steady. Rejected: simply a
higher fixed cap (dashes-only frames also come in unsure moments, like the exit of a turn);
a cap from how far the dashed line is seen (depends on the lane finder's insides).
The user asked that the cap start from 40 % rather than 25 %.

**Wide line.** (Chosen) Shift the steering point toward the outside (3a), plus the loop
memory (3c), the user's choice to combine both. Rejected: planning a racing line over the
visible road (the camera sees about 30 cm ahead and the plan would change every frame; no
gain in hairpins).

## Design

### 1. The sure curvature (driver/lane.py)

Today the curvature is the circle through three points of the fitted center curve
(degree 2), from the steering point to the speed look-ahead, after smoothing over frames.

- The same fit, done with its covariance, gives the uncertainty of the bend term. The
  curvature used is `max(0, |curvature| - curve_sure_sigmas * sigma)`, where sigma is
  the uncertainty of the curvature from this frame's fit. With few points (too few for a
  covariance) the uncertainty is taken as large, i.e. the bend counts as 0, unless the
  "road goes on sideways" march (`extra`) shows a turn, which stays as it is today.
- `curve_sure_sigmas` (new parameter, default chosen by measurement, about 2); 0 gives
  today's behaviour exactly.
- The lane estimate also carries the raw curvature and the side of the bend (+ right,
  - left) for the wide line (see "Calls made after the builder check").

### 2. The steady dashes cap (driver/controller.py)

- A frame is **steady** when the lane is at DASHES or better, the road width is known, and
  since the previous frame the steering point moved sideways by at most `steady_shift_frac`
  of the road width and the heading changed by at most `steady_heading_deg`.
- `steady_frames` counts steady frames in a row; any other frame resets it to 0.
- The cap for DASHES frames: `cap_dashes` (now 40) until `steady_min_frames` steady frames
  in a row, then it rises by `cap_dashes_rise` per steady frame up to `cap_dashes_top`
  (the user allows up to 70-80; default 70, the speed table's top: on a steady dashed
  straight the car then drives as it does with both edges in view. A top above 70 does
  nothing unless the table's straight row is raised too). A non-steady
  frame drops it back to `cap_dashes` at once. BOTH_EDGES has no cap, as today.
- The measurement compares `cap_dashes` 25 and 40 as the starting value; if 40 brings more
  exits, the numbers go back to the user before the default is set.

### 3a. The wide line (driver/controller.py)

- When the curvature ahead (with the wide line's own uncertainty factor) is at least `wide_min_curvature` (about 1/35 cm), with a
  known road width, the steering point is moved toward the outside of the bend,
  perpendicular to the road at that point, by
  `offset = ramp * max(0, (road_width - CAR_WIDTH_CM) / 2 - wide_margin_cm)`, where the ramp
  goes from 0 at `wide_min_curvature` to 1 at `wide_full_curvature` (about 1/15 cm).
- The shift holds through the turn while the bend stays on the same side, and returns to
  the center gradually (at most `wide_return_cm` per frame), so the steering point never
  jumps. It also does not jump in: the offset changes by at most `wide_step_cm` per frame.
- A bend on the other side (an S-bend) moves the shift to that side through the same rate
  limit.
- Off while the lane is lost, in the turn memory and in the lost-lane ladder (those keep
  their own commands). `wide_line` (on/off) switches the whole feature.

### 3c. The loop memory (new module driver/loop_memory.py, used by the controller)

- **Recording.** Each tight turn the car drives is recorded as (side, tightness, distance
  driven since the previous tight turn). Distance is summed from our own commands
  (speed % times time), in "command units": the real car's speed per % is not measured,
  but the same unit is used on every lap, so the scale cancels out.
- **The loop.** When the turns recorded since the start repeat (the last turns match the
  first ones in side and order, and the distances agree within `loop_tolerance`), the
  loop is known and the memory knows which turn comes next and how far it is.
- **Using it.** When the next known turn is tight and is within `loop_prepare` distance,
  the shift of 3a starts toward its outside, before the turn is in view. When the camera
  sees the turn, 3a takes over as usual.
- **Forgetting.** The memory is dropped and learned again after an exit (the lost-lane
  ladder), a push, `forget_motion` (manual driving), or a mismatch: a predicted turn does
  not come within the tolerance, or an unpredicted tight turn comes.
- `loop_memory` (on/off).

### Parameters

All new values go in `driver/params.py` with JSON validation like the existing ones. Each
part has a switch, so each one can be measured alone. A part is on by default only if the
measurement shows that it helps on `real_mat` and narrow boards without making the board
group worse.

## Measurement

After each part, with at most 4 sim workers:

- `python -m sim.floors` on `real_mat`, `narrow` and `board`, compared with the stage 1
  baseline (the re-run with the same paper on every floor). For 3c, laps 2 and later matter.
- Replaying the recording `car_20261213_143821` through the driver: the curvature on
  dashes-only straights and the speed reached.
- Asked by the user: the speed table's straight row at 80 instead of 70 (with
  `cap_dashes_top` 80), measured after part 2. If it brings no more exits and no fewer
  laps, it is proposed to the user as the new default.

Success: on `real_mat` the car gets past the bottom-right hairpin, and the stuck share
falls; on narrow boards more laps and fewer stuck races; on boards no fewer laps and no
more exits (within the noise of the baseline).

## Calls made after the builder check

- **The wide line reads its own curvature.** A hairpin coming into view gives few points,
  often from one edge, so the sure curvature of part 1 may stay near 0 just when 3a must
  start. The lane estimate carries the raw curvature, the sure one and the bend's side;
  the speed uses the sure one, and 3a uses its own factor `wide_sure_sigmas` (default
  smaller than `curve_sure_sigmas`, 0 allowed). Part 1 is tuned on straights; 3a is tuned
  on turns, separately.
- **3c is built even if 3a alone does not get through the hairpin**, because the user chose
  both. It is measured in "marshal" mode (the race puts the car back on the road, so there
  are laps 2 and later); `sim.floors` gets a `--mode` option for that.
- **Deciding a default.** Parts 1 and 2 aim at dashes-only frames, which may be rare in the
  simulator: a clear gain on the recording replay with no more exits and no fewer laps in
  the simulator is enough. Floors: `beige_wood` and `light_wood` (the real floor in two
  lights) weigh most; the others must not get clearly worse. Mixed results go to the user
  with the numbers before the default is set; the work goes on to the next part with the
  undecided part switched off.
- **The baseline** is the stage 1 re-run that is running now (`output/floors_v2.md`, after
  the fix that keeps the paper the same on every floor), plus a marshal-mode run of
  `real_mat` and `narrow` for 3c. If the new baseline differs from the numbers above (for
  example a different stuck share), the work goes on and the design's numbers are updated.

## Left to the builder

- How the covariance is computed (numpy's `polyfit(..., cov=True)` or by hand), and the
  exact "too few points" rule.
- The initial values of the new parameters, within the ranges above; the final defaults
  come from the measurement.
- The tightness classes and the matching rule of the loop memory, as long as it forgets
  in every case listed above.

## Revision 1 (after the first measurements, 2026-12-13)

Measured on `light_wood` and `beige_wood`, laps in 60 s (real_mat | narrow | board):

| Set | light | beige |
|---|---|---|
| current driver | 0.34 \| 1.33 \| 5.06 | 0.29 \| 1.06 \| 5.26 |
| 1: sure curvature (2 sigmas) | 0.28 \| 1.12 \| 5.06 | 0.38 \| 1.76 \| 5.06 |
| 2: steady dashes cap, from 25 | 0.28 \| 1.15 \| 4.48 | 0.36 \| 1.41 \| 4.67 |
| 2: steady dashes cap, from 40 | 0.30 \| 0.53 \| 4.58 | 0.29 \| 0.94 \| 4.95 |
| 3a: wide line alone | 0.30 \| 0.73 \| 4.59 | 0.27 \| 0.83 \| 4.52 |

With all parts together, up to half of the board races ended off the road. In marshal mode
the loop memory gave nothing: the car rarely finishes a lap. On the recording, part 1 does what
it should: the median curvature on dashes-only frames fell from 0.020 to 0.000.

Two findings from frame-by-frame traces:

- **On the real mat the first exit is on a straight, not in a hairpin.** After the first corner
  the car speeds up to 70 % on a straight (BOTH_EDGES, curvature about 0). The wheel then swings
  from 100 to 35 and back to 66 over about 1.3 s, and the car leaves the 12 cm road. The current
  driver and the wide line behave alike there. The first failure is stability at speed on a narrow
  road. This is also why every speed increase costs laps.
- **On the outside of a turn the inner edge leaves the camera's view.** The camera sees only a
  few cm to each side, so the lane falls back to one edge, which it misreads: a hard left wheel
  in the middle of a right turn.

**Decision (the user, 2026-12-13):** first, a steering point that moves farther ahead as the car
goes faster (part 0 below). Parts 1-3 stay in the code, switched off, and are measured again on
top of part 0.

### 0. Look-ahead that grows with speed (driver/controller.py, driver/driver.py, driver/lane.py)

- Pure pursuit with a fixed 9 cm look-ahead over-corrects at speed. The steering point's
  distance becomes `min(steer_lookahead_max_cm, steer_lookahead_cm + steer_lookahead_per_speed_s * v)`.
  Here `v` is the speed in force (the last command, forward only, in cm/s at the car's nominal
  top speed).
- Only the steering point (`LaneFinder._target`) moves. The lane's confidence rows, the near
  window and the curvature keep `steer_lookahead_cm`.
- The controller computes the distance. The driver hands it to the lane finder before each
  frame.
- Parameters: `steer_lookahead_per_speed_s` (seconds; 0 = off, today's behaviour) and
  `steer_lookahead_max_cm` (default 25).
- On the real car, the speed per % is not measured (83 cm/s at 100 % comes from a review). The
  real drive checks that scale.
