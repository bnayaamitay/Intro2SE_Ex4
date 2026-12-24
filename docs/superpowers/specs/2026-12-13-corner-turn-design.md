# Corner turn (90 degree turns on the real mat)

Part of #40 (stage 2 branch). Short design.

## Why

On the real mat the car misses 90 degree turns (recording `output/car_20261213_214638`, a white
sheet with a straight that ends in a sharp left turn). The lane finder builds the center row
by row from the bottom of the bird's-eye view, so while one edge line still runs up the view
the center runs straight; the turn's dashes cross the view sideways and the rows do not
catch them. The steering point stays on the straight until the corner is under the car
(wheel 16 at frame 868, too late). Before the turn the car is on the inside and the driver
steers it back to the dashes, away from the turn (wheel 68 - 69 before a left turn). And the
car comes in at up to 70 %, while the real car slows about a second after the command.

The turn is possible: the car turns on an 11 cm radius. Turning at full lock when the
center of the road after the turn is 11 cm ahead of the rear axle puts the car on that
center after 90 degrees, cutting about 3 cm toward the inner corner. With the road 12.4 cm
wide and the lens 3.9 cm ahead of the rear axle, that moment is when the far edge line of
the turn (the line across the road) is about 13 cm ahead of the lens: inside the view (it
starts 6.5 cm ahead), so the corner can be seen when the turn must start.

## Approaches

- **Corner detection (chosen).** Find the line across the road ahead and the side where the
  road goes on; at the right distance turn at full lock to that side until the road is
  straight ahead again; and limit the real car's top speed so it is slow at the corner.
- **Follow the road around the bend in the lane finder.** More general, but much more work
  and risk for every other case; left for later.

## The design

1. Lane finder (`driver/lane.py`), switch `corner` (off by default):
   - Rays: 9 columns across the lane ahead (the lane center at the steering point, plus
     -0.4 .. +0.4 road widths); along each, from the bottom of the view up to `corner_max_cm`
     (40 cm), the first pixel of a line (the line mask without the dashes, in view).
   - A corner line: at least 6 rays hit, a straight line through the hits (refit without
     hits farther than 1.5 cm from it) has at least 6 hits and is at most `corner_max_angle_deg`
     (35) from across the road.
   - The side: the same rays 0.6 - 1.2 road widths to each side of the lane; the road goes
     on to the side where at least 60 % of them hit that line (it continues past the lane)
     and the other side at most 30 %. Else no corner.
   - `LaneEstimate` gets `corner_cm: Optional[float]` (forward distance of the line at the
     lane center, from the lens) and `corner_side: int` (-1 left, +1 right, 0 none).
2. Controller (`driver/controller.py`), switch `corner` (the same parameter):
   - When a corner with a side is at most `corner_turn_cm` (14) ahead: full lock to that side
     at `corner_speed` (30 %), until a lane is seen with no corner line and its heading within
     `corner_done_deg` (25) of straight, held at least `corner_min_s` (1.0 s) and at most
     `corner_max_s` (8 s; the real car is slow). Meanwhile the turn memory, the push check
     and the ladder are off (it is our own turn).
   - `speed_max` (100 by default): the top speed in any case.
3. `params/real_speeds.json`: `corner` on, `speed_max` 35.

## Checks

- Unit tests on drawn views: a straight road has no corner; a left and a right 90 degree
  corner give the side and a distance close to the drawn one; a line across the whole view
  with no side (a T or the end of the sheet) gives no side.
- Controller tests: the turn starts at the distance, holds full lock, ends on a straight lane
  with no corner line, and not before `corner_min_s`; `speed_max` caps every frame.
- Replay of `output/car_20261213_214638`: the corner is found at frames 198 - 200 at 13 - 15 cm
  with side left. Then a drive on the mat.

## What it costs if wrong

A line across the road that is not a corner (the end of a sheet, a crossing) with the road
seeming to go on to one side would start a full-lock turn; the turn ends when a straight lane
is found again, at most 8 s later.

## After the first real drive (2026-12-14)

The first drive with the corner turn (`output/car_20261214_171943`) showed the turn
starting too late: the car came into a left corner at about 27°, the side was clear from
17 cm, but from 14 cm the slanted line also seemed to go on to the right, almost to the
car, so the side fell to "none" and the turn started only at 12.5 cm, with the car already
on the outer line. Changes:

- **The side is remembered** (`corner_side_keep_s`, 2 s): the last side seen counts when
  the line is at the turn distance but its side is unclear now. The newest side wins; the
  turn clears it.
- **No side where the line comes toward the car** (`corner_side_toward_deg`, 10°): there
  the line is the edge of the road the car is on (seen in a right bend, where a full-lock
  left turn would have started), not a road going on.
- **The line through the hits** is the line through two hits that most hits agree with,
  so hits on a side edge line (a car at an angle) do not pull it.
- **The real car turns earlier**: `corner_turn_cm` 16 in `params/real_speeds.json`.

On a replay of that drive the left corner now starts at frame 1701 (16.0 cm) instead of
1761, and the false left turn in the right bend (frame 1122) is gone. A replay cannot show
whether the turn makes the corner; that takes a drive on the mat.

## After the second real drive (2026-12-14, `output/car_20261214_175953`)

Most corners were made, but late, and the car left the road for a moment on the way
out. Two causes: the side of a rounded corner was found late (its line across curves
into the outer edge, so the straight line fit through the middle did not reach the hits
past the lane: side found at 16.4 cm though the line was seen from 23 cm), and the turn
started late. Changes:

- **The side follows the line out hit by hit**: on each side, the rays past the lane
  count while each hit is near the last one (from the line's end), not near one straight
  line. "Comes toward the car" (`corner_side_toward_deg`) is now measured on that side's
  own run. On the replay the side is now found at 23.6 cm and 18.9 cm.
- **The real car turns at 18 cm** (`corner_turn_cm` in `params/real_speeds.json`): on the
  replay the turns start 0.9-1.4 s earlier.

Still open: on the straight at the end of that drive the car, steering back to the middle
at speed 35, went past it and over the right edge line, then came back (frames 2385-2505).

## After the third real drive (2026-12-14, `output/car_20261214_182611`, white sheet)

The turns now start in time (17-18 cm, the right side), and the first one was made. Two
others ended after 2-3 s, with the car turned only 30-40° (at 30 % it moves ~3 cm/s, a
quarter turn takes ~6 s): one frame with no line across and a lane heading straight was
enough, though that lane was a single line read 15-17 cm off to the side. The car then
steered toward it and off the sheet; once a new turn the other way started at once.
Changes:

- **The turn ends on the road straight ahead and near**: the steering point at most
  `corner_done_cm` (4 cm) to the side, for `corner_done_frames` (3) frames in a row.
- **A rest after a turn**: no new corner turn within `corner_rest_s` (2 s) of the last one
  (the car still sees its own corner's lines).

On the replay those two turns now hold on to the end of their time; the first still ends
at 6.5 s, on the road.

## After the fourth real drive (2026-12-14, `output/car_20261214_184704`)

Two corners made on their own; at 30 % a quarter turn takes the car 7-8 s, so the 8 s
limit cut one turn at 33° from the road, and the speed table's 20 % in tight curves is
about a standstill on the real car. In `params/real_speeds.json`: `corner_max_s` 11 and
the speed table's floor 25 %.

The corner the car left the mat at (frame 1230) was found at 16 cm, no sooner: before
that the outer line was the outer edge of the bend before the corner, curving down to the
car, not a line across. The car was already on that outer line in the bend. Joining the
far line's broken dots (a closing before the long-line test) found it 6 frames sooner
(0.5 cm), so it was not kept. Processing is not slow (23 ms a frame, 15 frames a second).

## After the fifth real drives (2026-12-14, `output/car_20261214_190834`, `..._190939`)

- **Slow before the corner** (`corner_slow_cm`, 30 cm): a line across that near, its side
  known or not, caps the speed at `corner_speed`, and keeps it so for `corner_side_keep_s`
  after it was last seen. On the white sheet (190834) the line was seen from 32 cm at 35 %,
  its side only from 16.9 cm (there the outer line runs along the whole sheet edge, so it
  goes on both ways); the replay now slows from frame 645.
- **Sharp bends: not fixed.** In a sharp bend that ends at the mat edge (190939, frames
  590-645) the far part of the outer line, where the road turns, is thin and faint and
  breaks into dots in the line mask; the edge lines keep only its near, still straight part.
  So the lane goes on straight and no line across is found, and the car drifts out. Tried
  and not kept: joining the dots (corner found 0.5 cm sooner), counting the dots as hits
  (more false corners, lost a good one), line_diff_threshold 45 (better on the mat: lost
  frames 99 -> 32 and that corner found 2 s sooner; worse on the white sheet: false corners,
  fewer both-edge frames).

## After the sixth real drive (2026-12-14, `output/car_20261214_193844`)

- **A line threshold only for the far rows** (`line_far_threshold`, `line_far_from_cm`,
  `line_far_cm`; off by default). The pixel threshold goes down linearly from
  `line_diff_threshold` at `line_far_from_cm` to `line_far_threshold` at `line_far_cm` and
  beyond, so a thin, faint far line stays whole while the near rows (where the floor and the
  sheet edge are) keep the strict threshold. Real car: 45, from 10 cm to 18 cm. Over six
  replayed drives the lost frames go down or stay (175953: 381 -> 304, 184704: 99 -> 43,
  190834: 29 -> 20), and the sharp-bend corner in 190939 is found at frame 641 (14.5 cm)
  instead of 673.
- **No hooks in the center line** (`poly_line_span_cm`, off by default): a center fit
  through points that span less than this, along the road, is a straight line, not a
  parabola; a quadratic through a 2-3 cm piece bent the drawn line and the steering point
  sideways. Real car: 6 cm. Hooks (|curvature| > 0.25 with a span under 6 cm) in normal
  driving: 25 -> 2, 19 -> 1, 8 -> 1, 18 -> 0 (184704, 190939, 193844, 182611). The lost
  frames and the turns stay as they were, apart from frames where the car was already lost.
- **Not changed:** the steering point's side jumps (a few per drive) come when the car is
  already in trouble (turn memory, full lock); they are a symptom, not a cause.

## After the seventh real drives (2026-12-14, `output/car_20261214_202444`, `..._202613`)

The car is meant to drive on the dashed center line (the road's middle), but at the nearest
row it was 0.5-2 cm from the middle with both edges in view, 2-4 cm right of the dashes
with the dashes in view, and anywhere from 5 cm left to 7 cm right with one edge in view
(about half the frames): there the middle is guessed as the edge plus half the road width.

- **Dashes first** (`dash_first_rows`, off by default; real car 3): where the dashes and one
  edge are seen in the same rows (at least this many), the dashes' median distance from that
  edge replaces half the road width in the rows that have only the edge, so the center line
  goes through the dashes and on along the edge. Leaving the one-edge rows out instead was
  tried and dropped: often a single short dash is in view, and too few points were left
  (lost frames 34 -> 69 in 182611). On the replays the rule moves the line in 25-40 % of the
  frames, by about 1 cm (up to 2-3 cm); lost frames and turns stay as they were.
- **Why the dashes are often missed:** in one-edge frames a dash piece is often in the near
  window, but in about half of them it is more than 1.8 cm from the guessed middle, outside
  the dash search band (`center_band_frac` 0.15 of a 12 cm road).
  Widening the band (0.25, 0.3) finds more dashes but moves turns both ways (some sooner,
  some lost), so it is not changed.
- **No steering bias:** with both edges in view the car is within 0.5 cm of the middle and
  the wheel is ~50 on a straight. The offsets seen with the dashes only are both ways
  (+2.8 cm, -4.2 cm on straights) and come when the car is already off its line and steering
  back: a symptom, not a cause.
- **The turn is slow:** from the room's shift in the video, the car turns 7-12°/s at full
  lock and 30 % (left 6-8°/s, right 9-13°/s), so a quarter turn takes 8-12 s. Two right
  turns overshot to 110-128°, and a left one (202444, frame 876) kept turning for 11 s with
  the road 6-8 cm to its outer side and its heading under 25° (the car ended on the inner
  side, and "straight ahead within 4 cm" never came).
- **Ending with the road to the outer side** (`corner_done_out_cm`, `corner_done_out_s`;
  off by default; real car 10 cm after 5 s): the turn may end with the steering point up to
  this far to the turn's outer side, but only after that long in the turn. Early in a turn
  the car cannot have turned enough, and a lane read 9-10 cm out there was a misreading
  (202444, frame 556); the misread lane of the third drive was 15-17 cm out. On the replays
  only the turn at 876 changes: 218 -> 134 frames.

## After the drive of 2026-12-23 (`output/car_20261223_191311`)

At the first right corner the car turned left at full lock and left the mat. The corner turns
more than 90 degrees as the car stands, so its line across came 16-26 degrees toward the car on
the right, and "no side where the line comes toward the car" (10 degrees) took the side away in
all 28 frames. The turn then went by the far point's last side (`corner_side_from_far`), and the
far point was wrong: behind the corner the path followed a joint between floor tiles to the left.
In the three clean laps before it (`output/car_20261223_144744`) the far point was wrong at the
same corner too; there a few frames of the line still named the right side.

- **The line's side holds in a sharp corner:** where the line comes toward the car on one side
  only, and the road's own edge closes the other side (and not this one), the road can only go
  on here. Before the 40 corners of seven real drives the correct side is named in 445 frames
  instead of 253, the wrong one in 5, as before. All the new frames are at right-hand corners;
  the mirrored case is checked by drawn scenes only.
- **Tried and dropped:** only a bigger limit (25 or 40 degrees) named the wrong side in 4-7 more
  frames; without "on one side only", a round outer edge seen from the middle of a turn named the
  wrong side in 60 frames of run 144744 (in the turn, where the side is not used).
- **The way into the corner:** where the line names the side, the car moves to the corner's outer
  side, not to the inner side with the far point (144744, 119-122 s: the wheel at 54 down to 35
  instead of 80-94). A replay follows the recorded car, so what this does to the turn itself is
  for the next drive to show.
- **Not changed:** where the line names no side, the far point's last side still decides
  (`corner_side_from_far`), and the path can still follow a joint in the floor behind the mat.

## After the drive of 2026-12-23 in the hallway (`output/car_20261223_230502`)

The first right corner, where the drive before it left the mat, was driven right, and so were the
first right U-turn and the left corner after it. The car then left the mat at the second left
corner. The drive was without key C: the camera stood 4.7 rows and 1.6 degrees off the default
mount. A replay with the measured mount loses the same corner, so the mount is not the cause.

- **The cause:** the hallway's ceiling lamps mirror in the glossy marker, and 6-7 cm of the road's
  right edge came as near the road's color as half the threshold. The piece left near the car
  (4 cm) was as short as a dash, so the neighbouring road's line became the right edge, the lane
  jumped there, and the line across the corner was not found.
- **Broken lines are mended** (`mend_gap_cm`, off by default; real car 9 cm): two pieces of a line
  that go on from one another are joined where the line is still seen between them, darker than
  the road at both its sides along 85 % of the gap. Joining by distance alone does not work: the
  mat's dashes are 2-5 cm long and 1-4.5 cm apart. Near the car the road between two dashes looks
  like a line along 80 % of the gap at most (1025 gaps). Far ahead dashes blur into each other, and
  two were joined in 16 frames of three drives, so one of the two pieces must be longer than any
  dash (5 cm): all 35 mended frames of the failed drive have one. A mended line is never one of
  the road's dashes, however short, and whether it is darker or lighter than the road is each
  piece's own matter (strips of lamp light beside the lines decided it for the whole picture
  before). It takes 1.4 ms a call, twice a frame.
- **A far line names no side** (`corner_side_max_cm`, off by default; real car 26 cm): with the
  measured mount, the mat's far border and what stood behind it, 33-36 cm ahead, named the right
  side for the left corner, and outvoted its own line. In seven drives the side named was wrong in
  12 of 409 frames up to 26 cm, and in 5 of 15 from 26 to 30 cm.
- **A U-turn is one also when its tip has just left the view** (`uturn_keep_s`, off by default;
  real car 0.5 s): in 3 of 12 U-turns the tip's memory let go of the island's tip 0.30-0.43 s
  before the full lock (the camera had last seen it 2.1-3.7 s before), so the turn ended at a
  corner's 150 degrees. The car came out on the outer line and crept
  on for 8 s (2-4 s in the good laps). A tip the car has passed counts only when it was seen in 10
  frames: these three in 25-53. Just out of the first left corner, the second one's inner edge met
  the lens's dark corner and looked like a tip in 3 frames of two drives, and was remembered until
  the lock; as a U-turn, that corner could have gone on to 195 degrees.
- **The far point's side is voted** (`corner_side_votes`, as the line's side already was): with the
  lines mended, run 20261222_193052 would have turned right at a left corner. Its line across was
  found but named no side, and one odd frame of the far point (9 cm to the right) counted more than
  the 15 before it (6-10 cm to the left). The vote goes over the last 0.5 s, not 2 s as the line's:
  just after a turn the older frames still see its own side (over 22 recordings, 17 wrong of 215
  frames instead of 34).
- **What the replays show:** in this drive the second left corner is turned left, with the default
  mount and with the measured one. In the three clean laps (`output/car_20261223_144744`) all the
  turns stay, some of the left ones 0.4-1.1 s sooner (17 cm from the line instead of 16). A replay
  follows the recorded car, so the turns themselves are for the next drive to show.
- **The window says when C was not pressed:** Auto drives all the same, with a notice.
