# Narrow boards, the real mat and more floors (#40, stage 1)

## Why

On the real pink mat the driver left the road at the first sharp corner and then
followed the seam between the sheet and the floor. Before any driver change we need a
simulator that shows these failures, and numbers for the current driver on it.

The mat (measured from an overhead video, rectified as 100 x 70 cm): the road is about
12 cm wide, the outer edge line is about 2 cm from the sheet edge, the hairpins have a
center-line radius of about 10 cm and the outer corners 9-10 cm. The car turns no
tighter than about 11 cm (`car_specs.MIN_TURN_RADIUS_CM`), so these turns cannot be
driven on the center line. The simulator never makes a turn tighter than
`TIGHTEST_TURN_CM` (about 13.8 cm), so it has never tested this.

The track may lie on other floors too, so every track is also measured per floor.

## Goals

- A new generated kind, narrow boards, like the existing boards but with 12-15 cm roads,
  turns down to 9.5 cm (center line) and corners close to the sheet edge.
- A copy of the real mat as a fixed track, at its real size.
- More floors: the real floor as the camera sees it, and other common ones.
- Any track on any floor, so floors are compared on the same tracks.
- A measurement of the current driver: narrow boards and the real mat, per floor.

## Non-goals

- No driver change (stages 2 and 3).
- The existing kinds, tracks and benchmark groups give the same tracks and numbers as
  before (same seeds, same floors).

## Approaches

1. **New kind, new floors and a floor override beside what exists (chosen).** The
   existing benchmark stays comparable.
2. Widen the existing board kind to narrow roads: simpler, but the board benchmark
   changes and old numbers can no longer be compared.
3. Only the real mat: fastest, but tests one board, not the family.

## Design

**Floors** (`sim/draw.py` `FLOORS`, drawn by `_floor`):
- `light_wood`: the real floor as the camera sees it. Sampled from the floor recordings
  of 2026-12-13: median BGR about (112, 116, 112), texture spread about 14. Drawn with
  faint plank lines and grain noise.
- `grey_wood`: darker grey planks.
- `dark_carpet`: dark, fine noise, no lines.
- `light_tiles`: light tiles with grout lines.
- The existing `tiles`, `wood` and `dark_mat` stay as they are. The library validates
  floors against `FLOORS`, so saved tracks may use the new ones.

**Floor override:** `load_track("<name>@<floor>")` loads any track and puts it on that
floor (an unknown floor is an error that lists the floors). It works wherever a track
name is accepted: scenarios, the benchmark, the command line.

**Narrow boards** (`sim/generate.py`, `narrow:<seed>`):
- Own seed stream, so no existing track changes.
- 70 x 100 cm sheet at real size: the track is not scaled to the car.
- Road width 12-15 cm (with the usual +-15 % profile), sheet margin 2 cm.
- Corner radii (center line): tight 9.5-12 cm, medium 14-25 cm, wide 30-45 cm.
- Pink or white and center line shares as for boards.
- The floor is drawn from all seven floors.
- `check_track` with a 9.5 cm minimum radius and a 2 cm margin.

**The real mat** (`sim/tracks/real_mat.json`, name `real_mat`): traced from the
rectified overhead image as control points of the center line, in driving order. Pink
paper, light_wood floor, 100 x 70 cm, road 12.4 cm, loaded at its real size (not
`fit_to_car`).

**Measurement:**
- Benchmark groups `narrow` (`narrow:2000..2019`, seed 0) and `real_mat` (seeds 0..9).
- A floor sweep, `python -m sim.floors --workers 4`: the narrow and real-mat groups, and
  the existing board group, on each floor. It prints one table: per floor and group,
  mean progress, exits and stuck races.
- At most 4 workers.

**Expected result:** the current driver fails the tight turns on narrow boards and on the
real mat, on every floor. The numbers are the baseline for stage 2. The floor table shows
whether some floors also confuse the road edges (the seam).

## Left to the builder

- Texture details of the new floors, as long as the colours and spreads above hold.
- How the control points of the real mat are traced, as long as the traced road
  matches the overhead image within about 1 cm.

## For stage 2 (noted, not built here)

The user's idea: when a very tight turn shows up ahead, move to the outside of the road
while still on the straight (to the left before a right turn), to widen the arc. On the
mat this raises a hairpin from about 10 cm to about 14.5 cm and a 90-degree corner to
about 35 cm. A 4 cm shift needs about 13-20 cm of travel, and the camera sees a turn
only 14-17 cm ahead. So the decision must come when the turn first shows, or from a
memory of the closed loop after the first lap. The outer line is about 2 cm from the
sheet edge, so the car meets the seam right there (stage 3).

## Revision 1 (while building)

- The real mat, traced: road 11.5-13.3 cm (mean 12.4), loop 308 cm. Each turn's mean
  radius is about what was measured before (hairpins 181 degrees over about 33 cm, so
  about 11 cm; 90-degree corners about 10 cm), but the hand-drawn lines have tighter
  spots: 7.1-8.1 cm in the outer corners and hairpins, 6.1-7.6 cm in the two inner
  corners of the island.
- Narrow boards use the winding generator of the long tracks (the outline of a grown grid
  shape), with 20 cm cells stretched to fill the sheet, rather than the corner generator:
  the corner generator gave round loops in the middle of the sheet with no hairpins. The
  dents of the shape give turns of 9.5-11.6 cm near the sheet edge.
- A fifth new floor, `beige_wood` (BGR about 88, 102, 107), asked for by the user: in the
  recording `car_20261213_143821` the same wood floor came out beige rather than grey,
  because the camera's white balance follows the light.

## For stage 2 (added): speed on hand-drawn dashes

Replaying the driver on `car_20261213_143821`: it saw only the dashes or only one edge in
80-95 % of the frames. With dashes only, the speed cap (`cap_dashes`, 25) set the speed in
90-96 % of those frames; the curvature read from the wobbly hand-drawn dashes (radius about
40 cm on straights that read about 300 cm from both edges) would have held it near 55
instead of 70. The user asked for both in stage 2, with the wide line: a higher dashes cap
when the dashes are steady, and a curvature estimate that hand-drawn wobble does not move
(a longer span or a few frames).
