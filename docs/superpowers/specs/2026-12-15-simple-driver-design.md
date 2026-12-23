# A simpler driver: one path from both edges and the dashes (#48)

**Status, 2026-12-23:** the driver was removed. On the real mat it got stuck in a turn that the
classic driver passed (2026-12-22), and the classic one has since done three clean laps in a row.
Its path along the road stays in `driver/simple/`; the classic driver uses it
([2026-12-22-classic-along-path-design.md](2026-12-22-classic-along-path-design.md)).

## Why

The driver grew one rule per hard case: turn memory, corner logic, a move out before a right
corner, push detection, dash memory. It has 127 parameters, and the lane finder and the
controller are about 1,600 lines together. The rules touch each other, so a fix for one case
often breaks another. The goal is a full lap of the real mat, as fast as possible, with as few
exits as possible. Lowering the speed is not an acceptable fix.

## What the real drives show

The current lane finder ran on three drives of 2026-12-15 (`output/car_20261215_131111`,
`144231`, `150044`), counting only the frames where the car moves:

| Drive | No dash found | 2+ dashes | Both edges | One edge | Nothing |
|---|---|---|---|---|---|
| 131111 | 18 % | 66 % | 43 % | 29 % | 7 % |
| 144231 | 35 % | 56 % | 18 % | 63 % | 10 % |
| 150044 | 52 % | 41 % | 29 % | 48 % | 13 % |

Dashes go missing mostly in turns and at speed, and one edge is the most common view.

## Approaches

- **A. Follow the dashes only.** The simplest. But it is blind in 18-52 % of the frames, mostly
  in the turns, so it would need a fallback, and the fallback is B.
- **B. One path from every line in view (chosen).** Each line gives an estimate of the road's
  center. One fit makes one path, and one memory carries the path when lines leave the view.
  Single edge, dashes, or all three go through the same code.
- **C. A map of the fixed track.** The fastest on one track, but the car must know where it is
  on the map at every moment, and it breaks if the test track differs. It could sit on top of
  B later.

## Goals

- A full lap of the real mat without an exit, at the highest speed that still makes it.
- Few parameters (target: about 15 plus the recovery ladder's), each with a physical meaning
  (cm, s, cm/s).
- Every step can be tested on its own, with small tests.

## Non-goals and anti-goals

- **Non-goal:** behaving like the old driver.
- **Anti-goal:** new per-case rules (for one corner, one track, one drive). A case the pipeline
  handles badly is fixed in the stage it belongs to, or it is a parameter.
- **Anti-goal:** removing the old driver before the new one is better on the same recordings
  and on the real mat.

## The pipeline

Each frame goes through four stages. The interface does not change: `step(frame, t) ->
DriveResult` and `forget_motion(cmd)`, so the simulator, the car window and the benchmark call
it as they call the old one.

1. **Lines.** In the bird's-eye view (the existing `BirdsEye` and `line_mask`), find points on
   the left edge, the right edge and the dashes. Edges are long lines and dashes are short
   blobs along the road (the old shape test, reused). There are no decisions here, only points
   with a type.
2. **One path.** Each point becomes a center estimate: an edge point moves half the road width
   inward (normal to the line), and a dash point moves by the measured dash offset (about
   0.8 cm). One weighted fit (a low-order curve in cm, forward distance -> lateral offset) goes
   through all the estimates. The weight per type is a parameter, and points that disagree with
   the fit by more than a few cm are dropped and the fit is repeated once. The output is the
   path, how far ahead it is supported by points, and its curvature.
3. **One memory.** The path is kept in the car's frame between frames. Each frame it moves by
   the car's motion since the last frame, worked out from the commands: the speed from the
   speed table, the turn from the wheel and the measured radii (11 cm right, 15.5 cm left). The
   new frame's points are fitted together with the carried path, which weighs less the farther
   the car has driven since it was seen. The camera's delay is handled the same way: the path
   is moved ahead by the delay. When nothing has been seen for `memory_cm` of driving, the
   path is lost and the recovery ladder starts.
4. **Control.** The wheel steers toward a point on the path `lookahead_cm` ahead (pure
   pursuit, using the measured radii per side). The speed is the highest that keeps the
   sideways acceleration on the path ahead below a limit, capped by `max_speed`.

**Recovery stays.** The existing ladder (rewind, back, search, wait) is moved out of
`Controller` into its own module with no change in behavior, and both drivers use it.

## What the driver shows

The person watching must see the road the driver believes in, on top of the road the camera
sees, so a wrong belief is visible at a glance. Today only the center line and the steering
point are drawn. The new driver draws a visual road on the camera image, in every view that
shows the camera: the window (simulator and `--car`), the recordings and the replays.

- **The road.** A see-through band from the path's left border to its right border (the path
  plus and minus half the road width), projected from the bird's-eye view back onto the camera
  image, as far ahead as the path reaches. Its two borders are drawn as lines.
- **Where it comes from.** The band is one color where the path is supported by points seen in
  this frame, and another where it is carried from memory. When the path is lost there is no
  band, and the recovery step is shown as text.
- **The points.** The points of stage 1, colored by type: left edge, right edge, dash.
- **The plan.** The center line and the steering point, as today.
- **Text.** Wheel, speed, and the state: seen, memory, or the recovery step.

The bird's-eye debug view shows the same layers. The drawing is one function that reads only
`DriveResult`, so each layer has its own small test.

How to read it: a band that sits on the real road means the driver sees right. Points in the
wrong place point to stage 1, a band that misses the points points to stage 2, a memory band
that drifts off the road points to stage 3, and a band that is right while the car does not
follow it points to stage 4.

## Choosing and measuring

- `--driver simple` on `simulate.py` (simulator and `--car`) and on the benchmark picks the new
  driver; the old one stays the default until the new one wins.
- Each stage is checked on the recordings above: the replays show the path drawn on the video.
- The sim's `real_mat` track (driven clockwise) is a quick check. The real mat is the final
  word.

## Decided by me (open to change)

- The motion between frames comes from the commands, not from the image. This is simpler, and
  the image already corrects the path each time lines are seen. It needs the speed table at
  `SPEED_MAX_BYTE` 0xFF. The table is from 0xA0, so the next drive with `--record` will be used
  to measure it again from the dashes, as on 2026-12-13.
- The new code lives in a new module (`driver/simple/` or a few `driver/simple_*.py` files).
  The old files are left untouched apart from moving the ladder out.

## Left to the builder

The curve's order, the weights' start values, the exact data structures, and how to split the
files.
