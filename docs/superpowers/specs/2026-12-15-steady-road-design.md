# A steady, readable road for the simple driver

**Status, 2026-12-23:** the simple driver and its measuring tool (`tools/steady_road.py`) were
removed (#48). The path along the road, with its memory, stays in `driver/simple/`.

## Why

The simple driver draws the road it believes in on the camera image, so a person can judge it at
a glance. In the simulator that road jumps and turns from frame to frame. The drawing is the
driver's real path, so the jumps are the driver's belief jumping. Calming only the picture would
hide the thing the picture is for.

Measured (lateral position of the path 12 cm ahead, change between frames, car on the road):

| Source | Median | 90th percentile |
|---|---|---|
| Real drive, car_20261215_131111 (replayed with `--commands`) | 0.02 cm | 0.16 cm |
| Simulator, board:7, marshal mode | 0.31 cm | 1.11 cm |

The wheel follows: in the simulator 10 % of the frames move it by more than 26 steps.

## What the investigation found

The setup was a perfect controller (the car is smooth and never leaves the road), with the simple driver only watching:
- **The path still jumps.** The cause is perception and the fit, not the car wobbling.
- **Delays have no effect, and the visual effects only a little.**
- **The main cause is the fixed road width (12 cm).** The simulator's random roads are 13-26 cm wide, so the center
  estimated from the left edge and the one estimated from the right edge disagree by 1-7 cm, and the path jumps
  whenever an edge comes into or out of view. Against the true center 12 cm ahead (board:7):
  - with 12 cm assumed, the median error is 3.5 cm and 26 % of frames jump by more than 0.5 cm;
  - with the true 16 cm, the median error is 1.2 cm and 20 % of frames jump.
- **The real roads differ too:** pink 11-13 cm, white sheet 10-11 cm.
- **The user approved:** the driver measures the width itself, from frames with both edges, and keeps it.

## Goals

1. The path the driver follows is steady in the simulator: about as steady as on the real drive.
2. The drawing reads like a road: calm, one color, and nothing that blinks.

## Non-goals and anti-goals

- No smoothing of the drawing alone. The picture must keep showing the path the driver uses.
- No lower speeds to get stability (see the fast-lap goal).
- No per-case rules.

## Approaches

1. **Smooth the drawing only.** Cheap, but it lies about the driver. Rejected.
2. **Find why the path jumps in the simulator and fix the cause.** The first suspect: the
   driver's memory moves by the command it sent, while the simulator applies each command a few
   frames later. The driver then corrects for motion that did not happen yet. Chosen first.
3. **Limit how fast the path's shape may change per cm driven**: blend the new fit with the
   carried one. Used only if approach 2 leaves the path jumpy, and measured the same way.

## The drawing (user approved)

- One calm, see-through band between the two borders. It fades out toward its far end.
- Two clear border lines: solid where this frame sees the road, dashed where the road comes
  from memory. The band keeps one color, so nothing blinks between green and orange.
- The yellow center line stays as it is: it is the path the driver steers by. There is no
  second center line.
- The red steering point stays.
- The colored line points move to the debug view only. The main image stays clean.

## Order

1. Finish the open fix from the final review: speed too high in tight turns.
2. Steadiness (approach 2, then 3 if needed), measured before and after with the numbers above.
3. The drawing.

## Left to the builder

The colors, alphas, the fade length and the dash pattern, and the exact blending rule if
approach 3 is needed.
