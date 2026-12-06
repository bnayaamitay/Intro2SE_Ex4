# Lane following: from FPV frame to wheel and speed

Date: 2026-12-04
Status: pending user approval (builder check done; Claude's calls are marked)
Builds on: [2026-12-04-core-controls-design.md](2026-12-04-core-controls-design.md) (`core/controls.py`)

## Intent

The assignment's goal is as many laps as possible in 1 minute without leaving the lane;
the team wants to compete for most laps, not just pass. This design is the "brain" of the
car: for every camera frame, find the lane center and decide `wheel` and `speed`.

It is also preliminary requirement 2a, which we must show before we get a car: given an
FPV video, compute the middle line in real time, draw it in yellow, and show the wheel and
speed commands on the frame. The simulation (requirement 2b) is the next project and must
run this exact same driving code, so the driver cannot depend on where frames come from.

## Goals

- One driver that turns a frame into a `Command` (from `core/controls.py`) plus the lane
  center line it used.
- Works on both known track styles without changing code:
  - dark fabric mat, white edge lines, white dashed center, red/white curbs;
  - white paper/board, black edge lines, black dashed center (hand-drawn), placed on top
    of the dark mat.
- A runner that takes a video file (now) or the car's RTSP stream (later) and writes an
  overlay video and a CSV log.
- Real time: at least 25 frames per second at 640 × 360 on an ordinary laptop.
- Every tunable number in one parameters file, so the later training step can tune them
  automatically in the simulation.

## Non-goals

- Sending commands to the real car. We have no car yet; the runner must make it easy to
  add (the starter script shows the protocol and `core.controls.build_packet` builds the
  packet), but it is not built here.
- The simulation itself, and the training/benchmark loop (next projects).
- Reverse, obstacle avoidance, other cars.
- Learned models (neural networks). Considered and rejected for now; see Approaches.

## Anti-goals (would be a failure even if it "works")

- Following a dashed line from a neighboring section of track (the mat's S-turns put road
  sections side by side, and both tracks show other parts of the track in the frame).
- Treating chevrons (">>>"), the checkered start line, crossing stripes or the parking "P"
  area as the center dashes.
- Depending on line color (white vs black), on fixed track sizes (road width, dash
  length), or on tuning per track.
- Code a non-CS student cannot follow (assignment: KISS).

## Constraints and what the reference videos show

Reference videos (in the user's Downloads, not in git; `*.mp4` is git-ignored):

| File | View | Track | Notes |
|---|---|---|---|
| `2026110811243200.mp4`, `2026110811251900.mp4`, `2026110811270800.mp4` | FPV, 1920×1080, 25 fps, ~30 s each | dark mat, lecture hall | the main test set |
| `4.mp4` | FPV, 848×478, 25 fps, 33 s | white paper, black lines | hand-drawn lines |
| `demo1.mp4` | third person | dark mat | another group driving |
| `demo2.mp4` | third person | white board on top of the mat | another group driving autonomously |

What they show:

- The camera sits a few cm above the floor with a very wide lens. The horizon is around
  mid-frame, so the road is only in the lower part, and look-ahead is short.
- The mat is fabric with folds and waves; the horizon tilts in some frames. The car
  bounces and there is motion blur at speed. A single frame cannot be trusted.
- Many white markings sit on the dark road besides the center dashes (see Anti-goals).
- On the white board, the dark mat with its own white lines is visible past the board's
  edge.
- In tight turns the lines leave the frame for a moment.
- In the FPV videos the car sometimes drives over the curbs (manual driving), so the videos
  test perception, not "correct driving".
- Video arrives over WiFi with a delay (typically 0.1 s or more), which limits top speed.
- Inputs come at different resolutions; everything is resized to `FRAME_WIDTH × FRAME_HEIGHT`
  (640 × 360) from `core/controls.py` first.

## Approaches considered

1. **Follow only the dashed center line** (the user's first idea). Simplest, and the yellow
   line is exactly what is followed. Rejected as the main method: dashes have gaps, few are
   visible in tight turns from such a low camera, other white markings look like dashes, and
   neighboring road sections have dashes too.
2. **Edge lines and dashed center line together (chosen by the user).** Same pipeline,
   center comes from whatever is visible, with edges bounding which dashes count. More
   robust in turns, which is where laps are won or lost. Costs more code and more
   parameters.
3. **Neural network trained in the simulation (behavior cloning).** Could be fast, but needs
   lots of data from both track styles, the sim-to-real gap is hard, it is hard to explain
   (KISS), and the yellow center line would still have to be computed separately. Rejected
   for now.

## Design (decided with the user)

### Per-frame pipeline

1. **Resize and crop.** Resize to 640 × 360. Work only below the horizon (a parameter).
2. **Bird's-eye view.** Warp the road area to a top-down view using a 4-point perspective
   calibration. The calibration is of the *camera*, not the track: the camera is fixed to
   the car, so it is done once per car and holds for every track. It does not assume
   constant road width; a narrower painted road stays narrower in the warped image.
   Because the mat is wavy and the lens is wide, the warp is only approximate; the rest of
   the pipeline must tolerate that.
   - *Fixed scale (Claude's call):* calibrate on an A4 sheet (21 × 29.7 cm) on the floor and
     warp to a fixed number of pixels per cm. Distances that depend on the *car and camera*
     (look-ahead distances, steering geometry) are therefore in cm and stay valid when the
     car is recalibrated, including values the training step tuned.
   - *Several cameras (Claude's call):* `4.mp4` (848×478) may come from a different camera
     than the dark-mat videos (1920×1080). The parameters file holds named calibrations and
     the runner picks one with a flag (default: the one marked default). Until we have a car,
     defaults are estimated by eye from the reference videos.
   - **Track sizes are unknown and not uniform (user's decision).** Road width, dash length,
     gap and line thickness differ between tracks, and on a hand-drawn track even along the
     same track; the track may change. So nothing about the track is a fixed number:
     road width is measured on the fly (running estimate from rows where both edges are
     seen, updated continuously), and every track-dependent limit (dash size, line
     thickness, tracking window width, center band) is a *fraction of the current measured
     road width*, with wide ranges. Until a width is measured, start-up uses loose limits
     and accepts only lines near the bottom of the image.
3. **Color-independent line detection.** Estimate the road surface color from a patch just
   in front of the car (robust to the dashed line passing through it, e.g. a median).
   Pixels that differ strongly from the surface are "line candidates". This works for white
   lines on dark mat and black lines on white board, and turns everything past the board's
   edge into "not road".
4. **Bottom-up tracking.** Scan rows from the bottom of the warped image upward. In each
   row find the left edge, right edge and center-dash candidates, each continuing from its
   position in the row below. This keeps the driver on its own section of road and ignores
   lines that appear far from where the tracked lines were.
5. **Dash filtering.** A dash candidate counts only if it is dash-sized and dash-shaped
   (relative to the current road width, see step 2) **and** lies inside the *expected
   center band* for its row. Chevrons, checkered lines, crossing stripes and the "P" area fail one of these.
   The band is (Claude's call):
   - both edges seen in that row → near the middle between them;
   - one edge seen → around that edge ± half the running road width;
   - no edge seen → around the center predicted from the previous frame's center curve.
   At start-up, with no previous frame, only dashes near the bottom middle of the image are
   accepted. This is what keeps a neighboring section's dashes out even in turns, where the
   edges leave the frame.
6. **Lane center, chosen per row, in priority order (user's decision):**
   1. both edges seen in the row → the midpoint between them (farthest from both lines;
      edge lines are continuous and more reliable than dashes, and a hand-drawn dashed line
      may not be exactly centered);
   2. otherwise, an accepted dash in the row → the dash;
   3. otherwise, one edge only → that edge ± half the road width, where the width is a
      running estimate from frames where both edges were seen;
   4. otherwise the row has no center point.
   If no row in the steering region (near rows, up to the steering look-ahead) has a center
   point, the frame goes to memory mode (below).
   Sanity check: when a row has both edges and an accepted dash and they disagree by a lot,
   that row counts as low-confidence (likely locked onto a neighboring section).
7. **Smoothing.** Fit a smooth curve through the per-row center points, then smooth it over
   recent frames. A frame whose center jumps sharply away from recent frames is treated as
   low-confidence rather than followed.
8. **Confidence (Claude's call: one level per frame).** Rows mix rules freely, which keeps
   the center line smooth; the frame's confidence is the *weakest* rule used in the
   steering region, so the speed cap reflects the riskiest part of the path the car is
   about to drive. Levels, best first: `both_edges`, `dashes`, `one_edge`, `lost`
   (memory mode). A failed sanity check or a sharp jump (step 7) lowers the level by one.
   The level feeds speed and is shown on the overlay.

### Steering

Pure pursuit: pick a point on the center curve a fixed distance ahead of the car (a
parameter), steer toward it, and convert the steering angle to `wheel` 0–100 (50 straight) through a gain
and a maximum steering angle (parameters). `Command` clamps the result.

`center_offset` for the CSV (defined in `core/controls.py` as −1 … +1, empty when no lane)
is the lane center's horizontal position at that look-ahead point, relative to the middle
of the warped image, normalized by half the warped image width.

### Speed (user's decision)

Recomputed every frame:

1. **Curvature ahead.** The main factor: straight → top speed, gentle turn → medium,
   hairpin → slow. Curvature for speed is measured *farther* ahead than the steering
   point, so the car slows before the turn, not in it.
2. **Confidence cap.** `both_edges` → no extra cap; `dashes` and `one_edge` → a lower cap
   each (separate parameters); `lost` → very slow.
3. **Rate limits.** Speed rises gradually (a few percent per frame) and drops immediately.

Example values to illustrate (real values come from training in the simulation): straight
70 %, hairpin 35 %, one edge only up to 30 %, lane lost 20 %. *(Lowered on 2026-12-06 by
[2026-12-06-tight-turns-design.md](2026-12-06-tight-turns-design.md): hairpin 20 %, one edge
15 %, dashes 25 %.)*

### Memory mode (lane lost)

Keep the last `wheel`, drop to the memory-mode speed. If the lane does not come back within
a short time (a parameter, about 0.5 s), stop (`Command.stop()`). Leaving memory mode needs
a few confident frames in a row, so one lucky frame does not cause a jump.

### Parameters

All tunable numbers (horizon row, calibration points, surface-difference threshold, dash
size/shape limits, tracking window, look-ahead distances, steering gain and max angle,
speed table, confidence caps, rate limits, memory timeout) live in one parameters object
with defaults in code, loadable from and savable to a JSON file. The training step will
write that file. Calibration points are stored per camera in the same file.

### Interface boundary

The driver is a plain object with state (for smoothing and memory):

- input: one BGR frame (any size) and its timestamp in seconds;
- output: the `Command`, the center curve points (for drawing), `center_offset` (or None),
  and the confidence level.

It knows nothing about files, RTSP, the simulation or the car. The runner, the simulation
and (later) the car sender all call it the same way.

### Runner and outputs

A command-line runner for non-CS students, e.g. `python drive.py --video 4.mp4`:

- reads a video file (later: the RTSP URL from the starter script);
- processes **every** frame of a file, in order, so the CSV matches the original frame
  rate (the assignment asks for this); `time` = frame index ÷ the video's fps;
- writes `output/<name>_overlay.mp4`: the original view (not the bird's-eye) with the
  center curve projected back and drawn in yellow, plus the two lines from
  `core.controls.overlay_text` (e.g. `Wheel: 55%`, `Speed: 60%`) and the confidence;
- writes `output/<name>.csv` with `core.controls.csv_row` per frame;
- optional live window, and an optional debug view (bird's-eye with tracked lines) to help
  tuning;
- prints frames per second at the end, so the 25 fps goal is checked on every run.

`output/` is already git-ignored.

### Testing

- **Unit tests on synthetic images** (drawn in the test, no video files needed): straight
  and curved lanes in both color styles; a missing edge; missing dashes; chevrons and a
  checkered line on the road; a second parallel road beside the real one; and the last
  two again with the edges missing (the turn case); a road whose width and dash size change
  along it (hand-drawn track); and the same scene drawn at two different road widths, which
  must both work with the same parameters. Each asserts the center found (within a
  tolerance) and the confidence level.
- **Controller tests** with no images: straight center → wheel 50; center to the right →
  wheel > 90; high curvature → lower speed; speed rises at most the rate limit per frame and
  drops at once; lane lost → memory mode, then `Command.stop()` after the timeout.
- **Reference-video check** (manual, documented in the README): run the runner on the
  reference videos, watch the overlay, and record the share of frames per confidence level
  and the frames per second.

## Left to the builder

- The exact row-scan and tracking algorithm, window sizes, the curve-fitting method, and
  the smoothing filter.
- The surface-color estimate method and the difference measure (as long as it is
  color-independent).
- Default parameter values; picking sensible defaults from the reference videos is part of
  the work.
- Default calibration points: estimated from the reference videos until we have a car;
  a small tool to click 4 points on a frame is welcome but optional.
- File and module names, beyond `core/controls.py` being reused as-is.
