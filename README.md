# The Amazing Race: Autonomous Control of a Mini RC Car

Intro to Software Engineering, Ex4.

A computer watches the live video from a small FPV RC car, finds the middle of the lane,
and steers the car by itself. The goal is to drive as many laps of the track as possible
in 1 minute without leaving the lane. Nobody touches the controls while it drives.

<p align="center">
  <img src="assets/fpv_car.jpg" alt="The FPV car" width="220">
</p>

## Problem

- **Input:** a live FPV video stream from the car (RTSP over the car's WiFi).
- **Output:** a steering value (`wheel`) and a speed value (`speed`) for every frame,
  sent to the car over UDP. Reverse only to get back on the road (see below).
- **Minimum to pass:** one full lap of the given track in under 1 minute, staying in the lane.
- **Target:** as many laps as possible in 1 minute.

## Scope

| # | Deliverable | Status |
|---|---|---|
| 1 | README: problem and scope | in progress |
| 2 | SRS (Software Requirements Spec) | todo |
| 3 | Short technical review of FPV car simulations | todo |
| 4 | A simulation as close as possible to the real car and video | done |
| 5 | Control loop that drives the car in the simulation | done |
| 6 | Overlay on real FPV video: lane center (yellow) + `Wheel %` / `Speed %` | done |
| 7 | Training mechanism and benchmark (simulation and real video) | done |
| 8 | Testing strategy | todo |
| 9 | Recorded races: original video, overlay video, CSV `time, frame, wheel, speed` at the original frame rate | todo |
| 10 | Live demo in class | todo |
| 11 | Summary of results | todo |

Items 4–7 run without the car: the simulator, the driver in it, the overlay on the reference
FPV videos, and the tuner with its benchmark. The car has been measured (see [The car](#the-car));
driving it autonomously is the next step.

**Out of scope:** driving in reverse as a way to race (the driver backs up only to find the
road again after leaving it), obstacle avoidance, other cars on the track.

## How it will work (plan)

```
camera frame ──► find lane lines ──► lane center ──► controller ──► wheel, speed ──► UDP packet to car
                                          │                              │
                                          └──────── overlay + CSV log ◄──┘
```

1. **Perception:** detect the white lane edges / dashed middle line in each frame and
   compute the lane center a short distance ahead of the car.
2. **Control:** steer by how far that center is from the middle of the image
   (a simple PID controller), and slow down in sharp turns.
3. **Output:** draw the center line in yellow plus `Wheel: 55%  Speed: 60%` on the frame,
   log one CSV row per frame, and send the command to the car.

Requirement from the course: keep it simple (KISS), so any student, not only CS students,
can run it.

## Repository layout

```
drive.py                          # run the driver on a video -> overlay video + CSV
simulate.py                       # the race broadcast window (watch the driver, or drive); --car: the real car
core/controls.py                  # shared control units: wheel, speed, CSV row, car packet
core/car_specs.py                 # the real car's measurements (size, steering, camera, lens)
core/car_link.py                  # the real car's connection: newest camera frame in, commands out
driver/                           # the lane-following driver (frame in -> wheel, speed out)
sim/                              # the race simulator: tracks, car, camera, race (python -m sim.run)
tune.py, benchmark.py            # parameter search and the benchmark (see below)
params/                           # search space, tuned values, tuning report and benchmark table
tracks/                           # saved tracks, one JSON file each (made on the first save)
tests/                            # pytest tests (run: python -m pytest)
tools/                            # calibration helpers for the real car (see The car)
starter/beginner_car_control.py   # course starting point: connect to the car and drive it with the keyboard
docs/                             # design notes and plans
requirements.txt
```

## Control units

Every part of the project (simulation, controller, overlay, CSV, real car) uses the same
two numbers, defined in [core/controls.py](core/controls.py):

| | Range | Meaning |
|---|---|---|
| `wheel` | 0–100 | 50 = straight, above 50 = right, below 50 = left (0 = full left, 100 = full right) |
| `speed` | −30–100 | percent of the calibrated max speed, 0 = stopped, below 0 = reverse (only to get back on the road) |

Values outside the range are clamped. The overlay shows them as in the assignment's
example: `Wheel: 55%` (a bit right of straight), `Speed: 60%`.

Each CSV log row is `time, frame, wheel, speed, center_offset`. `center_offset` is where
the lane center was seen in the image: −1 = left edge, 0 = middle, +1 = right edge,
empty when no lane was found.

Calibration values for the real car (`STEERING_REVERSED`, `SPEED_MAX_BYTE`,
`SPEED_FLOOR_BYTE`) sit at the bottom of `core/controls.py`.

Speed 0 is throttle `0x80` (stopped). Any positive speed goes linearly from
`SPEED_FLOOR_BYTE`, the least throttle that starts the car on the mat, to `SPEED_MAX_BYTE` at
100 %, so the driver's slowest speeds still move the car (reverse mirrors this below `0x80`).
To measure the floor: on the mat, in Manual, tap `W` and read the speed gauge when the car
starts to move; with `SPEED_FLOOR_BYTE = 0x80` (no floor) that percent `p` gives
`0x80 + p * (SPEED_MAX_BYTE - 0x80) / 100`, rounded up.

## The car

A WLtoys 6401 (1:64) with a WiFi camera on its roof. It was measured with a ruler and from
photos; the values live in [core/car_specs.py](core/car_specs.py), and both the simulator and
the driver read them from there.

| | Value |
|---|---|
| Size | 6.2 x 3.0 cm, wheelbase 3.8 cm |
| Camera | 3.0 cm above the floor, just ahead of the front axle, leaning 1.3° to the left |
| Lens | f = 305 px in the driver's 640x360 frame (about 93° across), horizon at row 199 |
| Steering | full lock at steering bytes `0x40` / `0xC0` (further values turn no further): right 19° (about 11 cm radius), left only 13.9° (about 15.5 cm) |
| Video | RTSP, 1280x720, 20 fps |
| Top speed | about 83 cm/s at 100 % (from a review, not measured yet) |

**Lens.** A ruler lying straight ahead on the floor: its edges meet at row 199 (the horizon),
and its far end, 17.4 cm ahead, is 52.6 rows below that, so f = 52.6 × 17.4 / 3 ≈ 305 px. The
ruler's width grows 0.6 px per row, which gives the camera height back (3.0 cm). The driver's
default camera calibration, `car`, uses these values. `dark_mat` and `white_board` are
estimates for the reference videos, which may come from another car.

**Lean.** The camera leans 1.3° to the left in its housing: in its picture the room's upright
edges (doors, cupboards) lean to the right, by the median of 59 drives. The floor on the right
then looks nearer than it is. Before the driver knew this it took the outer line of a wide right
bend for a line across the road, and began the turn about 10 cm too early (a white board,
2026-12-24). Now it turns its view back (`CAMERA_ROLL_DEG`). On the car's own boards
(`real_mat`, `real_mat2`, `real_board`, `real_board2`) the simulated camera leans the same way. Key `C` does
not measure the lean: the lines of a straight road meet in one point with it or without it.

**Full lock.** Circles driven at full lock and filmed from above, at 30, 40 and 50 %: the car
turns wider to the left than to the right, and it slows down hard in a tight turn. It turns
about 10, 21 and 45°/s at those speeds, about the same both ways, much less than its straight
speed would give. `car_specs.steer_deg` turns a wheel value into an angle per side, and
`car_specs.turn_speed_cm_s` gives the speed in a turn (from the straight speed at no steering
down to the measured turn rate at full lock). The simulator drives with both, and the driver
uses them for the wheel it asks for and for the distance it thinks it drove.
`sim.params.old_speed_params()` keeps the old car (19° both ways, no slowdown) for the
driver-logic tests.

The camera is very low: it sees about as far to each side as it sees ahead. The edges of a
32 cm road only come into view about 15 cm ahead of the car, so close to the car the driver
mostly sees the markings on the road (dashes, start line, crossings).

**Track size.** The size of the real track is not known yet. The simulated tracks are
therefore sized for this car: every traced and generated track is scaled so that its tightest
turn has a 13.8 cm radius on the center line, 1.25 times the car's tightest turn
(`TRACK_MARGIN` in `core/car_specs.py`). At that scale the dark mat has a 32 cm road and a
9.5 m lap, and the white board a 19 cm road and a 3.2 m lap. Once the real track is measured,
`TRACK_MARGIN` resizes all of them.

**Tools** (in `tools/`, for the real car):

| Command | What it does |
|---|---|
| `python tools/grab_frame.py [name]` | shows the live camera; `SPACE` saves a frame to `output/calibration/`, `ESC` quits. Only reads the video, sends nothing to the car. |
| `python tools/steering_range.py` | with the wheels in the air, sends one steering byte at a time (throttle always at stop) and waits for Enter, to find full lock. Ends with "straight + stop". |

## Run the driver on a video

```bash
pip install -r requirements.txt
python drive.py --video path/to/fpv_video.mp4
```

It processes every frame and writes three things into `output/`:

| File | What it is |
|---|---|
| `<name>_overlay.mp4` | the video with the lane center in yellow and `Wheel` / `Speed` |
| `<name>.csv` | one row per frame: `time, frame, wheel, speed, center_offset` |
| `<name>_debug.mp4` | only with `--debug`: the top-down view the driver works in |

Useful options: `--show` (watch live, ESC stops), `--camera white_board` (pick a camera
calibration), `--params my_params.json` (load tuned parameters).

At the end it prints the processing speed and how sure the driver was:

- `BOTH_EDGES`: both edge lines seen, center is the midpoint (best)
- `DASHES`: an edge is missing, following the dashed center line
- `ONE_EDGE`: only one edge line, center = edge ± half the road width
- `LOST`: nothing usable; keeps the last wheel slowly, stops after 0.5 s

### Results on the reference videos (2026-12-09)

FPV videos from the course folder, default parameters, estimated calibrations
(`dark_mat`, `white_board`; see `driver/params.py`). Share of frames per confidence level:

| Video | Track | Frames | BOTH_EDGES | DASHES | ONE_EDGE | LOST |
|---|---|---|---|---|---|---|
| `2026110811243200.mp4` | dark mat | 893 | 0% | 40% | 52% | 8% |
| `2026110811251900.mp4` | dark mat | 712 | 1% | 53% | 39% | 7% |
| `2026110811270800.mp4` | dark mat | 736 | 0% | 62% | 33% | 5% |
| `4.mp4` | white board | 818 | 49% | 11% | 40% | 0% |

What this means:

- The driver itself takes about 6 ms per frame with these settings, and about 20 ms with the real
  car's, which also find the path along the road (2026-12-24); a frame comes every 40 ms. The
  whole `drive.py` run, which also decodes the file and writes the overlay video at the file's
  size, does 37 fps on a 1080p dark mat video and 66 fps on the white board video; the live
  car loop does not have to write video.
- On the dark mat the camera is so low that, close to the car, it sees only the dashed line
  and one edge of the road, so it mostly follows those.
- Many `LOST` frames are moments where the (manually driven) car left the mat or looked at
  the floor; the driver then holds the wheel and slows down, as designed.

## Simulator (engine)

The simulator drives the same driver code on simulated tracks, so the driver can be tested
and tuned without the car. It draws the floor through the same camera model the driver
uses, moves a small car model (steering that turns at a limited rate, speed that builds up,
video and command delays) and keeps score: laps, best lap, leaving the track.
Design: [docs/superpowers/specs/2026-12-06-simulator-design.md](docs/superpowers/specs/2026-12-06-simulator-design.md).

```bash
python -m sim.run --track white_board           # one 120 s race, no window
python -m sim.run --track random:7 --record     # also save original video, overlay video and CSV
```

The driver here is the one on the real car: without `--params` the simulator and the car start
with the same settings file (see [Drive the real car](#drive-the-real-car)).

Tracks: `dark_mat` and `white_board` (traced from the reference footage), `real_mat` (the
real pink mat), `real_mat2`, `real_board` and `real_board2` (a second pink mat and two white boards, also real),
`oval`, `wide_oval` (a bigger oval with gentle turns), `random:<number>`, `long:<number>`,
`board:<number>` and `narrow:<number>`. Any of them can be put on another floor with `@<floor>`,
for example `narrow:2003@light_wood`. The same number is always the same track, and a random
track starts where the road is straightest.

- `random:<number>`: a random hand-drawn track on an A0 sheet, shaped like the real boards
  (below) but with every turn from 14 cm radius up, so the car can drive it on the center
  line: lap 2.5-3.2 m, a 15-22 cm road, always at least one hairpin and one S-bend. These
  are the training tracks.
- `long:<number>`: a long winding track on a 3 x 4 m mat, about two in three in the
  dark-mat style, for driving in the window: a lap of 12-22 m with 14-30 corners, at least
  one hairpin and one S-bend. The road follows the outline of a random shape grown from 45 cm grid cells, so
  arms of the shape become hairpins and dents become S-bends.
- `board:<number>`: a hand-drawn track on a 70 x 100 cm board, shaped like the real boards
  (overhead photos of three of them): the road keeps to the sheet edge and winds inward
  with one or more dents, making a C, an S or an E. The shape is the outline of a grid of
  17 cm cells with cells cut away from its sides; the road touches all four sheet edges,
  2 cm in. Lap 2.0-2.6 m, a 13-17 cm road (varying by up to 15 % along the lap), turns
  down to 9.5 cm at real size, so like the real boards some are tighter than the car can
  drive on the center line; always at least one hairpin and one S-bend. One in two boards
  is light pink (in different shades) and the others white. The lines are ink, mostly
  black, sometimes blue, red or green, and 3 in 4 boards have a dashed center line. The
  benchmark has a `board` group of 20 boards.

  Until 2026-12-15 the boards and the A0 tracks were rounded loops of 4-7 corners spread
  around the sheet, scaled to the car, mostly convex and without S-bends; the numbers
  measured on them in this README (the floor sweep's `Boards` column, the older benchmark
  tables) are on those old shapes.

- `narrow:<number>`: a 70 x 100 cm board like the real pink mat: a 12-15 cm road that winds
  around a shape grown from 20 cm grid cells, 2 cm from the sheet edge, with turns down to
  9.5 cm. These tracks are not scaled to the car, so some turns are tighter than the car
  can drive on the center line (it turns no tighter than about 11 cm).
- `real_mat`: the real pink mat at its real size (100 x 70 cm, road 11-13 cm, lap 3.1 m), with
  its own edge lines, dashes and road sign, traced from a phone video taken above it. It loops
  around a Π-shaped island: two hairpins and four corners whose mean radius is 10-11 cm, with
  hand-drawn spots of 6-8 cm. On this track the simulated car is the real one as it was measured
  on the mat (`real_car_params` in `sim/params.py`): its speed and its turning circles there, its
  lens, frame rate and delays. The mat and its floor, grey tiles with dark joints between them, have
  the colors its camera sees. Numbers for `real_mat` from before 2026-12-24 in this README are on an
  older drawing, with the car's speeds on floor tiles.

  In a hallway, rows of ceiling lamps mirror in the glossy marker and break the lines (the drive
  of 2026-12-23). The same mat in such a light, as on that drive (31 % of the frames with a broken
  line, 33 % on the drive):

  ```bash
  python simulate.py --track real_mat --sim-params params/sim_hallway.json
  ```

  A `--sim-params` file changes only the values it names; the rest stay the track's own.
- `real_mat2`, `real_board` and `real_board2`: the other boards the car drives on, at their real
  size, with the same floor and the same car. `real_mat2` is a second pink mat (100 x 70 cm, lap
  2.5 m), traced from a photo. `real_board` is a white board (160 x 60 cm, lap 3.3 m), traced from
  the phone's video of the drive of 2026-12-24; its right bends are wider than the car's own circle
  (a radius of 16-19 cm against 12), so a full lock held through one of them cuts it. `real_board2`
  is a second white board (100 x 70 cm, lap 3.1 m), traced the same way and the hardest of the four:
  its road is 9-14.5 cm wide with round outer corners, and one bend is tighter than the car's left
  circle, so there the wheels touch the outer line.

**Floors.** Around the sheet: `dark_mat`, `tiles`, `wood` (orange-brown), `light_wood` (the
real floor as the car's camera sees it in one light: grey, BGR about 112/116/112),
`beige_wood` (the same floor in warmer light, about 88/102/107: the camera's white balance
changes with the light), `grey_wood`, `dark_carpet`, `light_tiles`, and `stone_tiles` (the grey
60 cm tiles under the four real boards, their joints where they lay around the first mat on
2026-12-24). Random tracks and boards keep their three old floors; narrow boards use all but the
last.

**Leaving the road.** The car is off the road when a corner of it is beyond the middle of an
edge line. Each exit costs 0.25 laps from the score (`score = laps - 0.25 x exits`, not
floored at 0). An exit ends when the car has been back on the road, near where it left,
for 1 s in a row, so riding the edge line counts once. Distance driven off the road does not
count, and coming back behind the exit point means driving that part again. A car not back
within 5 s of leaving ends the race (`stuck`), as if it had been lifted out; in the window it
is put back on the center line instead, stopped.

**Getting back on the road.** When the driver has seen no road for a while (`memory_timeout_s`,
0.5 s), it climbs a short ladder, each step only if the one before did not find the road (a
few good frames in a row: one stop, then normal driving):

1. **rewind:** replay its last commands backward, the same wheel at a low reverse speed
   (`rewind_speed`, 25 %), for at most `rewind_max_s` (1 s);
2. **back:** reverse with the wheel at full lock away from the road's side (the nose swings
   toward it), for `back_s` (1 s);
3. **search:** drive slowly forward (`search_speed`, 15 %) with the wheel at full lock toward
   the road's side, for `search_s` (2.5 s);
4. **wait:** stop until any lane is seen again.

The road's side comes from the last lane seen (its direction, or else the last turn). The whole
ladder fits in the race's 5 s.

**Noticing a push.** If the lane turns more within 0.3 s than the car's own commands can
explain (`jolt_deg`, 35°), someone turned the car: the driver stops trusting a single edge line
(it may be the sheet's border seen from outside) until the dashed line or both edges are back,
and skips the rewind (the commands before the push do not lead back to the road).

**The push benchmark** turns the car 40-120° either way, 2, 4 or 6 s into a race on the oval,
the dark mat and the white board (72 pushes), and counts how often it is back on the road:

```bash
python -m sim.pushes --workers 4 [--params my_params.json] [--out pushes.md]
```

Results (2026-12-11, `SimParams()` defaults, seed 0, 8 s after each push):

| Driver | Back on the road | Mean exits |
|---|---|---|
| before the ladder and the push check | 45/72 (62 %) | 0.94 |
| now | 47/72 (65 %) | 0.97 |
| now, without reverse (a switch removed since) | 36/72 (50 %) | 0.93 |

The race benchmark is unchanged by them (the same scores and exits). The main limit is the
camera: after a 60-90° push it often sees only the sheet's border and the floor, and the lane
finder takes the border for a road edge. Dropping such lines by their thickness and by the color
beyond them did not help on the simulator, so the driver does not do it. (The real car's settings
have since dropped the lines on the floor around a mat with a color of its own, and tell a road without
one from the floor by its brightness: `mat_color`.)

In the window, `B` bumps the car (40-120°, either way).

On the old A0 shapes (before 2026-12-15), the default driver (seed 0) lapped 26 of `random:1` ...
`random:30` without leaving the road. A lap of a `long` track takes the
driver more than a minute, so those are for driving in the window.
Design: [docs/superpowers/specs/2026-12-07-long-tracks-design.md](docs/superpowers/specs/2026-12-07-long-tracks-design.md).

<p align="center">
  <img src="docs/images/sim_vs_real.jpg" alt="Real FPV frames next to simulated ones" width="640">
</p>

The result line, for example on `white_board`:

```
score 1.16, laps 1 (1.16), best lap 105.0 s, exits 0, LOST 0% ONE_EDGE 62% DASHES 26% BOTH_EDGES 12%, 2400 frames in 64.9 s
```

`score` is the progress in laps minus the exit penalties, `laps` counts full laps (the number
in brackets includes the part of the current lap), `exits` says how many times the car left
the road (and when first; `stuck` if it did not come back within 5 s), then the share of frames per
confidence level (as in the table above) and how long the run took.

**Tight turns.** In a hairpin the low camera loses the road: it sees only about 14 cm to
each side at 13 cm ahead, and in a 180° turn the road after the turn is out of view. The
driver handles this as follows:

- with one edge seen, the center is half a road width along the edge's normal, not sideways;
- it steers toward the point of the center line 9 cm *away* (not 9 cm straight ahead;
  a short look-ahead cuts tight turns less);
  where the rows of the top-down view stop cutting across the road, it follows the road
  along its own direction to find that point;
- the road width is measured across the road and only from parallel edges, edge pairs that
  are not parallel are ignored, and the center line is cut where it jumps sideways (a sign
  that the scan switched to another piece of road);
- the width is set or changed only from several rows of a frame, and never below 6 cm: a
  marking joined to the edge lines (the start line's squares, crossing bars) can pass for
  both edges in a row or two, and a wrong width would make the real edges unfindable. Once
  the width is known, two lines closer than 0.75 of it are not the road's sides either (a
  row never cuts a road narrower than it is); their width still counts, so a road that
  really narrows is learned after a few frames;
- turn memory: when the lane suddenly jumps toward straight in the middle of a tight turn
  (a wheel of 65 or more, or 35 or less, for a few frames), it keeps turning the same way,
  slowly, for up to 0.8 s until the lane agrees again.

Results in the simulator with the settings of the real car (`params/classic_circle.json`, 115 s
races, 2026-12-24):

| Track | Lap | Races without leaving the road |
|---|---|---|
| `real_mat` | 87-88 s | 2 of 2 |
| `real_mat2` | 69 s | 2 of 2 |
| `real_board` | 89-90 s | 2 of 2 |
| `real_board2` (90 s races) | 87 s | 0 of 8 |
| `white_board` | 101 s | 1 of 1 |
| `random:4`, `random:11` | 85 s | 1 of 2 |
| `board:1`, `board:3`, `board:6` | 72-78 s | 2 of 3 |

The laps are as slow as the real car's, which drives at 5-7 %. On `real_board2` a wheel crossed a
line 28 times in the eight races, against 50 times before the rules made for that board: mostly at
its second corner and on the bend that is tighter than the car's circle. On `random:11` the car left the
road four times: full-lock turns began where the road was still straight, or to the wrong side. On
`board:3` it did once: a right turn went on into the left bend after it. A single run depends a
lot on chance (drawing details, steering offset, noise), so a change of the driver is judged over
many seeds and tracks. The camera shake matches the reference videos: smooth, growing with speed,
none when the car stands still. The numbers of the first simulated car (2026-12-06, faster and
with a sharper left lock) are in
[docs/superpowers/specs/2026-12-06-tight-turns-design.md](docs/superpowers/specs/2026-12-06-tight-turns-design.md).

## Simulator: broadcast window

```bash
python simulate.py                                  # the track screen: choose a track, then Race
python simulate.py --track white_board --params my_params.json
python simulate.py --track long:3                   # a long winding track
python simulate.py --track random:7 --record        # also save videos + CSV in output/
```

Without `--params` the driver has the settings it has on the real car, so a race here shows what
the car would do. The first track on the screen is the real mat. A race lasts 6 minutes (about
three laps of the white board); `race_seconds` in a `--sim-params` file changes it.

The simulated camera fills the window, with the yellow lane center the driver found. On top:
the lap, best lap, exits and race clock, and under them what the driver is doing ("Both edges",
"Road lost", "Turning right 45°", "Backing up"); a map of the track with the car and its trail; a
speed gauge (percent, with the car's measured cm/s) and a steering wheel (percent, `R` for reverse).
Leaving the road shows "OFF TRACK -0.25" and a countdown: the driver (or you, in Manual) has
5 s to get back on the road, then the car is put back on the center line, stopped, and the
race goes on. The race-over banner shows the score. Needs `pygame` (in `requirements.txt`).

<p align="center">
  <img src="docs/images/broadcast.png" alt="The broadcast window on the dark mat" width="640">
</p>

| Key | Action |
|---|---|
| `SPACE` | stop now: Manual, speed 0, wheel straight |
| `M` | switch Auto (the driver) / Manual (you) |
| `W` / `S` | manual: speed up / slow down while held; below 0 the car reverses (up to 30 %) |
| `A` / `D` | manual: steer left / right while held; back to straight when released |
| `R` | restart the race on the same track |
| `T` | back to the track screen (see below) |
| `V` | start / stop recording (same files as `python -m sim.run --record`) |
| `P` | quick pause |
| `I` | show / hide what the driver sees from above: the road it believes in, the steering point (red) and the far point (blue); under the map, on the car in its place |
| `B` | bump the car: turn it by 40-120°, either way (see the push benchmark above) |
| `ESC` | menu: Resume, Restart, Tracks, Quit, and this list of keys |

The `≡` button and the Auto / Manual switch can also be clicked. Manual commands go through
the same delays and car model as the driver's, so driving by hand feels like the real car;
in Manual the driver keeps running, so the yellow line still shows what it sees. Design:
[docs/superpowers/specs/2026-12-06-broadcast-window-design.md](docs/superpowers/specs/2026-12-06-broadcast-window-design.md).

The window is drawn at the screen's real pixels, so it stays sharp when Windows scales the
display (125%, 200%, ...), and it opens at the same size on screen. Drag its edges to resize
it: the race keeps its 16:9 shape (with bars at the sides when needed), and the track screen
fills the window. Design:
[docs/superpowers/specs/2026-12-10-sim-visual-polish-design.md](docs/superpowers/specs/2026-12-10-sim-visual-polish-design.md).

## Simulator: choosing, saving and loading tracks

`python simulate.py` opens on the track screen, a grid of cards. Each card shows the track
from above, its name, the sheet size and the lap length.

<p align="center">
  <img src="docs/images/track_screen.png" alt="The track screen" width="640">
</p>

- **Fixed tracks:** the four boards the real car drives on (`Real mat`, `Real mat 2`, `Real board` and
  `Real board 2`), the dark mat, the white board, the oval and the wide oval.
- **Random:** pick a kind (`A0` sheet, `Board` 70 x 100 cm, `Long` 3 x 4 m mat). `New`
  draws another track, and `Save...` keeps this one: type a name (any language), then
  `Enter` saves and `ESC` cancels.
- **Saved tracks:** one card per file in `tracks/`. The `x` on a card (or the `Delete` key)
  deletes it, after asking.
- **`+`:** load a track file, for example one someone sent you. It is checked, copied into
  `tracks/` and shown as a new card.

Select a card with a click or the arrows, then press `Race >`, `Enter`, or double click.
In the race, `T` (or `ESC` → `Tracks`) comes back to this screen; `ESC` here goes back to
the race. The mouse wheel scrolls when there are more cards than fit.

**Where tracks are kept, and sharing one.** Saving writes the whole shape (not the random
number) to `tracks/<name>.json`, so a saved track stays the same even if the track
generator changes. `tracks/` is part of the repository. To share a track, send the file
(the other person loads it with `+`, or copies it into their `tracks/`) or commit it.
Start straight on a saved track by its title or by its file:

```bash
python simulate.py --track "My first track"
python simulate.py --track path/to/track.json
```

**The track file.** A track is a closed road through control points, smoothed into a
curve. This file is a complete track:

```json
{
 "name": "My first track",
 "style": "white_paper",
 "floor": "tiles",
 "sheet_cm": [70, 100],
 "width_cm": 14,
 "line_cm": 1.0,
 "center_line": true,
 "control_points": [[35, 12], [50, 14], [58, 30], [58, 70], [50, 86], [35, 88], [20, 86], [12, 70], [12, 30], [20, 14]]
}
```

| Field | Meaning |
|---|---|
| `name` | the title on the card and for `--track` |
| `style` | `white_paper`, `pink_paper` (light pink paper) or `dark_mat` |
| `floor` | what is around the sheet: one of the floors listed under [Simulator](#simulator-engine) |
| `sheet_cm` | sheet size `[width, height]` in cm; the road stays inside it |
| `width_cm` | road width in cm: one number, or one per control point |
| `line_cm` | edge line width in cm (optional, default 1) |
| `center_line` | a dashed line in the middle of the road (optional, default true) |
| `control_points` | `[x, y]` in cm, in driving order; the road closes back to the first point |

To write one for a real track, measure points along the middle of the road, one every
15-30 cm and more in the turns, from one corner of the sheet. On loading, the road must
stay on its sheet and must not cross itself; otherwise a short message says what is wrong
and nothing is copied. A turn tighter than the car can make (about 11 cm radius) still
loads, with a warning on the card.

## Drive the real car

```bash
python simulate.py --car                    # on the car's WiFi
python simulate.py --car --record           # also save videos + CSV from the start
python simulate.py --car --record --params params/classic_out30.json
```

Without `--params` the car drives with `params/classic_circle.json`, and so does the simulator
(`CAR_PARAMS` in `driver/params.py` names the file for both). The car's files:

| File | |
|---|---|
| `params/classic_out30.json` | three clean laps of the pink mat (2026-12-23) |
| `params/classic_circle.json` | the same speeds, with turns that begin and end by the car's own circle ([design](docs/superpowers/specs/2026-12-24-lock-by-the-cars-circle-design.md)): in the simulator it stays on the road where the first file leaves it 16 times in 13 minutes. On 2026-12-24 it drove three laps of the pink mat in a row (85, 92 and 98 s), and also the second pink mat and the long white board. On the other white board, with a narrower road and round corners, its right turns began too early: since then a full lock waits until it ends near the road's middle (`path_wait`), not driven yet |
| `params/classic_circle_step1.json` ... `_step13.json` | the same turns, faster in small steps (below) |

The step files raise the speed one step at a time ([design](docs/superpowers/specs/2026-12-25-speed-steps-design.md)).
Drive each only after clean laps with the one before it. Speeds are in %. "Before a corner" is the limit with a line
across the road near ahead; up to step 9 it is also the speed for the later part of a turn. "Full lock" is the speed for the
first part of a turn, and from step 10 on for all of it.

| Step | Straights | One edge in view | Before a corner | Full lock | New in this step | Laps of the pink mat |
|---|---|---|---|---|---|---|
| 1 | 7.06 | 6.05 | 7.06 | 7.06 | speeds only | clean, 71 s or less (steps 1-3) |
| 2 | 7.06 | 6.05 | 7.06 | 8.07 | faster first part of a turn | as step 1 |
| 3 | 7.45 (7.06 by the dashes alone) | 6.05 | 7.06 | 8.07 | speeds only | as step 1 |
| 4 | 8.4 | 7.06 | 7.06 | 8.07 | the throttle holds the speed (`speed_hold`) | 39.1, 41.6 s |
| 5 | 8.4 | 7.45 | 7.45 | 8.6 | speeds only | 38.9, 43.4 s, then off the road at the second U-turn: **do not use** |
| 6 | 9.2 | 7.8 | 7.8 | 9.2 | steers from where the car will be (`steer_ahead_s`) | 24-26 s, up to 2.5 cm over the line |
| 7 | 10.08 | 8.07 | 8.07 | 9.6 | a better place to begin a U-turn (`uturn_center_cm`) | 22.5, 24.3 s |
| 8 | 10.08 | 8.07 | 8.07 | 9.6 | locks that begin in time at speed (`path_rest_s`, `uturn_turn_at_cm_s`) | 23.5-24.3 s |
| 9 | 10.08 | 8.9 | 8.9 | 10.5 | speeds only | 20.9-22.3 s, at most 1 cm over the line |
| 10 | 10.08 | 10.08 | 8.9 | 10.5 | fast to the end of a turn (`corner_end_deg`) | simulated only: best 18.2 s |
| 11 | 10.92 | 10.92 | 10.08 | 10.5 | speeds only | simulated only: best 17.3 s |
| 12 | 11.76 | 10.92 | 9.5 (slower than step 11: it comes to the corners faster) | 11.3 | speeds, and an earlier end of the turn before a U-turn (`uturn_center_cm`, `uturn_past_deg`) | simulated only: best 16.2 s |
| 13 | 12.6 | 11.76 | 9.5 | 11.3 | speeds only, and only between the turns | simulated only: best 15.8 s |

Step 9 is the fastest file driven on the real car (2026-12-25). On the first white board it took 18.5-19.8 s a lap and
crossed no line. Steps 10-13 have not been driven yet.

The same window, on the live camera of the car: the driver gets the car's frames and its
commands go to the car over UDP, about 20 times per second. It always drives on the newest
frame (older ones are dropped), with the measured `car` calibration. There is no track map
and no off-track detection; the chips show the clock, how old the newest frame
is (`VIDEO 0.05 s`), the laps, and what the driver is doing.

**Laps.** The car's own camera counts them: `Laps 3`, `Last 18.9 s`, `Best 18.5 s`. Each lap is also printed in the
terminal:

```
[10:42:07] lap 3: 18.9 s (best 18.5 s)
```

- A lap is once around the road from where the car began to drive; there is no need to start at the start line. Laps
  driven by hand count too.
- The car is found on the four traced boards (`real_mat`, `real_mat2`, `real_board`, `real_board2`) by the lines it
  sees. If it is not found within 6 s, a lap is 360 degrees of turning instead, which is less exact.
- After a stop of 3 s or more the count begins again at 0 when the car drives on, and the best time stays. `R` clears both.
- Each board has its own best time. A car that is carried back by hand has not driven a lap.
- The count runs in a process of its own and never steers the car. If it fails, the lap chips disappear and the car
  drives on.

**The car's battery.** The icon in the top right corner shows how good the car's battery is, 0 to 4 bars. It is judged by
how fast the car drives for the throttle it gets, not by a voltage, so it is an estimate. It is grey until the car has driven a
few seconds, and it is shown only with a file that has `speed_hold` (step 4 and later). Worked out for 12 recorded drives, it
stood at 4 bars after charging and fell to 1 or 0 by the last drives: charge the car then.

Drive with the laptop **plugged in**: on its own battery the driver takes almost twice as long for a frame.
Plugged in, a frame's command goes out about 22 ms after the frame came in (90 % within 30 ms), and
the driver uses all of the camera's 25 frames a second (a recorded drive played through the window at
2560x1440, recording on, 2026-12-24). The camera's own delay, about 0.1 s, comes before that. In Auto
the driving comes first: while a newer frame waits the window is not drawn, for up to 0.15 s. When
fewer than 15 frames a second reach the driver the window says so once, and whether the computer or
the video is the slow one.

The window opens in **Manual at speed 0**: the car only moves after `W` (drive by hand, for
example to the start line) or `M` (the driver takes over). The keys are those of the
simulator, with these differences:

| Key | On the car |
|---|---|
| `SPACE` | stop now: Manual, speed 0, wheel straight, stop sent at once. If `W` is still held, it counts only after it is released |
| `P`, `ESC` | the car stops while paused or in the menu, and goes on in Manual at speed 0 |
| `R` | stops the car, forgets the lane, and starts the clock and the laps from 0 |
| `T` | does nothing (one real track) |
| `C` | measures the camera's angle (pitch and yaw) for about a second, while the car stands still, centred and straight, on a straight road. Press it before the first `M`: the angle changes when the camera is touched or put back on its magnet. `M` without it drives all the same, and the window says so |
| `[`, `]` | move the steering byte for straight (wheel 50) one byte left / right, shown on screen, to find where the car really drives straight; it lasts until the window closes (then set `STEERING_BYTE_CENTER` in `core/controls.py`) |
| `.`, `1`-`9`, `0` | lock Auto's speed at 5 %, 10-90 %, 100 %; two digits within a second lock that speed (`1` `5` = 15 %, `0` `7` = 7 %) (the driver still steers, and may still stop or back up); lock it in Manual before `M`. In Manual, `W` then drives at the locked speed at once and `S` stops (for measuring on a bare floor: `python -m tools.tile_odometry`). The same key again unlocks, and so does `R`; `SPACE` stops but keeps the lock. For measuring the speeds: `python -m tools.speed_from_video` |

Reverse always reaches the car: below 0 `S` backs up (up to 30 %), and the driver backs up
when it loses the road (the ladder above).

The car also stops by itself when:

- the newest frame is older than 0.5 s (a `NO VIDEO` banner shows). Driving goes on when
  frames come back, unless the video was gone for more than 2 s: then Auto ends, and the car
  waits in Manual at speed 0;
- the window has not sent a command for 0.3 s (a frozen window). A lost WiFi does not end
  the sending: when the car is in reach again, it gets the current command (stop, if the
  video was lost too);
- the window is closed, the program quits or crashes, or Ctrl+C is pressed in the terminal.

Recordings (`V`, or `--record`) go to `output/car_<date>_<time>_original.mp4`, `_overlay.mp4`
and `.csv`, at the camera's size and frame rate. Each CSV row holds the command that was
really sent, so it is stop where the car was stopped.

If no video arrives within 5 s, it exits with a hint to check the WiFi.

**First run, with the wheels in the air** (the car on its box):

1. `python simulate.py --car`, and check that the picture is live and `VIDEO` stays below 0.1 s.
2. Manual: `A` and `D` turn the wheels left and right. If they turn the wrong way, set
   `STEERING_REVERSED = True` in `core/controls.py`.
3. `W`: the wheels spin; `SPACE` stops them at once.
4. `M` with a road in front of the camera (a sheet with two lines): the wheels turn toward
   the lane's center.
5. `M`, then cover the camera: after
   `memory_timeout_s` the wheels spin backward slowly for up to 2 s (straight, then turned),
   then forward slowly at full lock for 2.5 s, then stop.
6. Close the window while the wheels spin: they stop.
7. In Manual with the wheels spinning, switch the car off and on again, or walk out of WiFi
   range: when it reconnects, the wheels must stay stopped. This shows what the car does
   when its packets stop.
8. On the mat, after the steps above: drive in Auto and turn the car by hand, about 60-90°.
   Watch it find the road again.

### The car's true path, from a phone above the mat

```bash
python -m tools.phone_path --video <phone.mp4> --commands output/car_X.csv   # add --flip to turn the mat by 180°
```

Film the drive from above with a hand-held phone, with the whole pink sheet in view at least
once (`--sheet 100x70` is its size in cm). The tool straightens the mat, follows the yellow and
black car and writes `<video>_path.png` (the path on the mat, coloured by speed) and
`<video>_path.csv` (time in the video, x, y, heading of travel, speed) to `output/`. With the
drive's CSV it also lines the two up by the turning and prints the full locks (degrees turned,
speed, turn rate, radius from the chord) and the steady speed of each command. Which end of the
mat is which cannot be told from the sheet: x runs along its long side, and `--flip` turns it.

## Tuning and benchmark

```bash
python tune.py --workers 4                           # writes params/tuned.json + params/tuned_report.md
python tune.py --workers 4 --resume                  # go on after an interruption
python benchmark.py --params params/tuned.json --videos <folder> --workers 4 --groups all --mode headless --seconds 60 --out params/tuned_benchmark.md
```

The tuner searches the ranges in `params/search_space.json` (random search, then a local
refinement around the best). It races every candidate on 16 random A0 tracks, with the
realism effects on and the camera a little off its calibration on purpose. The score is the
mean over the races of the laps in 60 s minus 0.25 per exit, and a race ends when the car is
not back on the road within 5 s. So a driver that gets back on the road by itself ranks
above one that does not. Progress is saved after
every batch, so `--resume` goes on from the last saved candidate.

The benchmark compares parameter sets on scenarios the tuner never sees. By default these are
the tracks like the real ones (below); `--groups all --mode headless --seconds 60` gives the
older tables: other random tracks, the dark mat, the white board and the boards, plus the
reference videos with `--videos`.

### The benchmark that counts (2026-12-15)

```bash
python benchmark.py --params params/real_speeds.json --workers 3        # real_mat + narrow, marshal, 120 s
python benchmark.py --params params/tuned.json --groups all --mode headless
```

On the old wide loops (the random A0 tracks and boards before 2026-12-15) the driver lapped with no exits,
while the real car does not make a full lap of the pink mat without being lifted. So by
default the benchmark runs only the tracks like the real ones: the real pink mat and the
narrow boards (12-15 cm roads, very tight turns). It runs them in marshal mode (the car is put back on the road
when it leaves it, as with the real car), with the measured speed table and command delay, 120 s a race, and
reports **exits per lap**: how often the car would have to be lifted back.

| Parameters | Real mat (10): laps / exits per lap / lapped | Narrow boards (20) |
|---|---|---|
| defaults | 0.00 / - / 0% | 0.10 / 0.0 / 0% |
| `params/real_speeds.json` | 0.96 / 9.6 / 40% | 2.09 / 1.0 / 100% |

The default speeds were chosen for the old, faster speed model; on the measured car they
fall at or near the dead zone (on the real mat the car does not move at all, on the narrow
boards it crawls), so the defaults need re-tuning for the real car. The real-car settings drive, but leave the real mat about ten times a lap, as the
real car does. Most of those exits are in corner turns that start before the inner corner of the bend
and cut it.

On the new A0 and board shapes (`--groups random board`, same settings, 2026-12-15) the
real-car settings lap every race: 1.42 laps a race and 0.46 exits per lap on the A0 tracks,
1.81 laps and 1.0 exit per lap on the boards. The defaults barely move there either (0.15
and 0.12 laps a race).

`--workers` is the number of races run in parallel. Each one is a full process, so keep it
well below the number of CPU cores: on a laptop, 4 is safe. A full tuner run (200
candidates) takes about 3 hours with 4 workers.

### Floor sweep (2026-12-13)

```bash
python -m sim.floors --workers 4 --out output/floors.md      # every group on every floor
python -m sim.floors --floors light_wood beige_wood --groups real_mat narrow
```

The same races on each floor around the sheet (default driver, 60 s races; laps driven,
mean exits, share of races that ended off the road). The benchmark also has the groups
`narrow` and `real_mat`.

| Floor | Narrow boards (20): laps / exits / stuck | Real mat (10) | Boards (20) |
|---|---|---|---|
| `light_wood` | 1.33 / 1.85 / 85% | 0.34 / 2.30 / 100% | 5.06 / 0.10 / 5% |
| `beige_wood` | 1.06 / 2.40 / 85% | 0.29 / 2.30 / 100% | 5.26 / 0.00 / 0% |
| `wood` | 1.29 / 1.90 / 80% | 0.33 / 2.10 / 100% | 5.22 / 0.00 / 0% |
| `grey_wood` | 1.56 / 2.10 / 80% | 0.33 / 1.70 / 100% | 5.25 / 0.05 / 0% |
| `tiles` | 1.50 / 2.10 / 75% | 0.42 / 3.60 / 90% | 5.25 / 0.00 / 0% |
| `light_tiles` | 1.71 / 2.65 / 60% | 0.42 / 2.90 / 100% | 5.22 / 0.10 / 0% |
| `dark_mat` | 1.28 / 2.20 / 80% | 0.35 / 1.50 / 100% | 5.22 / 0.00 / 0% |
| `dark_carpet` | 1.33 / 1.95 / 65% | 0.41 / 1.60 / 100% | 5.04 / 0.10 / 0% |

The floor makes little difference; the turns do. Ordinary boards are lapped about five
times with almost no exits on every floor. On the narrow boards and the real mat the
current driver leaves the road at the first turn tighter than it can drive on the center
line: on the real mat 79 of the 80 races end off the road, about a third into the first
lap. The seam between the sheet and the floor that misled the real car is not
reproduced here yet.

### Latest run (2026-12-09)

This run was made before the exit penalty: a race then ended at the first exit, and the
score was the mean laps. It has not been repeated with the new score yet.

With the measured car and lens, and the look-ahead range widened to 6-16 cm. The tuned values
are **not** the defaults: they score much better on the training tracks (4.46 laps against
2.73), but on the held-out tracks they are not clearly better where it matters, and on the
reference videos they see both edges or the dashes less often.

| Parameters | Random tracks, mean laps (20) | Dark mat, one lap (40 seeds) | White board, one lap (40 seeds) | Videos (BOTH_EDGES + DASHES / LOST) |
|---|---|---|---|---|
| defaults | 4.05 | 36/40 | 40/40 | 40/8, 54/7, 62/5, 60/0 |
| `params/tuned.json` | 6.20 | 37/40 | 38/40 | 52/8, 51/7, 49/5, 52/0 |

The tuned set drives faster and steers toward a point farther away (look-ahead 15.9 cm, at
the top of its range, against 9 cm), with a stronger steering gain (1.23) and a stronger
turn memory. On the dark mat and the white board the one-lap differences are within chance.
Full tables: [params/tuned_report.md](params/tuned_report.md),
[params/tuned_benchmark.md](params/tuned_benchmark.md).

The real track's size decides which set is better: the traced tracks are scaled to a guess
(see [The car](#the-car)), and the white board earlier turned out to be very sensitive to it.
So measuring the real track comes before changing the defaults.

## Quick start: drive the car manually

The course provided a starter script that already connects to the car and drives it.
It is copied unchanged into [starter/beginner_car_control.py](starter/beginner_car_control.py)
(source: [naomital/my-car-control](https://github.com/naomital/my-car-control/tree/master)).

1. Turn on the car and connect your computer to the car's WiFi network.
2. Check the video in VLC first: `Media > Open Network Stream` → `rtsp://172.16.11.1/live/ch00_1`.
3. Install and run:

   ```bash
   pip install -r requirements.txt
   python starter/beginner_car_control.py
   ```

4. Click the video window and set the keyboard to English.

| Key | Action |
|---|---|
| `A` / `D` | steer left / right |
| `C` | center the steering |
| `W` / `S` | forward / backward |
| `SPACE` | stop the throttle |
| `X` | full stop + center |
| `P` | save a screenshot to `starter/assets/` |
| `Q` / `ESC` | quit (stops the car first) |

### Car protocol (from the starter script)

| | Value |
|---|---|
| Car IP | `172.16.11.1` |
| Video | RTSP, `rtsp://172.16.11.1/live/ch00_1` |
| Control | UDP port `23458`, 16-byte packet, resent about 20 times per second |
| Steering | byte 9, `0x80` = straight, range used `0x40`–`0xC0` |
| Throttle | byte 10, `0x80` = stopped, above = forward, below = reverse (starter uses `0x76`) |
| Checksum | byte 14 = XOR of bytes 9, 10, 11 |

Our autonomous controller will reuse this same packet format; only the source of the
`steering` / `throttle` values changes from the keyboard to the lane-following code.
A negative `speed` is sent as reverse, below `0x80`.

## Open questions for the real car

- [ ] `STEERING_REVERSED`: does wheel > 90 really turn right?
- [ ] `SPEED_MAX_BYTE`: the fastest throttle byte that is still controllable on the track.
- [x] `SPEED_FLOOR_BYTE`: the least throttle that starts the car: `0x88`. Measured from a
      standstill (2026-12-13): on the floor it started at `0x85` and `0x88` in two runs (not at
      `0x86` in one); on the mat `0x84` stood still and `0x88` crawled. Steady from about `0x8A`.
- [x] Camera: height above the floor (3.0 cm) and the lens (f = 305 px, horizon row 199),
      measured from a ruler on the floor (see [The car](#the-car)).
- [x] Steering range: full lock at bytes `0x40` / `0xC0`, 19° (`tools/steering_range.py`).
- [ ] The real track: road width and tightest turn, to size the simulated tracks.
- [ ] Is steering proportional, or only left / straight / right?
- [ ] **Braking with reverse.** The car can drive backward (throttle below `0x80`). When the
      controller lowers the speed before a hairpin, the real car keeps rolling. Check whether
      a short reverse pulse works as a brake, whether the car needs a sequence first
      (brake → stop → reverse, as some RC controllers do), and how fast it slows down. If it
      works, add braking to the controller as a separate action, without changing the
      0–100 speed range (the assignment needs no reverse driving).

## Resources

- Course starter code: <https://github.com/naomital/my-car-control/tree/master>
- FPV videos from the car (the two Google Drive links in the assignment):
  [folder 1](https://drive.google.com/drive/folders/1jj92klRiupMEFItmWtfEUqrbJhAcGD6k),
  [folder 2](https://drive.google.com/drive/folders/1zMIV-rVv_wuREcIlwvaJFOS4YzLVBvpX?usp=sharing)

## License

Apache 2.0, see [LICENSE](LICENSE).
