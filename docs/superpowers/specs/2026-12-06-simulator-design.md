# Simulator: an FPV race simulation for tuning and showing the driver

Date: 2026-12-06
Status: approved by the user on 2026-12-06 (builder check done; Claude's calls are marked)
Issue: #1
Builds on: [2026-12-04-core-controls-design.md](2026-12-04-core-controls-design.md),
[2026-12-04-lane-following-design.md](2026-12-04-lane-following-design.md),
[2026-12-06-wheel-percent-design.md](2026-12-06-wheel-percent-design.md)

## Intent

The car is scored on laps completed in 1 minute without leaving the track, and the goal is
as many laps as possible. Fast laps come from tuning: look-ahead distances, steering gain
and how fast to take each kind of turn. Tuning on the real car is slow, risky and
limited to the tracks we happen to have, so it is done in a simulation.

The simulator's **main job is tuning the driver for fast laps** (user's decision). For that
it must see what our camera sees, move like our car, and run many races quickly. It also
lets us develop and check the driver before the real car is available.

## Goals

- Run the existing driver (`driver.Driver`) unchanged: the simulator renders an FPV frame,
  the driver returns a `Command`, the simulated car moves.
- Camera frames that look like the real FPV videos to the driver: same camera geometry, a
  low wide view of the floor, the same kinds of markings, plus delay, bounce, blur and
  compression.
- Car motion close to a mini RC car: steering that turns at a limited rate, speed that
  builds up, and video delay between what happens and what the driver sees.
- Tracks: mostly random hand-drawn tracks on a white A0 sheet, plus the dark mat and the
  white board traced from the videos, because the race track is not known in advance.
- A 1-minute race with lap counting, best lap and off-track detection.
- A "race broadcast" window (option B, user's decision) with manual driving and an
  Auto/Manual switch.
- A headless mode much faster than real time, used by a tuner that searches the driver's
  parameters and writes the parameters JSON that `drive.py --params` already reads.
- Recording in the same format as real runs: original video, overlay video, CSV
  (`time, frame, wheel, speed, center_offset`) at the simulation frame rate.

## Non-goals

- A 3D world. Only the floor matters to the driver; above the horizon is a flat backdrop.
- Real physics (tyre slip, collisions, suspension). A kinematic model plus a few delays.
- Lens distortion. The driver assumes a pinhole camera; the simulator uses the same model.
  If the real lens turns out to bend lines a lot, that is a later change to both.
- Benchmarking on real videos, the SRS, the technical review of simulators, the
  smartphone app. Separate issues.
- Sending commands to the real car.

## Anti-goals (would be a failure even if it "works")

- A simulator easier than reality: perfectly clean lines, no delay, instant steering. The
  tuner would then pick parameters that crash the real car.
- Parameters tuned to one track's exact shape (overfitting). Tuning must be judged on
  tracks it did not train on.
- A second copy of the driving logic inside the simulator. The simulator calls the same
  `Driver`, `overlay.draw` and `csv_row` as `drive.py`.
- Hard to run for someone who is not a programmer (KISS): one
  `pip install -r requirements.txt`, one command to play.

## Constraints and known facts

- **The race track is not known in advance (user's decision).** Tracks are expected to be
  drawn on **A0 paper** (84.1 × 118.9 cm), so on most tracks the road
  is **white paper with drawn lines**, like `4.mp4`, and the sheet lies on some floor. The
  dark mat is only one possible track. The simulator and the tuner are built around this:
  the main case is a hand-drawn track on a white A0 sheet.

- Frames: `FRAME_WIDTH × FRAME_HEIGHT` = 640 × 360, 25 fps (the reference videos are 25 fps).
- The driver's camera model is in `driver/params.py`: flat floor, pinhole, camera height
  6 cm, focal length 370 px, horizon row 177 (`dark_mat`) or 174 (`white_board`). The
  bird's-eye view is 80 × 100 cm at 4 px/cm and starts 13 cm in front of the camera. All of
  these are estimates until calibration day.
- The driver's car geometry: wheelbase 7 cm, camera 4 cm in front of the rear axle, max
  steering angle 30°. Also estimates.
- The road is about 30–32 cm wide on the dark mat (estimated from the videos). Right in front of
  the car the camera sees only about ±11 cm to the side, so the driver mostly follows the
  dashes or one edge there.
- The driver takes about 16–18 ms per frame. A 60 s race is 1500 frames, so one race costs
  about 30 s of CPU for the driver alone. Rendering must stay well below that, and the tuner
  runs races in parallel processes (the development laptop has 16 logical cores).
- Video delay over WiFi is about 0.1 s or more (lane-following spec).
- Source material (not in git; in the user's Downloads folder): the project brief
  `I2SE_Exe4.docx.pdf` (page 1 has a top-down photo of the mat), `demo1.mp4` (third person,
  dark mat), `demo2.mp4` (third person, white board), and the four FPV videos. Claude traces
  the layouts from these by script, looking at the images; no tracing tool is built.
  Committed to git (Claude's call): the traced track JSON files and one small backdrop
  image cut from a frame with no people in it. The videos stay out of git.
- **One camera for every track** (Claude's call): our car has one camera, so every
  simulated track is rendered with the same camera, equal to the `dark_mat` calibration,
  and the driver always runs with `camera="dark_mat"`. The `white_board` calibration came
  from `4.mp4`, which may be another group's camera, so it is not used by the simulator.
- Track widths: the dark mat road is drawn 32 cm wide (the `driver/params.py` estimate).
  The white board road is drawn 18 cm wide (same file's estimate from `4.mp4`). Random A0
  tracks pick a width between 15 and 30 cm (Claude's call: a loop with real turns does not
  fit on A0 with a much wider road), so the tuned driver covers both.
- Windows, Python 3.13, OpenCV, NumPy; the repo path contains Hebrew letters (use
  `cv2.imdecode(np.fromfile(...))` to read images, not `cv2.imread`).
- New dependency: `pygame` (2.6.x) for the window and the keyboard, because the OpenCV window
  cannot tell when a key is released, and manual driving needs held keys.

## Approaches considered

1. **Our own simulator in Python (chosen by the user).** Render the floor through the same
   camera model the driver uses, move a simple car model, show it in pygame. The camera
   matches ours exactly, it installs with pip, and headless races run fast. Costs: we write
   it all, the world is flat, physics is simple.
2. **Donkey Car simulator (Unity).** Nice 3D graphics and real physics, ready tracks. But it
   is a heavy download, its camera and tracks are not ours and would need adapting, the
   socket link adds its own delay, and tuning runs are slow. Rejected.
3. **Duckietown gym.** Built for lane following, but by its own docs the pip version is old
   and unmaintained, with pinned library versions, and its world looks nothing like our mat.
   Rejected.

Approaches 2 and 3 go into the technical review (separate issue) as the reasons for 1.

## Design

### Overview

```
track (centerline + style)  ─►  texture (top-down image of the floor, px per cm)
car pose (x, y, heading)    ─►  camera render ─► FPV frame 640×360 ─► (delay queue) ─► Driver.step
                                                                                      │
car model  ◄── actuator lag ◄── command queue (delay) ◄────────── Command(wheel, speed) ◄┘
race: laps, off-track, clock, recording
```

One simulation step = one video frame, `dt = 1/25 s` (Claude's call: matching the real
camera keeps "frame" in the CSV meaning the same thing as on a real video). Everything is
deterministic for a given seed, so a race can be replayed and tests can rely on it.

### Tracks

A track is data, not an image (Claude's call). It is a closed **centerline** (list of points
in cm), a **road width** along it (can vary), and a **style**. From this the simulator draws
a top-down texture at a fixed scale and answers geometry questions (where is the car along
the lap, how far from the center).

Why not use a photo of the mat as the texture: the whole mat in a photo is a few hundred
pixels wide, about 0.2 px per cm, while the camera sees the floor 13 cm away at several
pixels per cm. A photo would be a blur exactly where the driver looks. Drawing the track
gives sharp lines at any distance.

Texture scale: 8 px/cm (Claude's call: twice the driver's bird's-eye scale, so the render
does not lose detail the driver could see; a 2 × 3 m mat is 1600 × 2400 px, fine in memory).

Styles, each a set of drawing rules:

- **dark mat:** dark blue-grey asphalt, white edge lines, white dashed center line,
  red/white curbs on the outside of turns, sand and grass around the road, and the
  distractors the driver must ignore: chevrons (">>>"), the checkered start line, crossing
  stripes, the "P" area. Light fabric folds as soft shading bands.
- **white paper (the main style):** white paper, edge and center lines drawn by hand with
  a marker: a slight wobble, uneven thickness, small gaps, dashes of uneven length. Mostly
  black ink, sometimes another marker colour (blue, red, green), since the driver does not
  depend on colour. Paper effects: slight off-white tint, faint creases and shading. The
  sheet lies on a floor, drawn outside the sheet's edge: the dark mat (as in `4.mp4`), grey
  floor tiles, or a wooden table.

The three track sources:

1. **Dark mat:** the layout traced from the top-down photo of the mat in the project brief
   (page 1) and checked against `demo1.mp4`, scaled so the road is 32 cm wide. Stored as a
   JSON file of centerline points. Its real size is measured on calibration day and the file
   is rescaled then.
2. **White board:** the layout traced from `demo2.mp4` and `4.mp4`, same format, white
   paper style.
3. **Random A0 generator (the main source):** smooth closed loops from random control
   points, starting where the road is straightest (least turning over the 10 cm before the
   start and the 15 cm after it; added in #9: a start at a polygon corner sent the car from
   standstill straight into a tight turn), fitted inside an A0 sheet (portrait or landscape) with a margin of half the road
   width plus a few cm from the paper edge. Limits so they stay drivable: a minimum turn
   radius on the centerline of 15 cm (Claude's call: the car's tightest circle at 30°
   steering and 7 cm wheelbase is about 12 cm, plus margin; 20 cm was tried first, but an
   A0 sheet leaves only about 55 cm across for the centerline, so almost only rectangles
   fit), no self-crossing, enough room
   between neighbouring sections that they do not touch, road width varying by up to ±15 %
   along the lap. Shapes range from a simple oval to S-bends and hairpins. Style: white
   paper 80 % of the time, dark mat 20 % (Claude's call: the dark mat stays in the mix
   because it is the one real track we know). A seed picks the track, so "random track 7" is
   always the same track. The sheet size is a parameter, in case the real tracks use two
   sheets or another size.

The start/finish line is the first centerline point; the car starts on the centerline just
before it, facing along the lap.

### Car model

A kinematic bicycle model (Claude's call: it is the model pure pursuit itself assumes, and
at these speeds a small RC car does not slide much):

- State: position (cm), heading, speed (cm/s), steering angle.
- **Steering:** `wheel` 0–100 maps to a target steering angle (50 = straight, ±max angle at
  0 / 100). The actual angle moves toward the target at a limited rate (deg/s).
- **Speed:** `speed` 0–100 % maps to a target speed up to `max_speed_cm_s`. The actual speed
  approaches it with a time constant (motor and inertia), faster when slowing down than when
  speeding up. No reverse.
- **Delays:** the command reaches the car after a command delay; the frame reaches the
  driver after a video delay (most of the real delay is video). Both are whole frames
  (Claude's call: simple and enough at 25 fps).
- **Small randomness**, all seeded: a steering offset (real cars rarely go straight at 50),
  a little speed noise.

All of these numbers live in one `SimParams` object with defaults in code, loadable from
JSON like the driver's `Params`, with the same strict checks (unknown keys, wrong types,
NaN). Defaults (Claude's estimates, to be replaced by measurements on calibration day):
wheelbase 7 cm, max steering 30°, steering rate 300 °/s, max speed 150 cm/s, speed time
constant 0.3 s up / 0.15 s down, video delay 3 frames (120 ms), command delay 1 frame, car
footprint 10 × 5 cm. The car geometry defaults must equal the driver's defaults so they
start in agreement.

**What "speed 100 %" means** (Claude's call): in the simulator, 100 % is
`max_speed_cm_s`; on the car it is `SPEED_MAX_BYTE`. The tuned speed table is in percent,
so it is only valid while the two agree. On calibration day we measure the real car's speed
at `SPEED_MAX_BYTE` and set `max_speed_cm_s` to it, then tune again. To make the link
visible, the tuner writes the `SimParams` it used next to the tuned parameters
(`params/tuned_sim.json`), and its report prints `max_speed_cm_s`.

### Camera render

- **Floor:** for every pixel below the horizon, the camera model gives the floor point it
  sees relative to the car (computed once, since the camera is fixed to the car). Each frame
  this map is rotated and moved to the car's pose and the texture is sampled with
  `cv2.remap`. The camera model is the same flat-floor pinhole as
  `driver.params._estimated_calibration` (height, focal length, horizon row), so with
  matching numbers the driver's bird's-eye view of a simulated frame is geometrically
  correct.
- **Above the horizon:** a backdrop strip cut from real FPV frames of the lecture hall (the
  upper part of a frame, without people), repeated around 360° and shifted with the car's
  heading. A soft blend at the horizon line.
- **Realism effects** (each a `SimParams` value, on by default, off for tests that need a
  clean frame):
  - camera bounce: small random pitch and roll each frame, more at higher speed;
  - motion blur at speed (blend with the previous frame);
  - brightness and colour shift per race, and a slight vignette;
  - JPEG compression at a quality similar to the WiFi stream, and a little noise.
- **Camera mismatch on purpose:** the simulated camera's height, focal length and horizon
  can differ slightly from the calibration the driver uses (a `SimParams` option, used by
  the tuner, see Training). The real calibration will never be exact, so the tuned
  parameters must survive that.

### Race rules and scoring

- A race lasts 60 s of simulated time (1500 frames).
- **Progress** is the car's position along the centerline (arc length). A lap counts when
  the car crosses the start line going forward after covering the lap (driving backwards
  over the line does not count). Lap times and the best lap are recorded.
- **Off-track** (Claude's call, strict, matching "stay in the lane"): any corner of the car
  footprint is beyond the outer side of an edge line. The road here is everything between
  the two edge lines; the dashed line splits it into two lanes, but the driver follows the
  road center and the course races one car at a time.
- What happens after an off-track depends on the mode:
  - **broadcast window:** a short "OFF TRACK" banner, the counter goes up, and the car is put
    back on the centerline at the nearest point, stopped (Claude's call: like a marshal, so
    the demo keeps going);
  - **headless race (tuning and benchmark):** the race ends at the first off-track. Its
    score is the laps driven until then (with the fraction of the current lap), the same as
    the real rule: laps count only while you stay in the lane.

### Broadcast window (option B)

Full-window camera, like a TV race broadcast (layout as in the approved sketch, option B):

- The camera frame fills the window (640 × 360 scaled up to the window, default
  1280 × 720). On it, the yellow lane center and the `Wheel: 55%` / `Speed: 60%` text,
  drawn by the existing `driver.overlay.draw`, so it looks exactly like the real-video
  overlay.
- Top: chips with lap number, best lap time, and the race clock `0:42.3 / 1:00`.
- Top right: a mini map of the whole track with the car's position and a short trail.
- Bottom left: a round speed gauge (percent) and a steering wheel that turns with `wheel`.
- Bottom right: the Auto / Manual switch.
- Colours from the track itself, as in the sketch: asphalt grey, curb red and white, lane
  yellow `#ffd23f`.

Keys:

| Key | Action |
|---|---|
| `M` | switch Auto / Manual |
| `W` / `S` | manual: speed up / slow down (to 0, no reverse) |
| `A` / `D` | manual: steer left / right while held; the wheel returns to 50 when released |
| `R` | restart the race |
| `T` | next track (random A0 tracks, then the white board and the dark mat) |
| `V` | start / stop recording |
| `P` | pause |
| `ESC` | quit |

In Manual mode the driver keeps running, so the yellow line still shows what it sees; only
its command is ignored. Manual commands go through the same delays and car model, so manual
driving feels like the real car.

The window runs at real time (25 fps). If a frame takes longer, the simulation slows down
rather than skipping physics steps (Claude's call: the race clock stays exact).

### Recording

Pressing `V` in the window, or passing `--record` on the command line, writes into
`output/` the same three outputs as `drive.py`:

- `<name>_original.mp4`: the simulated camera frames, as the driver received them;
- `<name>_overlay.mp4`: the same frames with the overlay;
- `<name>.csv`: one row per frame via `core.controls.csv_row`.

The writing code is shared with `drive.py`, not copied.

### Headless mode, training and benchmark

**Headless race:** the same simulation without a window, as fast as the CPU allows. Returns a
result: laps (with fraction), off-track or not and when, lap times, share of frames per
confidence level, mean absolute `center_offset`.

**Training (tuner)** (Claude's calls, KISS, no new dependencies):

- A **search space** file lists which driver parameters may change and their ranges, e.g.
  steering look-ahead, steering gain, speed look-ahead, the speeds in the speed table, the
  confidence caps, the speed rise per frame.
- A **scenario set** (user's decision: the race track is unknown, so train for any track):
  random A0 tracks only, by default 12 of them (fixed seeds), each with fixed seeds for the
  randomness, the realism effects on, and the camera mismatch on. The traced dark mat and
  white board are **not** trained on; they are kept for the benchmark as real layouts the
  tuner never saw.
- **Search:** random search first (many candidates across the ranges), then a local
  refinement around the best (change one parameter at a time, keep what helps). Every
  candidate is judged on the whole scenario set with the same seeds, so candidates are
  compared on identical conditions.
- **Score:** the mean laps over the scenarios, using the headless rule (a race ends at the
  first off-track). A candidate that leaves the track anywhere loses the rest of that race,
  so safety is part of the score without a hand-set penalty.
- Races run in parallel processes.
- Output: the best parameters saved with `driver.params.save_params` (e.g.
  `params/tuned.json`), plus a short report of what was tried.

**Benchmark:** a fixed set of scenarios the tuner never sees: other random A0 track seeds,
the traced white board, and the traced dark mat, run for a given parameters file. Prints and saves a table
per scenario: laps, off-track time, best lap, share of `LOST` frames, mean
`|center_offset|`. Comparing default vs tuned parameters on this table is the evidence for
the report.

### Command line

```bash
python simulate.py                       # broadcast window, random A0 track, Auto
python simulate.py --track white_board --params params/tuned.json
python simulate.py --track random:7 --record
python tune.py --budget 200              # search, writes params/tuned.json
python benchmark.py --params params/tuned.json
```

Exact flags are the builder's, but these four uses must work.

### Code layout (Claude's call)

```
sim/
  params.py       SimParams: car, delays, camera, effects; load/save JSON
  track.py        Track: centerline, width, style; progress and distance-to-center queries
  draw.py         Track -> top-down texture (styles, markings, distractors)
  tracks/         dark_mat.json, white_board.json (traced layouts)
  generate.py     random track generator
  car.py          kinematic bicycle model, steering rate, speed lag
  camera.py       FPV render: floor remap, backdrop, effects
  race.py         one race: step loop, delays, laps, off-track, result
  broadcast.py    the pygame window (option B)
  assets/         backdrop strip
simulate.py, tune.py, benchmark.py
tests/sim/        tests for each module
```

### Testing (what must be true)

- **Geometry agreement:** a simulated straight road, rendered with the camera equal to the
  driver's calibration and effects off, gives a driver road width within a few percent of the
  track width and a center offset near 0. The same for a car shifted 5 cm to one side.
- **Closed loop:** with default driver parameters, the driver completes at least one lap of
  the dark mat track, of the white board track and of a simple random A0 oval in 60 s
  without leaving the track (the minimum to qualify), effects on. If it does not (Claude's call on what may change):
  - a real bug in the driver found this way is fixed in the same branch, with a test that
    fails first, like any bug;
  - driver default values may be changed if the change is also checked on the real videos
    (`drive.py` confidence shares must not get worse);
  - the realism effects are never weakened below the stated defaults just to pass;
  - if none of that is enough, the test is marked as an expected failure with the reason,
    and the problem goes to its own issue (after asking).
- **Car model:** constant wheel gives a circle of the expected radius; the steering angle
  moves no faster than its rate limit; speed approaches its target with the given time
  constant; the delays shift commands by exactly the given frames.
- **Laps:** driving forward around the track counts laps; reversing over the start line
  does not; off-track is detected at the edge line.
- **Generator:** for many seeds, tracks are closed, never cross, respect the minimum radius
  and spacing, and the same seed gives the same track.
- **Determinism:** the same seed and parameters give the same race result.
- **Realism check (manual, for the report):** side-by-side images of a real frame and a
  simulated frame at a similar spot on the dark mat and the white board; and the driver's
  share of confidence levels on simulated vs real dark-mat runs, which should be similar.

### Performance targets

- Broadcast window: steady 25 fps on the development laptop.
- Headless: rendering plus car under 5 ms per frame, so a 60 s race takes about the driver's
  own 25–30 s on one core; the tuner runs as many races at once as the CPU has cores.

## Left to the builder

- Exact drawing of every marking (sizes, colours), as long as they match the reference videos
  by eye.
- How the backdrop is cut and stored.
- How the texture is sampled to avoid shimmering on far dashes (filtering, mipmaps, render
  size).
- The exact random search budget and refinement step sizes.
- Window details beyond the list above (fonts, animation), following the sketch.
- Whether `SimParams` shares loading code with the driver's `Params`.

## Delivery in parts (one issue each, in this order)

1. Simulation engine, headless: tracks (A0 generator, dark mat, white board), drawing, car,
   camera render, race, recording (including moving the video and CSV writing out of
   `drive.py` into shared code).
2. Broadcast window with manual driving.
3. Tuner and benchmark.

Each part gets its own implementation plan, written at the start of its issue
(Claude's call), so the plan for part 2 can use what part 1 actually built.
