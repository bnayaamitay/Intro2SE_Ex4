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
  sent to the car over UDP. No reverse.
- **Minimum to pass:** one full lap of the given track in under 1 minute, staying in the lane.
- **Target:** as many laps as possible in 1 minute.

## Scope

| # | Deliverable | Status |
|---|---|---|
| 1 | README: problem and scope | in progress |
| 2 | SRS (Software Requirements Spec) | todo |
| 3 | Short technical review of FPV car simulations | todo |
| 4 | A simulation as close as possible to the real car and video | todo |
| 5 | Control loop that drives the car in the simulation | todo |
| 6 | Overlay on real FPV video: lane center (yellow) + `Wheel %` / `Speed %` | todo |
| 7 | Training mechanism and benchmark (simulation and real video) | todo |
| 8 | Testing strategy | todo |
| 9 | Recorded races: original video, overlay video, CSV `time, frame, wheel, speed` at the original frame rate | todo |
| 10 | Live demo in class | todo |
| 11 | Summary of results | todo |

**Before we get a car** we have to show items 4–6: the yellow lane-center overlay with
the controls printed on a real FPV video, and the same controller driving in a simulation.

**Out of scope:** reverse driving by the driver (manual driving in the simulator may
reverse), obstacle avoidance, other cars on the track.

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
simulate.py                       # the race broadcast window (watch the driver, or drive)
core/controls.py                  # shared control units: wheel, speed, CSV row, car packet
driver/                           # the lane-following driver (frame in -> wheel, speed out)
sim/                              # the race simulator: tracks, car, camera, race (python -m sim.run)
tune.py, benchmark.py            # parameter search and the benchmark (see below)
params/                           # search space, tuned values, tuning report and benchmark table
tests/                            # pytest tests (run: python -m pytest)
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
| `speed` | 0–100 | percent of the calibrated max speed, 0 = stopped, no reverse |

Values outside the range are clamped. The overlay shows them as in the assignment's
example: `Wheel: 55%` (a bit right of straight), `Speed: 60%`.

Each CSV log row is `time, frame, wheel, speed, center_offset`. `center_offset` is where
the lane center was seen in the image: −1 = left edge, 0 = middle, +1 = right edge,
empty when no lane was found.

Calibration values for the real car (`STEERING_REVERSED`, `SPEED_MAX_BYTE`) sit at the
bottom of `core/controls.py` and will be set once we test the car.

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

### Results on the reference videos (2026-12-07)

FPV videos from the course folder, default parameters, estimated calibrations
(`dark_mat`, `white_board`; see `driver/params.py`). Share of frames per confidence level:

| Video | Track | Frames | Whole run fps | BOTH_EDGES | DASHES | ONE_EDGE | LOST |
|---|---|---|---|---|---|---|---|
| `2026110811243200.mp4` | dark mat | 893 | 28 | 0% | 58% | 31% | 11% |
| `2026110811251900.mp4` | dark mat | 712 | 28 | 0% | 55% | 34% | 11% |
| `2026110811270800.mp4` | dark mat | 736 | 28 | 1% | 60% | 29% | 10% |
| `4.mp4` | white board | 818 | 51 | 49% | 8% | 42% | 0% |

What this means:

- The driver itself takes about 16-18 ms per frame (55+ fps), well within real time.
  "Whole run fps" also includes decoding the 1080p file and writing a 1080p overlay video
  (about 26 ms per frame together); the live car loop does not have to write video.
- On the dark mat the camera is so low that, right in front of the car, it sees only about
  ±11 cm to the side while the road is ~30 cm wide, so it mostly follows the dashed line or
  one edge.
- Many `LOST` frames are moments where the (manually driven) car left the mat or looked at
  the floor; the driver then holds the wheel and slows down, as designed.
- Tuning the parameters is the next step (training in the simulation).

## Simulator (engine)

The simulator drives the same driver code on simulated tracks, so the driver can be tested
and tuned without the car. It draws the floor through the same camera model the driver
uses, moves a small car model (steering that turns at a limited rate, speed that builds up,
video and command delays) and keeps score: laps, best lap, leaving the track.
Design: [docs/superpowers/specs/2026-12-06-simulator-design.md](docs/superpowers/specs/2026-12-06-simulator-design.md).

```bash
python -m sim.run --track dark_mat              # one 60 s race, no window
python -m sim.run --track random:7 --record     # also save original video, overlay video and CSV
```

Tracks: `dark_mat` and `white_board` (traced from the reference footage), `oval`,
`wide_oval` (a bigger oval with gentle turns), `random:<number>` and `long:<number>`. The
same number is always the same track, and a random track starts where the road is
straightest.

- `random:<number>`: a random hand-drawn track on an A0 sheet (4-7 corners, lap 1.6-2.6 m,
  turns from 13 cm radius up, like the traced tracks). These are the training tracks.
- `long:<number>`: a long winding track on a 3 x 4 m mat, about two in three in the
  dark-mat style, for driving in the window: a lap of 12-22 m with 14-30 corners, at least
  one hairpin and one S-bend. The road follows the outline of a random shape grown from 45 cm grid cells, so
  arms of the shape become hairpins and dents become S-bends.

A race ends at the first time the car leaves the track, as in the real rule. With the
default driver (seed 0), 21 of `random:1` ... `random:30` and 6 of `long:1` ... `long:30`
are lapped without leaving the road; the others have narrow roads and tight turns in a row.
Design: [docs/superpowers/specs/2026-12-07-long-tracks-design.md](docs/superpowers/specs/2026-12-07-long-tracks-design.md).

<p align="center">
  <img src="docs/images/sim_vs_real.jpg" alt="Real FPV frames next to simulated ones" width="640">
</p>

The result line, for example on `wide_oval` (tightest turn about 31 cm radius):

```
laps 6 (6.34), best lap 8.6 s, off-track no, LOST 0% ONE_EDGE 35% DASHES 28% BOTH_EDGES 37%, 1500 frames in 31.4 s
```

`laps` counts full laps (the number in brackets includes the part of the current lap),
`off-track` says whether and when the car left the road, then the share of frames per
confidence level (as in the table above) and how long the run took.

**Tight turns.** In a hairpin the low camera loses the road: it sees only about 11 cm to
each side at 13 cm ahead, and in a 180° turn the road after the turn is out of view. The
driver handles this as follows:

- with one edge seen, the center is half a road width along the edge's normal, not sideways;
- it steers toward the point of the center line 18 cm *away* (not 18 cm straight ahead;
  a short look-ahead cuts tight turns less);
  where the rows of the top-down view stop cutting across the road, it follows the road
  along its own direction to find that point;
- the road width is measured across the road and only from parallel edges, edge pairs that
  are not parallel are ignored, and the center line is cut where it jumps sideways (a sign
  that the scan switched to another piece of road);
- the width is set or changed only from several rows of a frame, and never below 12 cm: a
  marking joined to the edge lines (the start line's squares, crossing bars) can pass for
  both edges in a row or two, and a wrong width would make the real edges unfindable;
- turn memory: when the lane suddenly jumps toward straight in the middle of a tight turn
  (a wheel of 65 or more, or 35 or less, for a few frames), it keeps turning the same way,
  slowly, for up to 0.8 s until the lane agrees again.

Results in the simulator (60 s, default parameters):

| Track | Tightest turn | Result |
|---|---|---|
| `wide_oval` | ~31 cm | 6 laps, best lap 8.6 s, never off the track |
| `oval` (A0) | ~16 cm | 7 laps, best lap 7.9 s, never off the track |
| `dark_mat` | ~14 cm | 1 lap (1.88), best lap 31.6 s, never off the track |
| `white_board` | ~13 cm | no lap (0.54), off the track at 6.8 s |

A single run depends a lot on chance (drawing details, steering offset, noise), so the
driver is judged over 20 seeds per track: one lap without leaving the track succeeds 20/20
on both ovals, 18/20 on the dark mat and 13/20 on the white board. The white board failures
are in the S of a hairpin into a 13 cm one and at a corner where the car looks past the edge
of the sheet; there pure pursuit has almost no room left (issue #10). The camera shake
matches the reference videos: smooth, growing with speed, none when the car stands still.
Turn speeds are still low, so the lap times are slow; the tuner (the next part of the
simulator) is meant to raise them. Details:
[docs/superpowers/specs/2026-12-06-tight-turns-design.md](docs/superpowers/specs/2026-12-06-tight-turns-design.md).

The sizes of the traced tracks come from the estimated camera height (6 cm), while the
car's turning circle and the look-ahead are fixed in cm. So the real camera height, measured
on the car, decides how tight these turns really are.

## Simulator: broadcast window

```bash
python simulate.py                                  # dark mat, the driver drives
python simulate.py --track white_board --params my_params.json
python simulate.py --track long:3                   # a long winding track
python simulate.py --track random:7 --record        # also save videos + CSV in output/
```

The simulated camera fills the window, with the yellow lane center the driver found. On top:
the lap, best lap, race clock and the driver's confidence; a map of the track with the car
and its trail; a speed gauge and a steering wheel (both in percent, `R` for reverse).
Leaving the road shows "OFF TRACK" and puts the car back on the center line, stopped, so
the race goes on. Needs `pygame` (in `requirements.txt`).

<p align="center">
  <img src="docs/images/broadcast.png" alt="The broadcast window on the dark mat" width="640">
</p>

| Key | Action |
|---|---|
| `M` | switch Auto (the driver) / Manual (you) |
| `W` / `S` | manual: speed up / slow down while held; below 0 the car reverses (up to 30 %) |
| `A` / `D` | manual: steer left / right while held; back to straight when released |
| `R` | restart the race on the same track |
| `T` | next track: dark mat, white board, then `long:1`, `long:2`, ... |
| `V` | start / stop recording (same files as `python -m sim.run --record`) |
| `P` | quick pause |
| `ESC` | menu: Resume, Restart, Next track, Quit, and this list of keys |

The `≡` button and the Auto / Manual switch can also be clicked. Manual commands go through
the same delays and car model as the driver's, so driving by hand feels like the real car;
in Manual the driver keeps running, so the yellow line still shows what it sees. Design:
[docs/superpowers/specs/2026-12-06-broadcast-window-design.md](docs/superpowers/specs/2026-12-06-broadcast-window-design.md).

## Tuning and benchmark

```bash
python tune.py --workers 12                          # writes params/tuned.json + params/tuned_report.md
python tune.py --workers 12 --resume                 # go on after an interruption
python benchmark.py --params params/tuned.json --videos <folder> --workers 12 --out params/benchmark.md
```

The tuner searches the ranges in `params/search_space.json` (random search, then a local
refinement around the best). It races every candidate on 16 random A0 tracks, with the
realism effects on and the camera a little off its calibration on purpose. The score is the
mean number of laps in 60 s, and a race ends at the first off-track. Progress is saved after
every batch, so `--resume` goes on from the last saved candidate.

The benchmark compares parameter sets on scenarios the tuner never sees: other random tracks,
the dark mat, the white board and the reference videos.

### Latest run (2026-12-08)

The tuned values are **not** the defaults. They do better on the training tracks (4.58 laps
against 2.91), mostly by driving slower, but they break the white board. One-lap success over
20 seeds:

| Parameters | Dark mat | White board | Videos (BOTH_EDGES + DASHES / LOST) |
|---|---|---|---|
| defaults | 18/20 | 13/20 | 59/11, 55/11, 60/10, 58/0 |
| `params/tuned.json` | 19/20 | 4/20 | 56/11, 54/11, 58/10, 61/0 |

Applying the tuned values one at a time to the defaults shows how sensitive the white board
is: look-ahead 18 → 14.5 cm gives 0/20, steering gain 1.0 → 0.96 gives 4/20, and turn memory
0.8 → 1.1 s gives 5/20. Full tables: [params/tuned_report.md](params/tuned_report.md),
[params/benchmark.md](params/benchmark.md).

Which set is better depends on the real size of the white board. Its traced size rests on
estimates (an A0 sheet, an 18 cm road, a 6 cm camera height), and its hairpins have a 13 cm
radius against the car's tightest turn of about 12 cm. White board, one-lap success over 20
seeds, with the whole track scaled:

| Scale | 0.9 | 1.0 | 1.05 | 1.1 | 1.2 |
|---|---|---|---|---|---|
| defaults | 0/20 | 13/20 | 14/20 | 14/20 | 20/20 |
| `params/tuned.json` | 0/20 | 4/20 | 13/20 | 19/20 | 19/20 |

So measuring the real track (road width, tightest turn) and the camera height comes before
more work on the white board.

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
It never sends reverse: `speed` is 0–100 and `speed_to_byte` never goes below `0x80`.

## Open questions for calibration day (when we get the car)

- [ ] `STEERING_REVERSED`: does wheel > 90 really turn right?
- [ ] `SPEED_MAX_BYTE`: the fastest throttle byte that is still controllable on the track.
- [ ] Camera: height above the floor, and an A4 sheet on the floor to replace the estimated
      calibrations in `driver/params.py`.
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
