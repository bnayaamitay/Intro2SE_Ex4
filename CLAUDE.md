# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

An autonomous driver for a small FPV RC car: each camera frame goes in, and a steering and speed
command comes out. The same driver code runs in a simulator, on recorded videos, and on the real
car over its WiFi. README.md is the user-facing manual: keys, tracks, the car's measurements and the
benchmark tables.

## Commands

```bash
pip install -r requirements.txt                      # opencv-python, numpy, pytest, pygame
python -m pytest                                     # full suite, about 5-10 min (slower on battery: timing tests may fail)
python -m pytest -m "not slow"                       # skip the full closed-loop races
python -m pytest tests/simple/test_points.py -k pieces   # one file / one test
python simulate.py                                   # the race window on a simulated track
python simulate.py --track board:2001 --params params/classic_out30.json
python -m sim.run --track random:7                   # one 120 s headless race
python drive.py --video <fpv.mp4>                    # the driver on a recorded video -> output/
python -m tools.replay_stats --video output/car_X_original.mp4 --params params/classic_out30.json --commands output/car_X.csv
```

`replay_stats` replays a car recording through the driver. Give it `--commands` (the recording's
CSV), or the memory of the path (`along_path`) drifts: it would move by the driver's own commands,
not by what the car did.

`python simulate.py --car` drives the **real car**: never run it yourself; the user runs it.
Reading the camera stream alone (e.g. `tools/camera_latency.py`) is safe. Prefer short replays
of real recordings and tests over long simulator sweeps when fixing behavior on the real mat.

Scripts run from outside the repo (e.g. a scratch folder) need `PYTHONPATH=.` from the repo root.

## Architecture

**The driver.** `Driver` (`driver/driver.py`): `step(frame, t) -> DriveResult` (command, overlay
data), plus `ran(cmd)` (the command that really ran), `forget_motion(cmd)` and
`set_calibration(cal)`. It knows nothing about files, streams, the simulator or the car.

- The lane finder is `driver/lane.py` and the controller `driver/controller.py`. Their ~150
  parameters are in `driver/params.py` (`Params`). The defaults are the driver before the real car
  was measured, and most tests build on them; many features are off there and turned on by the real
  car's files in `params/` (`classic_out30.json`: three clean laps on 2026-12-23;
  `classic_circle.json`: the same with the turn rules of 2026-12-24, driven that day on all four
  boards; since then `path_wait`, `corner_line_frames`, `corner_stuck_deg_s` and, in `mat_color`, a road
  without a color, for the second white board, not driven yet).
- The simulator and the real car drive with the same settings: `simulate.py`, `simulate.py --car` and
  `sim.run` all start with the file `CAR_PARAMS` names (`driver/params.py`). Keep it so: a change of
  the driver is for both. The other tools (`benchmark.py`, `tune.py`, `drive.py`, `sim.pushes`,
  `sim.floors`, `replay_stats`) start with the defaults: give them `--params`.
- `driver/mat.py` learns the mat's own color where the road is surely seen, and leaves only the lines
  that have it around them (`mat_color`): the joints between the floor's tiles are thin dark lines
  too, and one passed for a dashed road (run 20261224_112719). A road without a color of its own
  (white, black, grey) is told from the floor by its brightness, where the floor fills the patch in front
  of the car that the road's color is taken from (run 20261224_144307).
- `driver/turn_plan.py` lays the car's own full-lock circle on the road ahead: it says when a left
  corner's full lock begins (`path_lock`), how long a lock to either side still waits (`path_wait`), and
  when a turn on the way to a U-turn may end (`corner_on_to_uturn`).
- `driver/speed.py` (`speed_hold`, on from `classic_circle_step4.json`): `CarSpeed` is the car's measured speed, by the
  camera's yaw at full lock and else by the floor (`driver/floor_speed.py`: the way between two frames, from the
  bird's-eye view); `SpeedHold` learns what the battery gives and moves the throttle so that the car drives at the
  speed asked for.
- `params/classic_circle_step1.json` to `_step13.json` raise the speed step by step
  (`docs/superpowers/specs/2026-12-25-speed-steps-design.md`). Up to step 9 they were driven on the real car, and must
  keep giving the same commands; steps 10-13 were only simulated. Step 5 left the road.
- `driver/simple/` finds the path along the road (`along_path`), which the driver steers by in turns
  and for the far point; key C measures the mount with it. `points.py` finds typed line points
  (LEFT, RIGHT or DASH, by shape and by place across the road), `path.py` fits one center path,
  `width.py` measures the road width, `memory.py` carries the path between frames, moved by the
  car's commands, and `perception.py` (`PathFinder`) runs them. It is what stays of a second,
  simpler driver (#48), which did worse on the real mat and was removed.
- `driver/recovery.py` is the back-up ladder when the road is lost, and `driver/overlay.py` draws.

**Camera model.** Everything is in a bird's-eye view (BEV) in cm. The coordinates are (lateral,
+ right; forward from the camera's ground point).

- `Calibration` (in `driver/params.py`) is where an A4 sheet appears in the 640x360 frame.
  `driver/birdseye.py` turns it into a homography and the remap maps; frames are always resized
  to 640x360 first.
- For the real car, `driver/camera.py` builds that calibration from a `Mount` (horizon row, yaw and
  how far the camera leans sideways) and the measured lens.
- The lens is `core/lens.py`, with the measurements in `core/camera_lens.json`. Its distortion is
  folded into the BEV maps.
- Key C in the car window runs `driver/mount.py`: it measures the horizon row and the yaw from the
  vanishing point of a straight road, and refuses one far from the camera's usual horizon
  (`car_specs.CAMERA_HORIZON_ROW`): a road that narrows ahead gives a wrong one. The lean it cannot see: that is a constant
  (`car_specs.CAMERA_ROLL_DEG`), and recordings from before 2026-12-24 replay without it, as driven.
- A recording keeps its camera in `output/car_X_camera.json`, so replays and
  `tools/speed_from_video.py` see the recording as the car did.

**Shared units and measurements.**
- `core/controls.py`: `Command(wheel 0-100 with 50 = straight, speed -30..100 %)`, the CSV row,
  the UDP packet bytes, and the frame size.
- `core/car_specs.py`: every measured fact about the car (geometry, steering lock, the speed
  table, the camera height and focal length, the camera delay), each with how it was measured.
  Add new measurements there with their source.

**Simulator (`sim/`).**
- `race.py` runs one race. The simulated camera (`camera.py`) renders the track through the same
  camera model, the driver sees frames a few frames late, and its commands reach `car.py`
  (rate-limited steering, speed build-up) one frame later.
- `track.py`, `generate.py` and `library.py` make the named tracks: `random:N`, `board:N`,
  `long:N`, `real_mat`, and so on. `real_mat`, `real_mat2`, `real_board` and `real_board2` are the boards
  the real car drives on, traced from a phone's pictures, on their real floor (`stone_tiles`) and in the colors
  the car's camera sees, and the car on them is the real one as measured on the mat
  (`real_car_params`). A change of the driver is checked on all four.
- `lamps.py` mirrors ceiling lamps in the marker, which breaks the lines; `params/sim_hallway.json`
  is the hallway's light.
- `session.py` and `broadcast.py` are the pygame window.
- `car_session.py` is the same window on the real car. It talks to the car through
  `core/car_link.py` and reads the video through `core/stream.py`: GStreamer (about 105 ms), else
  FFmpeg (about 225 ms). `CAR_READER=ffmpeg` forces FFmpeg. `python -m tools.camera_latency --compare`
  measures the readers on the car's WiFi.
- `laps.py` counts the real car's laps for that window, in a process of its own (`LapWatch`), by the car's place on its
  board; on an unknown board by its turning. `place.py` finds that place: it fits the lines the camera sees on the
  traced boards. Neither steers the car.
- `sim/params.py` (`SimParams`) holds the realism effects. `old_speed_params` keeps the
  pre-measurement car for the driver-logic tests.

**Tests.** `tests/synth.py` draws synthetic BEV roads (`make_bev`) and renders camera frames from
them (`render_frame`); most driver tests use it rather than video files. `output/` (recordings) is
git-ignored, so tests must not depend on it.

## Conventions

- Work happens on issue branches with PRs into `bnaya` (not `main`). Commit messages read
  `fix: ... (#<issue>)` / `feat: ...` / `data: ...`.
- Design docs and plans live in `docs/superpowers/specs/` and `docs/superpowers/plans/`.
- Keep repo docs professional, with few references to the course.
- Comments and docstrings explain *why* and give the measurement behind a constant (date,
  method). Keep that style when changing tuned values.
