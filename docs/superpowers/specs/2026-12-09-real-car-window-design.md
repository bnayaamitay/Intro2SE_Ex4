# Real car in the broadcast window: design

## Intent

Run the same driver on the real car, on a real track, from the window that already runs it in
the simulator. The car's camera replaces the simulated camera, and the driver's commands go to
the car over UDP instead of to the car model. The user drives the car to the start by hand,
switches to Auto, and stops it at any moment with one key.

## Goals

- `python simulate.py --car` opens the broadcast window on the live camera stream of the car.
- Auto (the driver) and Manual (W/S/A/D) work as in the simulator. The driver runs in both
  modes, so the yellow lane center always shows what it sees.
- Recording (`V`) saves the original video, the overlay video and the CSV
  `time, frame, wheel, speed, center_offset`, at the stream's frame rate. These are the race
  recordings the project needs.
- The newest frame is always the one that is driven on. A frame that waited in a buffer is
  dropped.

## Non-goals

- Lap counting, the track map and off-track detection. There is no track model of the real
  track. The map box is not drawn.
- Reverse. The driver never reverses, and in car mode Manual does not reverse either: the
  throttle bytes below stop are not calibrated yet (open question in the README).
- Changing calibration constants (`STEERING_REVERSED`, `SPEED_MAX_BYTE`). They stay in
  `core/controls.py` and are set by hand after testing.

## Anti-goals (a failure even if it drives)

- The car keeps moving when the program has stopped looking. This covers a frozen window, a
  lost stream, a crash, a closed window, an open menu or a pause.
- The car starts moving without a key press by the user.

## Constraints

- Same packet as `core/controls.build_packet`, sent to `172.16.11.1:23458` about 20 times
  per second. Video from `rtsp://172.16.11.1/live/ch00_1`, 1280x720 at about 20 fps.
- The driver stays unaware of the car: it gets frames and returns commands, exactly as in
  the simulator (`Driver.step(frame, t)`), with the `car` camera calibration.
- Tests must not need the car, a network or a screen. The socket and the video capture are
  replaceable by fakes.
- No new dependencies (OpenCV, pygame and the standard library are enough).

## Approaches

1. **Car mode in the broadcast window (chosen by the user).** One window for both worlds.
   Manual driving to the start line, the Auto/Manual switch and recording are already
   there. The cost is that the window has to draw a session without a track.
2. **A separate `drive.py --live` script with an OpenCV window.** Less code to change, but
   it has no manual driving, and recording and keys would be built a second time.

## Design

### Parts

- **`core/car_link.py`**: the connection to the real car, with two classes.
  - `CarCamera` reads the RTSP stream on a background thread and keeps only the newest
    frame, its capture time and a frame counter. `latest()` returns them, or `None` before
    the first frame. When the stream ends or fails, the thread reopens it after a short
    wait, until closed.
  - `CarLink` owns the UDP socket and a background thread that sends the current command
    20 times per second. The main loop sets the command with `send(cmd)` each frame. If the
    main loop has not set a command for 0.3 s, the thread sends stop instead (watchdog).
    `stop()` sends "straight + stop" several times. `close()` stops, then ends the thread.
    It is also called on exit and from a `finally`, so a crash stops the car.
- **`sim/car_session.py`**: `CarSession`, the car's counterpart of `Session`. It has the same
  attributes and methods the window reads: `mode`, `paused`, `menu_open`, `menu_index`,
  `quit`, `recording`, `last`, `wanted`, `clock`, `tick(held)`, `handle(action)` and
  `close()`. It takes a `CarCamera` and a `CarLink`, or fakes in tests.
- **`sim/broadcast.py`**: draws a session that has no track. There is no map and no lap or
  best-lap chips. The chips show the clock, the confidence and the age of the newest frame
  (`VIDEO 0.05 s`). The `NO VIDEO` banner shows when the newest frame is old.
- **`simulate.py --car`**: builds a `CarSession` instead of a `Session`. `--params`,
  `--record` and `--out-dir` work as before. If the stream cannot be opened within a few
  seconds, it prints the same hint as `tools/grab_frame.py` (is the computer on the car's
  WiFi?) and exits with an error. `--track`, `--seed` and `--sim-params` together with
  `--car` are an error.

### One tick of `CarSession`

1. Take the newest frame. If it is the same frame as last tick, nothing new happens, and the
   previous command is sent again.
2. A new frame goes through `Driver.step(frame, t)`, where `t` is its capture time since the
   session started.
3. The wanted command:
   - in Auto, the driver's command;
   - in Manual, `ManualControl` from the held keys, with the speed held at 0 or more;
   - **stop** if paused, if the menu is open, or if the newest frame is older than
     `memory_timeout_s` (0.5 s);
   - a gap of more than 2 s without video ends Auto (Manual at speed 0), because someone may
     be walking to the car. A shorter gap resumes in the current mode.
4. `link.send(wanted)`, and the frame goes to the recorder if recording.

### Keys in car mode

| Key | Action |
|---|---|
| `SPACE` | emergency stop: Manual, speed 0, wheel straight, stop sent at once; a `W` still held counts only after it is released |
| `M` | Auto / Manual. Manual takes over from the driver's last command, as now |
| `W` / `S`, `A` / `D` | manual speed and steering (no reverse) |
| `V` | start / stop recording |
| `P` | pause: the car stops; Manual at speed 0 on resume |
| `R` | restart: car stopped, Manual, a new driver (forgets the lane), clock from 0 |
| `ESC` | menu (Resume, Restart, Quit); the car stops while it is open |

`T` (next track) does nothing in car mode. `SPACE` is new, and in the simulator it does
the same thing: switch to Manual at speed 0.

### Start and end

- The session starts in **Manual, speed 0**. The car moves only after the user presses
  `W`, or `M` for Auto.
- Quit, the window's close button, an exception in the loop, and Ctrl+C in the terminal all
  end in `CarLink.close()`, which sends stop several times. A recording is closed and kept.

### Recording

Frames are recorded at the camera's own size (1280x720), at `car_specs.VIDEO_FPS`. Each CSV
row carries the command that was actually sent, so it is stop when the watchdog or a pause
stopped the car. Files are named `car_<date>_<time>` in `--out-dir`. A recording is never
overwritten, as in the simulator.

## Tests (no car, no network, no screen)

- `CarLink` with a fake socket:
  - every packet equals `build_packet(cmd)`;
  - about 20 packets per second;
  - after 0.3 s without `send`, the packets are stop;
  - `close()` ends with several stop packets.
- `CarCamera` with a fake capture:
  - `latest()` is the newest frame, and frames in between are dropped;
  - a capture that fails is reopened.
- `CarSession` with a fake camera and a fake link:
  - it starts in Manual at speed 0 and sends stop;
  - Auto sends the driver's command;
  - `S` in Manual never goes below 0;
  - `SPACE`, pause and the menu send stop;
  - an old frame sends stop, and the `NO VIDEO` state is set;
  - quit closes the link;
  - a recording has one CSV row per new frame, with the command sent.
- The window renders a `CarSession` without a track, headless, as `tests/sim/test_broadcast.py`
  does now.
- `simulate.py --car` together with `--track` is an error, and an unreachable stream exits
  with the hint.

The first run on the car is manual, by the user, with the wheels in the air. It checks the
steering direction, that Auto steers toward the lane, and that `SPACE` and closing the
window stop the wheels.

## Left to the builder

- The exact layout of the chips in car mode, and how long `CarCamera` waits before reopening.
- Whether `Session` and `CarSession` share a small base class or just the same attribute
  names.
