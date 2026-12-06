# Simulator: broadcast window and manual driving

Date: 2026-12-06
Status: approved in conversation (2026-12-06)
Issue: #7
Builds on: [2026-12-06-simulator-design.md](2026-12-06-simulator-design.md), sections
"Broadcast window (option B)" and "Recording". Where this document differs from those
sections, this document wins.

## Intent

Watch the real driver race on simulated tracks before there is a car, and drive the same
simulated car by keyboard with the same delays and car model. It is the view used to show the
project, and a quick way to check by hand whether a turn the driver fails is drivable at all.

Done when a person can run `python simulate.py`, watch the driver race, open the menu, switch
to manual and drive with the keyboard (including reverse).

## Goals, non-goals, anti-goals

- **Goals:** the window below at a steady 25 fps; Auto and Manual driving; a menu with pause,
  restart, next track, quit and the list of keys; recording in the same format as
  `python -m sim.run --record`.
- **Non-goals:** graphs, parameter sliders, the driver's top-down view (the tuning layouts A
  and C of the sketch), sound, gamepads, more than one car.
- **Anti-goals:** changing the driver, its `Command` (speed stays 0..100, no reverse) or the
  headless race used by tests and the tuner. The window is a view on top of `sim.race.Race`,
  not a second simulator.

## Approaches

- **A. pygame window on top of `Race` (chosen).** `Race` already has marshal mode, a hook that
  replaces the driver's command (manual driving), and the shared `Recorder`. The window only
  draws and handles input. pygame was chosen in the simulator design.
- **B. OpenCV window (`cv2.imshow`).** No new dependency, but no proper key-held events
  (needed for A/D and W/S), no mouse buttons beyond clicks on pixels, weak text. Rejected.
- **C. Browser page fed by a local server.** Prettier UI, but a second process, latency and
  far more code for the same result. Rejected.

## The window

Default 1280 × 720. The camera frame (640 × 360, as the driver received it) is scaled to fill
the window. On it only the yellow lane center is drawn; the green `Wheel` / `Speed` text of
the video overlay is **not** drawn here, because the gauges show the same values.

```
┌──────────────────────────────────────────────────────────────┐
│ [≡] [AUTO|Manual]  [Lap 3] [Best 16.2 s] [0:42.3 / 1:00] [DASHES] ┌──────┐ │
│                                                            │ map  │ │
│                                                            └──────┘ │
│                camera frame + yellow lane center                    │
│                                                                     │
│ ( 60% )  (wheel)                                                    │
│  speed   wheel 55%                                                  │
└──────────────────────────────────────────────────────────────┘
```

- **Top left:** the menu button `≡` and the Auto / Manual switch; both can be clicked.
- **Top center:** chips with the lap number, best lap time, the race clock
  `0:42.3 / 1:00`, and the driver's confidence (`BOTH_EDGES` / `DASHES` / `ONE_EDGE` /
  `LOST`) (Claude's call: it was in the green text and tells why the driver does what it
  does).
- **Top right:** a mini map of the whole track (drawn once from the track texture) with the
  car's position and a short trail.
- **Bottom left:** a round speed gauge in percent (`R 20%` in reverse) and a steering wheel
  that turns with the wheel value, labelled in percent (`wheel 55%`), not in degrees.
- **Banners:** "OFF TRACK" for about a second after the car leaves the road (marshal mode puts
  it back on the center line, stopped); a small "PAUSED" label for `P`; at the end of the
  race clock a "Race over: 2 laps, best 16.2 s" panel (Claude's call), and the race stops
  until `R`, `T` or the menu.
- Colours from the tracks, as in the sketch: asphalt grey, curb red and white, lane yellow
  `#ffd23f`.

## The menu

Opened by clicking `≡` or by `ESC`; `ESC` again or Resume closes it. While it is open the
race is paused and the screen behind it is dimmed.

```
┌──────────── Paused ────────────┐
│  [ Resume ]                    │
│  [ Restart ]                   │
│  [ Next track ]                │
│  [ Quit ]                      │
│                                │
│  M      auto / manual          │
│  W / S  faster / slower, reverse below 0 │
│  A / D  steer                  │
│  R      restart    T  next track │
│  V      record     P  pause    │
│  ESC    this menu              │
└────────────────────────────────┘
```

Buttons work with the mouse, and with the arrow keys plus Enter. `ESC` no longer quits
(it did in the simulator design): quitting is the Quit button or closing the window, so a
demo cannot be closed by accident.

## Keys

| Key | Action |
|---|---|
| `M` | switch Auto / Manual |
| `W` / `S` | manual: speed up / slow down while held; below 0 the car reverses |
| `A` / `D` | manual: steer left / right while held; back to straight when released |
| `R` | restart the race on the same track |
| `T` | next track: dark mat, white board, then `random:1`, `random:2`, ... |
| `V` | start / stop recording |
| `P` | quick pause without the menu |
| `ESC` | open / close the menu |

The window opens on the **dark mat**, in Auto (user's decision; random tracks fail too often
for a first view, issue #9).

## Manual driving and reverse

- In Manual the driver keeps running, so the yellow line still shows what it sees; only its
  command is replaced. Manual commands go through the same command delay and car model.
- Switching to Manual starts from the driver's last wheel and speed, so the car does not jerk;
  switching back to Auto hands over at once (Claude's call).
- Restart and Next track start a new race (new `Race`, the driver's memory cleared), keep the
  current mode and the seed, and stop a running recording.
- `W` / `S` change a speed setting gradually while held (Claude's call: about 2 % per frame),
  and the setting stays when the key is released, like a throttle. `A` / `D` move the wheel
  gradually toward 0 / 100 while held, and it returns to 50 at the same rate when released
  (Claude's call: about 4 per frame).
- **Reverse, manual only (user's decision):** below 0, `S` drives backward, down to
  `reverse_max_pct` (new `SimParams` value, default 30 % of the forward scale: the starter
  code's gentle backward throttle is about a third of the forward range; replace it with a
  measurement). The car model accepts a signed speed for this; the driver's `Command` does
  not change, so the manual path carries its own signed value to the car.
- Lap progress may go down while reversing; a lap counts only once.
- In a recording made in reverse, the CSV `speed` column is negative (Claude's call: the
  column keeps its meaning, the sign says the direction).

## Background and camera shake (added after the first build)

- **Background (user's choice: an illustrated stadium in daylight).** Above the horizon the
  camera shows a drawn 360° scene instead of the lecture-hall photo: sky with a sun glow and
  clouds, far hills, grandstands with a roof and a crowd, floodlight towers, trees, flags, and
  a low fence of boards in the track colours with generic text (no brands). It moves gently:
  clouds drift, flags wave, the crowd flickers now and then. Only the columns in view are
  composed each frame. The road, the sheet and the floor stay realistic (user's choice: what
  the window shows is what the driver sees).
- The driver looks only at the floor (up to 1 m ahead, about 20 px below the horizon), so the
  background must not change any driver command; a test proves this by running the same race
  with both backgrounds. `SimParams.backdrop` is `"stadium"` (default) or `"hall"` (the photo).
- **Camera shake** was a new random tilt every frame, even with the car stopped, about twice
  the frame-to-frame jump of the reference videos. It is now smooth (`bounce_smooth_s` =
  0.1 s), grows with speed and is zero when stopped; the sizes are unchanged and land at the
  top of the measured real range (median about 0.3 px). With it the driver lapped the white
  board on only 3 of 20 seeds (it had partly relied on the old jitter). Changed on this
  branch (user's choice), judged over 20 seeds per track: steering point 20 → 18 cm, a gentler
  turn memory (`turn_commit_ramp` 3 → 1.5), and the confidence taken from the nearest rows
  that see both edges when every row up to the steering point is out of view. Result: white
  board 11/20, dark mat 18/20 (was 12/20), ovals 20/20; real videos not worse. Seed 0 of the
  white board still fails, so its closed-loop test is `xfail` again (user's choice); issue #10.

## Timing and recording

- Real time at 25 fps. If a frame takes longer, the simulation slows down instead of skipping
  physics steps, so the race clock stays exact (as in the simulator design).
- `V`, or `--record` on the command line, writes into `output/` the same three files as
  `python -m sim.run --record` (original video, overlay video with the yellow line and the
  green text, CSV), through the shared `Recorder`. A pause does not add frames.
- `python simulate.py [--track NAME] [--params FILE] [--seed N] [--record]`; `pygame` is
  added to `requirements.txt`.

## Code layout (Claude's call)

- `sim/broadcast.py`: the window, split into a state part (keys, menu, manual control, timer,
  track order) that has no pygame drawing and can be unit tested, and a drawing part.
- `simulate.py` in the repository root: command line, then opens the window.
- `driver/overlay.py`: a function that draws only the lane center; `draw` uses it, so real
  videos and recordings look exactly as before.
- `sim/car.py`, `sim/params.py`: signed speed for manual reverse, `reverse_max_pct`.

## Testing

- Unit tests for the state part: each key, the menu buttons, the speed and wheel ramps,
  reverse down to `reverse_max_pct`, the track order, the end of the race clock.
- The car moves backward for a negative speed, and the headless race is unchanged.
- A smoke test that runs the window for a few dozen frames with SDL's dummy video driver
  (no screen), in Auto and in Manual, and with recording on (the three files appear).
- The existing tests still pass.

## Left to the builder

Fonts, exact sizes and positions, the drawing of the gauge, wheel and chips (following the
sketch), the trail length on the mini map, and the ramp rates above if they feel wrong when
driving.
