# Ending a corner turn by the angle the camera measures

Issue #50 (classic driver). Status: design, 2026-12-23.

## Problem

A corner turn (full lock) ends when the lane says the road lies straight ahead. Three of its
gates count seconds from the turn's start:

| Gate | What it allows | classic_out30 |
|---|---|---|
| `corner_done_one_edge_s` | one edge may end a normal turn | 5 s |
| `uturn_done_one_edge_s` | one edge may end a U-turn (an island's tip ahead) | 10 s |
| `corner_done_out_s` | the road may lie to the turn's outer side | 5 s |
| `corner_max_s` | the turn ends whatever the lane says | 12 s |

The seconds stand for angles. At 6.05 % a U-turn's false one-edge readings (the road seems
straight ahead with one edge, 40-85 deg into the lock) end by 6 s, and its real end shows from
10 s (about 150 deg). But the car's turn rate at full lock is not fixed:

- At the same throttle byte (6.05 %) the U-turns turned 14-24 deg/s from run to run
  (162323 and 165146 took 7.0-7.4 s; most took 10-12 s).
- One byte up (7.06 %, run 001936) the right lock turned 16.0-16.3 deg/s, 1.13x the 6.05 % runs,
  where the speed table had suggested 1.4x. Timers scaled for 1.4x cut the first U-turn at
  148 deg (corner_max_s 9 s).
- 221846 and 221944 ended U-turns at 5 s, about 90 deg round, before uturn_done_one_edge_s
  existed. In 232852 the second U-turn ran into the 12 s cap.

Each speed change needs the timers tuned again, and even at a fixed speed they span 1.6x. The
fastest clean lap, the project's goal, needs turns that end at the right angle at any speed.

## The measurement

The camera sees the room above the horizon: walls, furniture, windows, far away. When the car
yaws, that view slides sideways. Mapped onto a cylinder around the camera's vertical axis
(a fixed number of degrees per pixel at every azimuth), the slide is one horizontal shift, which
phase correlation between two frames finds to a fraction of a pixel.

Per frame, on the driver's 640x360 gray frame:

1. Remap the band from about 1 to 21 deg above the horizon, azimuth -35 to +35 deg, onto the
   cylinder at `yaw_deg_px` (0.2 deg a pixel: 350 x 100), through the lens (its distortion
   included) or the pinhole when no lens is known.
2. Subtract a wide blur (edges, not the light), window it (Hanning).
3. `cv2.phaseCorrelate` with the previous frame's band: the shift dx gives the yaw,
   -dx * yaw_deg_px (the scene moves left when the car turns right), and the peak's response
   tells how sure it is.

A frame counts when the response is at least `yaw_min_response` (0.2) and the yaw is plausible
(at most `yaw_max_deg_s`, 120 deg/s, times the frame's time step); otherwise the frame has no
camera yaw. Two frames of a plain room with video noise alone peak at 0.03 typically and at most
0.135 in 300 tries (synthetic); on the car's recordings 1 % of the frames peak below 0.28-0.85,
depending on the run.

Checked offline on the recordings (a scratch tool at the full 1280x720 frame and 0.1 deg a
pixel): 0.0 deg while the car stands; 1451 frames of run 161323 with no weak frame; over a full
lap, from one R81 full lock to the next, +369.5 deg against 360 (2.6 %); the full locks of
232852 read R81 73, R176 162, L95 82, L90 89, R173 162 deg.

`driver/yaw.py` itself, on the driver's 640x360 frames at 0.2 deg a pixel: the same lap reads
+374.4 deg (4.0 %); 232852's locks R81 74.0, R176 164.7, L95 84.0, L90 89.8, R173 166.5 deg
(the spans a little wider than the locks); 1.0-1.4 ms a frame (median, 2.6 ms at the 95th
percentile); 6 of 6525 frames of five runs below a response of 0.15.

## The design

### Where it runs

- `driver/yaw.py`, a new `CameraYaw`: built from the calibration (the lens when known, else the
  pinhole and the horizon row), `update(gray) -> Optional[float]` gives the frame's yaw in deg
  (+ right) or None. It keeps the previous band and nothing else.
- `Driver` builds it with the bird's-eye view (and again in `set_calibration`), runs it on the
  resized frame each step when `turn_by_angle` is on, and hands the result to the controller
  before `Controller.step`.
- `Controller` adds the frame's yaw to the turn's angle while a corner turn is in progress
  (from the frame after its start). A frame without a camera yaw adds the yaw the commands
  predict (the command that moved the car, through `car_specs.turn_speed_cm_s` and the steering
  geometry), so the angle keeps growing in a frame the camera misses. On the mat that model reads
  about 1.4x low on the right lock; with the camera missing few frames that error stays small, and
  the time cap below still holds.

### The gates

With `turn_by_angle` on, the turn's angle replaces the held time in the gates:

| Gate | Angle | Why |
|---|---|---|
| `corner_done_one_edge_deg` | 60 | 5 s at 6.05 % was 53-68 deg; a 90 deg corner whose road is within corner_done_deg (25) of straight ahead has turned at least 65 deg |
| `uturn_done_one_edge_deg` | 135 | after the false readings (at most 85 deg) and before the real end (about 150 deg); later is the safer side (an end a little late, not a half U-turn) |
| `corner_done_out_deg` | 65 | 5 s at 6.05 %; it never decided a turn in the replays |
| `corner_max_deg` | 150 | a normal corner turns about 90 deg; past 150 the lock points the car backward. A U-turn whose tip was missed is cut here and the lane steering finishes it (001936 survived a cut at 148 deg) |
| `uturn_max_deg` | 195 | a U-turn is 173-176 deg; 232852's second U-turn reached only 162 deg by the 12 s cap, on the outer line, where more lock would have brought the car back toward its road |

`corner_min_s` (1 s) stays in time: it guards the turn's own entry view, not an angle.
`corner_max_s` stays as a backstop for a car that does not turn at all (stuck at full lock, its
yaw near 0, as at the end of 232852); classic_out30 raises it to 15 s, so that the angle decides.
With `turn_by_angle` off, nothing changes.

### The overlay

During a corner turn the overlay shows the angle turned so far beside the turn's mark: the
videos then show what the turn measured when it ended.

## Testing

- `CameraYaw` on synthetic frames: a textured 360-degree room drawn above the horizon at known
  headings, through the pinhole and through the car's lens; the yaw between two frames comes back
  within 0.2 deg (from -5 to +5 deg a frame); a plain gray room gives None; a floor that changes
  below the horizon does not move it.
- The controller: in a U-turn, one edge straight ahead does not end the turn before 135 deg,
  whatever the time, and does after it; a normal turn after 60 deg; the caps at 150 and 195 deg;
  frames without a camera yaw add the commands' yaw; with `turn_by_angle` off the old timers rule.
- The driver: frames of a turning room reach the controller as a growing angle.
- Replays of the real runs (open loop): the angle at each turn's end, and the step's time; the
  simulator's room turns with the car, so a short race checks the loop.

## Risks

- A person walking in the view (the user filming beside the mat) may pull the correlation. The
  validation runs had the user there; the response gate and the plausibility cap drop frames
  that disagree, and the commands fill them in.
- Near objects slide more than far ones while the car drives forward (parallax). The band starts
  above the horizon and the car moves at most about 1 cm a frame; the full-lap check reads 2.6 %.
- The synthetic test frames show a plain gray room: there the commands' yaw stands in, as in any
  frame without a camera yaw.

## Not in this change

- Moving the path and tip memory by the camera's yaw instead of the commands' (they read the
  right lock about 1.4x low).
- Telling a stuck car (full lock, no yaw) and backing out at once.
- Raising the speed: it waits for these turns to prove themselves.
