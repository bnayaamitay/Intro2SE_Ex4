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
yaws, that view slides sideways. Mapped onto a cylinder around the world's vertical axis (a
fixed number of degrees per pixel at every azimuth), the slide is one horizontal shift, which
phase correlation between two frames finds to a fraction of a pixel. The camera looks about
3 deg up (the horizon rows 189.7-194.4 lie below the lens's centre row 175.7), so each ray is
turned up by that much before it is projected; turned the wrong way, the lap reads 2 % less.

Per frame, on the driver's 640x360 gray frame:

1. Remap the band from about 1 to 21 deg above the horizon, azimuth -35 to +35 deg, onto the
   cylinder at `yaw_deg_px` (0.2 deg a pixel: 350 x 100), through the lens (its distortion
   included) or the pinhole when no lens is known.
2. Subtract a wide blur (edges, not the light), window it (Hanning).
3. `cv2.phaseCorrelate` with the previous frame's band: the shift dx gives the yaw,
   -dx * yaw_deg_px (the scene moves left when the car turns right), and the peak's response
   tells how sure it is.

A frame counts when the response is at least `yaw_min_response` (0.2; a NaN fails), the yaw is
plausible (at most `yaw_max_deg_s`, 250 deg/s, times the frame's time step, and that step at
least one camera frame, 1/30 s), and the frame came at most `yaw_max_gap_s` (2 s, where the car
session ends Auto) after the last; otherwise the frame has no camera yaw. Across a shorter gap the
car stands once its newest frame is 0.5 s old, so the band still reads the turn: over 0.5-2.0 s
spans of 161323's first U-turn it read within 0.68 deg, and its misreads peaked at 0.07 or less.

- The response gate is tied to the band's size: the peak of a match between unrelated views
  shrinks roughly as 1 / sqrt(band pixels). On the 350 x 100 band, frames of 161323 more than
  90 deg apart peak at 0.146 at the 99th percentile and 0.20 at the 99.9th; synthetic video noise
  alone at most 0.135. True matches at full lock over 33 runs: 0.153 at the 0.1th percentile, 0.54
  at the 1st. At 0.2 the locks lose 33 of 46,569 good frames; at 0.05, frames of the car being
  lifted by hand (202324, 38.0-38.6 s) added up to 39 deg to one lock.
- A frame's time is when it arrived, and steps come in bursts (0.002-0.03 s), while the camera
  sends about 30 frames a second: a frame that came 2 ms after the last one still carries a whole
  camera frame's turn. Real full-lock rates reach 100-120 deg/s at 15 % and 140-175 deg/s in
  reverse; a corner turn's are at most about 25 deg/s. 250 deg/s over at least 1/30 s drops one
  good frame in the recordings; 120 deg/s over the raw step dropped 143.
- The band reads up to about 25-30 deg of turn between two frames; the car's video has had gaps
  of 1.2-2.0 s, which Auto rides out. A frame without a camera yaw counts at most 0.6 s of a gap
  (the car stood the rest): the gap's whole 1.5 s over-counted 32 deg in an injected outage.

Checked offline on the recordings (a scratch tool at the full 1280x720 frame and 0.1 deg a
pixel): 0.0 deg while the car stands; 1451 frames of run 161323 with no weak frame; over a full
lap, from one R81 full lock to the next, +369.5 deg against 360 (2.6 %); the full locks of
232852 read R81 73, R176 162, L95 82, L90 89, R173 162 deg.

`driver/yaw.py` itself, on the driver's 640x360 frames at 0.2 deg a pixel: the same lap reads
+374.4 deg; 232852's locks R81 74.0, R176 164.7, L95 84.0, L90 89.8, R173 166.5 deg (the spans
a little wider than the locks); 0.6-1.4 ms a frame (median), about 2 % of a driver step; 6 of
6525 frames of five runs below a response of 0.15. The lane's heading at the lap's two ends (19.0
and 17.1 deg) puts the true lap at about 362 deg, so it over-reads about 3.4 %: the lens sits
3.9 cm ahead of the rear axle and moves sideways as the car turns, and nearer objects slide more
(1.3 % at 3 m, 4 % at 1 m). Over 162 locks of 33 runs this band reads 1.5 % above the full-size
tool (median), so the gates below are given in this implementation's own degrees.

## The design

### Where it runs

- `driver/yaw.py`, a new `CameraYaw`: built from the calibration (the lens when known, else the
  pinhole and the horizon row), `update(gray) -> Optional[float]` gives the frame's yaw in deg
  (+ right) or None. It keeps the previous band and nothing else.
- `Driver` builds it with the bird's-eye view (and again in `set_calibration`), runs it on the
  resized frame each step when `turn_by_angle` is on, and hands the result to the controller
  before `Controller.step`.
- `Controller` adds the frame's yaw to the turn's angle while a corner turn is in progress
  (from the frame after its start: the start frame's own yaw, +-0.9 deg, came before). A frame
  without a camera yaw adds the camera's rate so far in this turn (once it has 0.5 s of camera
  frames; before that, the last turn's to the same side) times its step, else the yaw the
  commands predict. The commands are a poor stand-in: over the recorded locks they read the right
  lock 0.42-0.85x the camera's at 6.05 % and the left 1.09-1.30x at 7.06 %.
- A turn whose frames the commands' yaw filled (no camera yaw and no camera rate) more than
  `yaw_missing_max` (30 %) of the time, after its first 10 frames, is judged by the seconds for
  the rest of the turn (the `_s` gates and no angle cap): its angle is mostly guessed. Frames the
  camera's rate filled do not count, and the rule does not swap back. In 10 runs the camera
  missed at most 4 frames of a turn. A turn that ends at `corner_max_s` (a stuck car) leaves no
  rate for its side.

### The gates

With `turn_by_angle` on, the turn's angle replaces the held time in the gates:

| Gate | Angle | Why |
|---|---|---|
| `corner_done_one_edge_deg` | 60 | a normal corner's false one-edge views ended by 45-48 deg (7.06 %; by 20 deg at 6.05 %), its real one-edge ends began at 54 deg; 55 would do, not below 50 |
| `corner_done_one_edge_right_deg` | 115 (classic_out30; 0 = as above) | on this mat the right corners (R81, R72) always ended on both edges, while a right U-turn whose island tip was missed is a plain right turn: with the tip flag off on every U-turn, 60 deg would end 6 of 15 falsely at 64-90 deg (the 5 s gate: 3) |
| `uturn_done_one_edge_deg` | 150 | false one-edge views reached 110-112 deg for 3 frames and more (165146), single frames 144-146 (232852); the real end showed from 153 deg (a stuck car) or 159 (moving), from 6.9 s in the fastest U-turn |
| `corner_done_out_deg` | 65 | 5 s at 6.05 %; it never decided a turn in the replays. In a U-turn it counts only from `uturn_done_one_edge_deg` |
| `corner_max_deg` | 150 | no normal lock went past 96 deg; past 150 the lock points the car backward. A first U-turn whose tip was missed and that was cut at 147-150 deg recovered (the lane steering added 20-28 deg) |
| `uturn_max_deg` | 195 | good U-turn locks ended at 147-188 deg; 232852's second U-turn reached 165-170 by the 12 s cap, on the outer line, and needed about 30 deg more |

`corner_min_s` (1 s) stays in time: it guards the turn's own entry view, not an angle.
`corner_max_s` stays as a backstop for a car that does not turn at all (stuck at full lock, its
yaw near 0, as at the end of 232852); classic_out30 raises it to 15 s, so that the angle decides:
the slowest U-turn rate seen, 13.3 deg/s, reaches 195 deg at 14.7 s. With `turn_by_angle` off,
nothing changes.

A U-turn ends on one edge only with the road on its inner side (`uturn_done_inner`, on in
classic_out30): its steering point between 0 and `corner_done_cm` toward the turn, where a turn
may otherwise end with it up to `corner_done_cm` outward. In run 161323 the first U-turn showed
one edge at 155 deg, read on the wrong side of the road: the steering point 3.1 cm to the outer
side, the heading 22.8 deg. Ended there, the car would have steered outward for about 1.4 s, the
way run 155009 left the mat; held, the turn ends on both edges at 186.7 deg, as the time gates
ended it. The good one-edge ends of six U-turns (223430, 204554, 231518, 232852) had the point
0.6-3.5 cm to the inner side. Ends on both edges keep their outward tolerance.

The gates were checked against replays of 10 runs (2026-12-22/23) in which each recorded full
lock was judged frame by frame: at 6.05 % the angle gates decide almost as the time gates did.
The second U-turns that needed more lock (232852) are no longer cut by the 12 s cap, and a first
U-turn whose island tip was missed (204554) no longer ends at about 75 deg but turns on to the
150 deg cap.

### The overlay

During a corner turn the overlay shows the angle turned so far beside the turn's mark: the
videos then show what the turn measured when it ended.

## Testing

- `CameraYaw` on synthetic frames: a textured 360-degree room drawn above the horizon at known
  headings, through the pinhole and through the car's lens; the yaw between two frames comes back
  within 0.2 deg (from -5 to +5 deg a frame); a plain gray room gives None; a floor that changes
  below the horizon does not move it; a frame 2 ms after the last still reads its turn; a frame
  1.5 s after the last reads its turn, one after 2.5 s, a NaN match and an implausible turn give
  None; the band lies inside the frame.
- The controller: in a U-turn, one edge straight ahead does not end the turn before 150 deg,
  whatever the time, and does after it, but only with the road on its inner side; a normal turn
  after 60 deg, a right one after its own
  angle; the outer side in a U-turn only from 150 deg; the caps at 150 and 195 deg; a frame
  without a camera yaw adds the turn's camera rate, or the last turn's to that side, else the
  commands' yaw; a turn the camera mostly missed is judged by the seconds; with `turn_by_angle`
  off the old timers rule.
- The driver: frames of a turning room reach the controller as a growing angle.
- Replays of the real runs (open loop): the angle at each turn's end, and the step's time; the
  simulator's room turns with the car, so a short race checks the loop.

## Risks

- A person walking in the view (the user filming beside the mat) may pull the correlation. The
  validation runs had the user there; the response gate and the plausibility cap drop frames
  that disagree, and the commands fill them in.
- Near objects slide more than far ones while the car drives forward (parallax). The band starts
  above the horizon and the car moves at most about 1 cm a frame; a full lap over-reads about
  3.4 % (the lens sits 3.9 cm ahead of the rear axle), and the gates are set in these degrees.
- The synthetic test frames show a plain gray room: there the commands' yaw stands in, as in any
  frame without a camera yaw.
- A U-turn whose island tip was missed is judged as a plain right turn; `corner_done_one_edge_right_deg`
  covers the one-edge end, and the cap is `corner_max_deg`.
- A stuck full lock (5 of 10 runs ended in one) is held until `corner_max_s`, 3 s longer than the
  12 s cap held it.
- The simulator's stadium scene moves: its clouds drift (+0.3 deg/s while the car stands) and its
  crowd changes every 0.4 s (3-10 % of frames fail the gate). The hall scene is still.

## Not in this change

- Moving the path and tip memory by the camera's yaw instead of the commands' (they read the
  right lock 0.42-0.85x low).
- A turn that starts again to the same side within a second or two of an early end starts from
  0 deg, without the U-turn flag (204554, 1.26 s after a false end at 73-75 deg).
- The driver drops an island's tip seen during another lock to its side (the first U-turn's tip
  in R81's last frames, 232852 and 001936; it was found again before the U-turn both times).
- Telling a stuck car (full lock, the angle growing less than about 5 deg in 2 s) and backing
  out at once.
- Raising the speed: it waits for these turns to prove themselves.
