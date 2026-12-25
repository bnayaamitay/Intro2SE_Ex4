# Raising the speed step by step

Issue #55 (faster laps). Status, 2026-12-25: steps 1 to 9 were driven on the real car. Step 9 drives the pink mat in
20.9-22.3 s a lap, where three laps with `classic_circle.json` took 85, 92 and 98 s the day before. Steps 10 to 13 were only simulated and have
not been driven yet. The settings are in `params/classic_circle_step1.json` to `_step13.json`; `CAR_PARAMS` still names
`classic_circle.json`.

This continues [turning by the car's own circle](2026-12-24-lock-by-the-cars-circle-design.md), which explains the locks,
the U-turns and the island's tip.

## Problem

The car drove clean laps, but slowly: 5-7 % of throttle. More throttle alone does not work, for three reasons:

- **One throttle is not one speed.** On the pink mat 7.45 % drove the straights at 15-17 cm/s in the first lap and at 7 in the
  third. Just under 8 % the motor only just turns, and the battery gives less the longer it works. The laps of one drive
  took 62, 73 and 78 s.
- **The driver did not know its speed.** It worked out from its commands how far it had come. Simulated at 15 cm/s it began the
  corners' locks up to 9 cm late and left the road 8 times in six races. Told its true speed, it did not leave it once.
- **The car answers late.** From a picture to half the turn it asks for is 0.25 s. That is 3.8 cm at 15 cm/s, and every
  distance and angle in the driver was found at a lower speed.

## What was measured

| What | Result | Where it is kept |
|---|---|---|
| Speed straight on, 10 % | 22 cm/s | `MAT_SPEED_SHARES` |
| Speed at full lock, 8 % | 4.9 cm/s right, 9.4 left, uneven | `MAT_LOCK_TABLE` |
| Speed at full lock, 10 % | 12.8 cm/s right, 17.1 left | `MAT_LOCK_TABLE` |
| Steering bytes the car does not hear | `0x7B` to `0x86` all turn it as `0x7A` | `STEERING_ANSWER` |
| One step of the throttle byte | 0.84 % of speed, near 8 % that is 5-9 cm/s | `byte_to_speed` |
| A new throttle in the pictures | after 0.2 s, then with a time constant of 0.5 s | `ANSWER_S`, `MOTOR_S` |
| The full-lock circle to the right | 11.3 cm at 3-9 cm/s, 12.6 cm at 15-17 | not in the code |
| The room in the pink mat's second U-turn | 0.9 cm at best | not in the code |

The two `MAT_` tables are in `core/car_specs.py`, the bytes in `core/controls.py`, and the motor's answer in
`driver/speed.py`, each with the drives it comes from.

The steering bytes explain an old fault. A wheel of 54-62 turned the car as 53.5 does, so driven clockwise it lost every
gentle correction to the right, and came out of its turns 1-2.5 cm over the outer line. `wheel_to_byte` now sends the byte that
turns the car as the wheel says.

## The rules

With the defaults of `Params` none of these changes how the car drives; the step files turn them on.

### The measured speed (`speed_hold`, step 4)

`driver/speed.py` and `driver/floor_speed.py`.

- `CarSpeed` measures the speed in each frame. At full lock it is the camera's yaw on the car's own circle. Otherwise it is
  how far the floor came nearer: `FloorSpeed` compares strips of the bird's-eye view with a frame a little way back, and
  uses only what crosses the way (the ends of dashes, a corner's line). In a frame that shows neither, the last speed
  goes on.
- `SpeedHold` learns how much more or less throttle the battery is worth than the average one the speed table stands for, and
  moves the throttle by that much, at most 2.5 % down and 2 % up. One number is shared, and the road and each full lock
  have a small one of their own. Between two throttle bytes the car gets each in turn.
- The driver counts its way by the measured speed. For what is decided now and happens 0.25 s later it uses the speed the car
  will have by then (`soon_cm_s`): while speeding up the car drove 17 cm/s where the measured speed still said 10 to 12.

### Steering from where the car will be (`steer_ahead_s`, step 6)

The wheel is chosen for the place the car reaches when it answers, 0.25 s after the picture, moved there by the commands it
already has. The steering point moves as much farther ahead. Without this a fast car weaves around the line. The angle
at which the turn before a U-turn ends allows for the same delay: at 45 degrees a second the car turns 15 to 20 degrees more
after it is told to stop.

### U-turns and left corners at speed (steps 7 and 8)

| Parameter | Step | Effect |
|---|---|---|
| `uturn_center_cm` | 7 | the U-turn's circle is aimed 2 cm to the car's side of the island's axis. In eight filmed laps the driver took the car to be 1.2 cm farther from the axis than it was, and the car came out 1-3.5 cm over the outer line |
| `uturn_past_deg` | 7 | the turn before a U-turn may go on up to 18 degrees past straight ahead, instead of 12 |
| `pair_keep_frac` | 7 | of two lines too close together to be the road's two sides, the one where the road's side was in the last frame stays |
| `path_rest_s` | 8 | a left lock may begin by the path 0.2 s after the last turn, not 0.6 s. The second left lock used to begin up to 4 cm late |
| `uturn_turn_at_cm_s` | 8 | a U-turn's lock begins earlier for a car faster than 9 cm/s, by the way it drives until it answers |

### Fast to the end of a turn (step 10)

The placed recordings showed where the time went. At the end of every right lock the throttle fell to `corner_speed`, and
the car crept on at 4-6 cm/s: 2.4 s of a lap. The slow end was there so that the turn would end at the right angle. Step 10 stays
fast and allows for the delay instead.

| Parameter | Effect |
|---|---|
| `turn_fast_to_deg`, `uturn_fast_to_deg` | the fast part lasts for the whole turn |
| `corner_end_deg` | a turn is told to end as much earlier as the car still turns until it answers |
| `corner_min_deg` | a turn may end after 45 degrees, even before `corner_min_s` (1 s) |
| `corner_done_first_sure` | the road has to be seen well only in the first of the frames that end a turn, or just before them; the others may show one edge of it. Without this a lock was held for 150 degrees when the inner line left the view too soon |
| `corner_turn_at_cm_s` | a corner's lock begins earlier for a car faster than 12 cm/s |
| `uturn_turn_by_nose` | a U-turn's lock begins earlier when the car's nose points away from the island |
| `uturn_turn_cm`, `uturn_center_cm` | 15.5 cm instead of 14, and 4 cm instead of 2 |
| `wide_margin_cm` | 1.5 cm instead of 1 to the outer line: on the long straight the car drifts toward it |

Step 11 changes only speeds. Step 12 comes to the corners faster still, and slows down more before them (`corner_speed` 9.5
instead of 10.08). Its left turn before a U-turn also ends a little earlier (`uturn_center_cm` 6 instead of 4, `uturn_past_deg`
14 instead of 18): in 112 simulated passes of the pink mat's second U-turn the car was over the line in 16 instead of 32, by the
same laps. The same change did nothing for steps 10 and 11.

Step 13 is faster between the turns only (12.6 % instead of 11.76). In 20 simulated laps that saved 0.4 s a lap, and the car was
over the line as often as with step 12. A faster full lock (12.1 % instead of 11.3) saved 1 s, but the car then came out of the
second U-turn up to 1.6 cm over the line.

### Changes without a switch

These act with every file:

- The steering bytes the car does not hear are skipped (`STEERING_SKIP_DEAD` in `core/controls.py`, on).
- The speed table for the mat has its measured values above 7 %.
- With `path_wait`, no left lock begins by a path that lies beside the road when only one edge of the road is in view. In a
  simulated race on `real_board` such a path led the car off the board.

## Laps and battery in the car's window

**Laps** (`sim/place.py`, `sim/laps.py`). The boards the car drives on are traced, so the lines in a picture fit on the map in one
place only. `Placer` finds that place and follows it from frame to frame. On five filmed drives it was 0-0.3 cm off across the
road, and 0.8-0.9 cm in all, from the place the phone saw from above. `LapCounter` counts a lap when the car has come once around
from where it began. On a board it does not know, it counts 360 degrees of turning.

It runs in a process of its own (`LapWatch`) with a lower priority. A picture takes about 5 ms, and up to 170 where the whole
board is searched; in a thread of the window that could hold the driver back. The window never waits for it.

Each board has its own best time. A stopped car that is found more than 30 cm from where it stood was carried by hand:
its count goes on from the new place, and the way in between is no part of a lap.

**Battery.** The icon shows the shared number of `SpeedHold`, as a mean of about 10 s. Worked out for 12 recorded drives of
2026-12-24 and 25, it fell from 3 bars to 0 before the car was charged, and then from 4 (+0.6 to +0.9 %) to 1 (-0.9 %). It is
not a voltage, and the limits between its bars (`BATTERY_BARS` in `sim/broadcast.py`) were chosen from the same drives.

## Results

On the real car, pink mat:

| Step | Laps | |
|---|---|---|
| 1-3 | 71 s or less | clean |
| 4 | 39.1, 41.6 s | |
| 5 | 38.9, 43.4 s | then off the road at the second U-turn: not to be used |
| 6 | 24-26 s | up to 2.5 cm over the line |
| 7 | 22.5, 24.3 s | |
| 8 | 24.2, 24.3, 23.5 s | judged good by eye |
| 9 | 20.9, 20.9, 22.3, 21.4 s | at most 1 cm over the line, out of the second U-turn |

Step 9 on the first white board: 19.8, 18.9, 18.7 and 18.5 s, no line crossed. The two drives of step 9 are
`20261225_013334` and `20261225_013529`.

In the simulator, pink mat, with the simulated car fitted to the real drives:

| Step | Best lap |
|---|---|
| 10 | 18.2 s |
| 11 | 17.3 s |
| 12 | 16.2 s |
| 13 | 15.8 s |

The car went over the line there, mostly at the second U-turn: by up to 1.1 cm with an average battery, 1.6 cm with a full one.
These are predictions, not results of the real car.

## What is open

- **Steps 10 to 13 have to be driven**, in this order, each after clean laps with the one before it. The fastest one driven
  clean can then become `CAR_PARAMS`.
- **The second U-turn of the pink mat** leaves 0.9 cm of room at best, so a touch of the line by a few millimeters there is
  chance. Slowing down only there cost 2-5 s a lap and gained nothing.
- **The delay.** The newest drives show the wheel answering 0.16 s after a frame, while the driver assumes 0.25. A
  `steer_ahead_s` of 0.16 was no better in the simulator, so it stays.
- **The full-lock circle grows with speed**, and the driver uses one circle for all speeds.
- **The simulated car fitted to these drives** is not a settings file in the repository yet, so the lap times of steps 10 to 13
  cannot be repeated from the repository alone.
- **The second white board** was not part of the speed work.
