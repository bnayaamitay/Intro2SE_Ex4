# Real speed model

Part of #40 (stage 2 branch). Short design.

## Why

The simulator turns a speed command into cm/s with one straight line: `pct / 100 * 83`.
The 83 cm/s at 100 % comes from a review and was never measured. A measuring drive on the
real mat (`output/car_20261213_212856`, straight runs at fixed commands) shows the real car is
3 to 9 times slower at the speeds the driver uses, does not move at all below about 18 %, and
answers a speed command about half a second late. So the driver is tuned in the simulator
for a car that does not exist, and what works there does not carry over to the mat. The
driver also uses the same straight line to turn its commands into distance (loop memory,
turn memory by distance, look-ahead that grows with speed, the push check's own yaw).

## Measurements

Speed was measured from the recording: the dashes are followed from frame to frame in the
bird's-eye view (which is in cm), and the distance is summed over each run.

| Command | Real speed | Now in the simulator |
|---|---|---|
| 15 % and below | 0 (the car does not move) | 0 - 12 cm/s |
| 22 % | about 1.8 cm/s (20 cm in 17 s) | 18 cm/s |
| 30 % | about 3 cm/s (27 cm in 8.5 s) | 25 cm/s |
| 40 % | 10 - 14 cm/s | 33 cm/s |
| 50 % | about 20 cm/s (short run) | 42 cm/s |
| 60 % | 21 cm/s and still rising (short run) | 50 cm/s |
| 100 % | not measured | 83 cm/s |

Timing: the car starts moving about 0.5 - 1.3 s after the command reaches its value, takes
about a second more to reach its speed, and keeps rolling about 0.5 - 1 s after a stop
command. At wheel 50 the car drifts to the right (not handled here).

## Goals

- The simulated car moves at the measured speed for each command, with the measured delay.
- The driver turns commands into distance with the same numbers.
- The numbers live in one place, so a better measurement later changes one table.

## Non-goals

- Re-tuning the driver's speeds for the slower car (the next step; the user decides it).
- The drift to the right at wheel 50.
- Measuring 100 % or reverse (the table marks them as guesses).

## Approaches

- **A table with a speed delay (chosen).** `core/car_specs.py` holds a table of command % to
  cm/s, read with straight lines between its points; the simulated car gets a delay on the
  speed command and slower speed-up and slow-down. Follows the measured curve, including
  the dead zone and the jump between 30 % and 40 %.
- **Lower 83 and add a dead zone.** One number and one threshold. Cannot give 3 cm/s at 30 %
  and 20 cm/s at 50 % at the same time, which is the part that matters.
- **A fitted formula.** Five noisy points do not justify a formula; a table is easier to
  correct after the next measurement.

## The design

1. `core/car_specs.py`: `SPEED_TABLE` (command %, cm/s) =
   `(0, 0), (18, 0), (22, 1.8), (30, 3.0), (40, 12.0), (50, 20.0), (60, 25.0), (100, 50.0)`,
   the 100 % point marked as a guess (a straight line from the measured points). A function
   `speed_cm_s(pct)` reads it with straight lines between the points; a negative command
   (reverse) uses the same table by its size, with the sign kept. `MAX_SPEED_CM_S` becomes
   `speed_cm_s(100)`.
2. Simulated car (`sim/car.py`, `sim/params.py`): the target speed is
   `speed_cm_s(pct) * noise` instead of the straight line. A new `speed_delay_s = 0.5`:
   the speed part of a command reaches the motor that much later (the steering does not
   wait). `speed_tau_up_s` 0.3 -> 0.8 and `speed_tau_down_s` 0.15 -> 0.4, so the car takes
   about a second to reach its speed and rolls on after a stop. `max_speed_cm_s` stays as the
   scale of the camera's motion blur, equal to `speed_cm_s(100)`.
3. Driver (`driver/controller.py`): the four places that compute `speed / 100 * MAX_SPEED_CM_S`
   use `speed_cm_s(speed)` instead.
4. A small tool, `tools/speed_from_video.py`, that measures the speed per command from a
   recording the way the table was measured, so the next measuring drive (100 %, longer
   runs at 50 - 60 %) can update the table.

## Calls left to the builder

- Simulator tests that assume the straight line (distances, lap times, a lap in a fixed
  time) are updated to the new model: longer race times in the test, not weaker checks.
- The benchmark and README tables are not regenerated in this change (they belong to the
  re-tuning step).

## What it costs if wrong

The driver's simulator results change a lot: the same commands now crawl. Driver settings
tuned before this change are not comparable with results after it. If the measurement is off
(it is noisy at 22 - 30 % and short at 50 - 60 %), the next measuring drive fixes the table.
