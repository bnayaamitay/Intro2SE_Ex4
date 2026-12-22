# The measured steering: wider to the left, slower at full lock (2026-12-15)

## Why

The simulator and the driver assumed one full-lock angle (19°, a turn of about 11 cm
radius) both ways, and the speed of a straight line in every turn. Full-lock circles of
the real car at 30, 40 and 50 % (overhead videos with a tape measure, the car's own
recordings `output/car_20261215_112719` ... `_120039`) say otherwise:

| | Radius of the path | Turn rate at 30 / 40 / 50 % |
|---|---|---|
| Left | about 15.5 cm (14.3 and 16.3 from two videos) | about 10 / 20 / 45 °/s |
| Right | about 11 cm (10.5 from the video, 11.7 from the photo) | about 10 / 22 / 44 °/s |

The radius does not change with the speed. The turn rate is about the same both ways, so
the car is slower on a right circle than on a left one, and on both much slower than on a
straight line at 40 and 50 % (the speed table says 12 and 20 cm/s; on the circles it is
4-6 and 9-12 cm/s).

## Approaches

- **A: one full-lock angle per side and a speed loss in turns from the measured rates
  (chosen).** Few numbers, all measured.
- B: only the angle per side. Leaves the simulated car about twice as fast as the real
  one in a full-lock turn at 40 %, which is where the corner turns happen.
- C: a full table of speed by command and wheel. There are no measurements between
  straight and full lock to fill it.

## The design

1. `core/car_specs.py` is the one source:
   - `MAX_STEER_DEG = 19.0` stays the right lock (the tighter one; the track sizing that
     uses `MIN_TURN_RADIUS_CM` is unchanged).
   - `MAX_STEER_LEFT_DEG = 13.9`: the rear axle runs on 15.4 cm (the tracked point was
     about 1.8 cm ahead of it).
   - `steer_deg(wheel, max_right, max_left)`: wheel 0..100 to the front-wheel angle
     (+ right), straight lines on each side.
   - `FULL_LOCK_RATE_DEG_S = ((30, 10), (40, 21), (50, 45))` and
     `turn_speed_cm_s(pct, steer, max_right, max_left)`: at full lock the speed is the
     measured turn rate times the radius of that side (rates between 30 and 50 % read from
     the table, outside it clamped to its ends, never faster than straight); between
     straight and full lock it goes along a straight line with the share of the lock.
2. The simulated car (`sim/car.py`): the front-wheel angle with `max_steer_left_deg` for
   the left, and with `turn_slowdown` on, the speed of `turn_speed_cm_s` at the wheels'
   angle.
3. The driver: `steer_to_wheel` divides by the lock of the side it steers to
   (`Params.max_steer_left_deg`); its own odometry (`_own_yaw`, turn memory distance, loop
   memory) uses the same angle and speed as the simulated car, through
   `controller.travel_cm_s` (with `Params.turn_slowdown`, on by default).
4. `sim.params.old_speed_params()` keeps the old car for the tests of the driver's logic
   (symmetric 19°, no slowdown), as already agreed for the speed model; they move to the
   measured car when the driver is tuned for it.

## Left to the builder

How the tests measure a simulated circle; wording.
