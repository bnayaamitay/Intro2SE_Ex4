# Turning by the car's own circle, on a simulated mat that is the real one

Issue #50 (classic driver). Status: built and tested in the simulator and on recordings,
2026-12-24. Not driven yet: the settings are in `params/classic_circle.json`, and
`params/classic_out30.json` (three clean laps on 2026-12-23) is unchanged.

## Problem

The car drives clean laps of the pink mat, but not every time: in the hallway drive of
2026-12-23 it missed the second left corner. The simulator could not help, since it did not
agree with the car: with the same settings the real car made three clean laps and the simulated
one left the road after 31 s.

## A simulator that agrees with the car

A phone above the mat filmed five drives. `tools/phone_path.py` straightens the picture to the
sheet's 100 x 70 cm and gives the car's true path; lined up with the drives' commands it shows:

| Measured on the mat | Before (tiles) | On the mat |
|---|---|---|
| straight speed at 5-7 % | `SPEED_TABLE` | 0.66-0.82 of it, by the evening |
| speed at full lock, of the straight speed | 0.32 right, 0.45 left | 0.62 right, 0.69 left |
| full-lock circle, rear axle | 11.0 cm right, 15.4 cm left | 11.8 cm right, 16.4 cm left |
| from a picture to half the turn it asks for | - | 0.25 s |

The simulated mat now has these speeds and circles, the road's own lines, dashes and sign traced
from the phone's picture (the outer line has almost square corners; a line drawn at a fixed
distance from the center came up to 4 cm early at the first U-turn), the car camera's lens, and a
picture as dark as its own. With `classic_out30.json` the simulated path lies within about 0.5 cm
of the real one through the first U-turn.

`params/sim_hallway.json` adds the hallway's light: rows of ceiling lamps that mirror in the
glossy marker. 31 % of the frames have a broken line there, against 33 % in the real drive.

## Where the car leaves the road

Eight simulated cars, each with its own speed and circle (which the driver does not know), drove
95 s each. With `classic_out30.json` they left the road 16 times, nearly always at the two right
U-turns. The room there is small: a full-lock circle is 24 cm wide and the two roads together 30.
Before the second U-turn the car has to be within 1.3 cm of the right place, and that place is
settled one corner earlier, where the lock of the second left corner begins. The real car has the
same problem: in the phone's videos of three good drives it came to that U-turn 3-4 cm nearer to its
inner side than this place, and touched the outer line after it.

## The rules

All are off by default; `classic_circle.json` turns them on.

**The lock begins where the car's own circle ends well** (`path_lock`, `path_lock_left_cm`).
`driver/turn_plan.py` lays the full-lock circle on the path along the road and asks: a lock begun
now, how far beside the road's center does it end? The answer grows by about 1 cm for every cm
driven. The lock begins once five frames agree that it is the wanted value, or at the line
across, whichever is first. The line alone was read late in 8 of 32 real left locks, which then
came 1.5-8 cm too late.

- Only for left corners. At a right corner of this mat the path bends back at its far end, which
  puts the answer 3-5 cm off.
- Never while a line, a far point or an island's tip says right, and not when the corner is first
  understood 3.5 cm too late: both false answers in ten drives came like that.
- A lock begun this early goes on for 45 degrees at least; until then the old road is still
  straight ahead and looks like the end of the turn.
- It counts as a U-turn's only with a tip seen in ten frames. Just before the second left corner its
  own inner edge can look like a tip for about three, and with a U-turn's rules that lock may go on to
  195 degrees.

**A U-turn has its own lock distance** (`uturn_turn_cm`, 14 cm, the corners' is 17). It is counted
on by the car's motion, since the line is often lost this near; when the whole lane is lost there, the
lock begins at once. At 17 cm the inner wheels ran over the island's line; the phone shows the real
car passing 1.5 cm from its tip.

**The turn before a U-turn brings the car to its outer side** (`corner_on_to_uturn`, `UturnApproach` in
`driver/turn_plan.py`). The U-turn's circle fills both roads, so its center belongs on the island's
axis, and the car has to come in one radius (11.8 cm) beside it. With the island's tip in view on the
other side, the turn ends when that circle fits:

- How far the car is beside the axis follows from the tip's place and the road's direction there.
- The direction is the median of the lane's heading while the tip is 16 cm ahead or more, less the
  4 degrees by which the lane is pulled into the U-turn even there; from then on it follows the turn
  the camera measures. Nearer, the lane already bends into the U-turn: its heading was 8 degrees off
  (up to 15) in the real drives, and the simulated car ended this turn 8-16 degrees short of straight
  ahead.
- Between sightings of the tip the car's place beside the axis moves along this turn's own circle. In
  the hallway's light a lamp's mirror image drew a tip on the other side for a few frames, and the turn
  ended 31 degrees early on the lane's word.
- A car that comes out too near the island turns on past straight ahead, by up to 12 degrees, and
  drives outward over the 5 cm that are left.
- Until the tip was seen often enough, the turn goes on until the road is within 3 degrees of straight
  ahead.
- The next lock to the tip's side is the U-turn's until the car has driven past the tip. Past straight
  ahead the tip is behind the edge of the view, and without this the lock counted as a corner's and
  ended 40 degrees too early.

Checked against the phone in three real drives: near the turn's end the direction was 1.2 degrees off
(-5 to +5) and the circle's center 0.6 cm (-1.4 to +0.5). In all three the car really came out 3-4 cm
too near the axis, and the rule would have turned on. In the 12 left and 14 right locks of five drives
it woke up only there, before the second U-turn.

**A turn ends when the road already bends the other way** (`corner_done_past_deg`, 60 degrees).
Otherwise that corner could run on to its 150 degree cap.

**Back to the middle right after a U-turn** (`uturn_exit_hold` off). The car comes out of it over
the outer line, and the hold kept its wheels there for 2 s.

**The memory of the road moves as the car does on the mat** (`on_mat`, `memory_camera_yaw`). It is
moved by the measured speeds of the mat, and turned by the yaw the camera measures instead of the
yaw the commands should give. At full lock that yaw also says how far the car drove, along its own
circle: over 15 locks filmed from above it was 3 % off on average, the command 12 %.

**Faster on the circle** (`turn_fast_speed`, `turn_fast_to_deg`, `uturn_fast_to_deg`). In the
clean laps of 2026-12-23 the car was at full lock for 58 s of a 98 s lap, and the full-lock circle is
as wide at 8 % as at 6 % (measured 2026-12-15).
So the car can drive the first part of a turn faster: until 35 degrees, and until 125 in a U-turn.
The motor slows down about 0.9 s after it is told to, well before the turn's end. The fast part ends
at once when the road already lies straight ahead, or in a frame whose yaw the camera did not read.

## Speeds, one step at a time

| File | Speeds | Laps in the simulator |
|---|---|---|
| `classic_circle.json` | those of `classic_out30.json` | 79-88 s |
| `classic_circle_step1.json` | 7 % in the turns and on the dashes instead of 6 % | 65-82 s |
| `classic_circle_step2.json` | also 8 % in the first part of each turn | 55-70 s |

Each step kept the road as well as the one before it. The car's turn rate at 8 % was never measured on
the mat: the simulated car turned at 29 degrees a second to the right and 23 to the left (the rate
measured on 2026-12-15, raised by what the mat adds at 6 %), and at 45 and 36 it stayed on the road
too. Driving the straights at 8 % as well did not work: laps of 41-56 s, but the car came to the first
U-turn too fast and left the road (10 times in the eight races below, 8 with 25 frames a second).

## Checks

**Simulator**, the eight cars, 95 s each, all on the same code:

| Settings | Light | Exits | Time off the road | Stuck |
|---|---|---|---|---|
| `classic_out30.json` | room | 16 | 47.6 s | 1 |
| | hallway | 15 | 37.0 s | 0 |
| `classic_circle.json` | room | 0 | 0 s | 0 |
| | hallway | 0 | 0 s | 0 |
| `classic_circle_step1.json` | room | 0 | 0 s | 0 |
| `classic_circle_step2.json` | room | 0 | 0 s | 0 |
| | hallway | 0 | 0 s | 0 |
| the same, 25 frames a second instead of 15 | room | 0 | 0 s | 0 |
| the same, the camera's angle wrong by 2 rows and 1 degree | room | 2 | 1.4 s | 0 |

The least room to a line in these laps is at the two U-turns: the wheels just touch the outer line
before the first one, and pass it by 0-4 mm after the second.

Put down at 24 places all around the mat, up to 2.5 cm off the middle and 20 degrees off its
direction, the simulated car left the road 18 times in 30 s each with `classic_out30.json` and 12
times with `classic_circle.json`, only where it was put down inside a turn. Seven of those 24 starts
end off the road with either file: finding the road again was not part of this work.

**Recordings.** Over eight real drives the new rules begin no lock to a wrong side. The first left
corner's locks stay where they were, and the second's come 1.2-2.0 s earlier; in the hallway drive
that is 1.5 s before the corner the car missed. A replay follows the recorded car, so what the
turns do after they begin is for a drive to show.

**The prediction against the phone.** At the second left corner it said 0.3, -0.5 and -1.2 cm where
the car came out at -1.1, -0.4 and -1.3. At the first one it was up to 2 cm off either way. The
wanted value, -2.5 cm, leans to the inner side on purpose: an error to that side costs a few
millimeters of the inner line, one to the outer side the next U-turn.
