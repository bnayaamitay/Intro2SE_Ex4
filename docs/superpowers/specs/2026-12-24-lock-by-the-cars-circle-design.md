# Turning by the car's own circle, on a simulated mat that is the real one

Issue #50 (classic driver). Status: built and tested in the simulator and on recordings,
2026-12-24. The settings are in `params/classic_circle.json`, and `params/classic_out30.json` (three
clean laps on 2026-12-23) is unchanged. Driven the same day: two clean laps of the pink mat and a
mistake with another cause ([the first drive](#the-first-drive)), then a white board, where the car left
the road at the first bend ([the white board](#the-white-board)). Both are fixed, and not driven yet.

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
- It counts as a U-turn's only when the car drove 2 cm with an island's tip in view (see "What looks
  like an island" below). With a U-turn's rules that lock may go on to 195 degrees.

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
- A heading by which the whole turn is under 45 degrees is not counted: it is the old road, still
  straight ahead.
- Until then, from the first sight of a tip on, the turn goes on until the road is within 3 degrees of
  straight ahead. Any tip does this, for the rest of the turn: with a false one the turn only ends nearer to
  straight ahead. In a simulated race the true tip came and went, the turn ended 25 degrees early in a
  frame without it, and the car came out of the U-turn 0.9 cm over the line.
- A U-turn itself is never the way into another one.
- The next lock to the tip's side is the U-turn's until the car has driven past the tip. Past straight
  ahead the tip is behind the edge of the view, and without this the lock counted as a corner's and
  ended 40 degrees too early.

Checked against the phone in three real drives: near the turn's end the direction was 1.2 degrees off
(-5 to +5) and the circle's center 0.6 cm (-1.4 to +0.5). In all three the car really came out 3-4 cm
too near the axis, and the rule would have turned on. In 65 locks of ten
real drives, replayed, it was used seven times, always in the second left corner before the second U-turn.

**What looks like an island** (`TIP_SEEN_CM`, 2 cm). Two lines cut off by the side of the view, or a
corner's inner edge where the picture is dark, can look like an island's tip for a few frames. On this mat
driven clockwise every tip on the left is such a one. In ten real drives they stayed in view while the car
drove 1.1 cm at most, and the real tips 2.9 cm or more (5-16 cm in the turn before the second U-turn). So a
tip counts after 2 cm, and for the end of a turn the stretches in which it was in view are added up, since
a real one may flicker. Two exceptions: at a right lock any tip still ahead counts at once, and one real tip
was in view for 1.8 cm only, before a right lock. A way is compared, not a time or a number of frames: a
faster car or a slower computer sees less of the same tip. The first version of the rule above believed a
tip at once, and in a replay of a clean drive it would have ended the first right turn after 23 of its 72
degrees.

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
| `classic_circle.json` | those of `classic_out30.json` | 76-88 s |
| `classic_circle_step1.json` | 7 % in the turns and on the dashes instead of 6 %, 6 % with one edge in view instead of 5 % | 65-82 s |
| `classic_circle_step2.json` | also 8 % in the first part of each turn | 49-62 s |

Each step kept the road as well as the one before it. The car's turn rate at 8 % was never measured on
the mat: the simulated car turned at 29 degrees a second to the right and 23 to the left (the rate
measured on 2026-12-15, raised by what the mat adds at 6 %), and at 45 and 36 it stayed on the road
too. Driving the straights at 8 % as well did not work: laps of 41-56 s, but the car came to the first
U-turn too fast and left the road (10 times in eight races of 95 s, 8 with 25 frames a second).

## Checks

**Simulator**, the eight cars, 95 s each, with all the changes of 2026-12-24, those after the two drives below
too (`classic_out30.json` before them). The picture came 15 times a second where nothing else is said; the real
camera sends 25.

| Settings | Light | Exits | Time off the road | Stuck |
|---|---|---|---|---|
| `classic_out30.json` | room | 16 | 54.7 s | 2 |
| | hallway | 13 | 35.6 s | 0 |
| `classic_circle.json` | room | 0 | 0 s | 0 |
| | room, 25 frames a second | 0 | 0 s | 0 |
| | hallway | 0 | 0 s | 0 |
| | room, the camera's angle wrong by 2 rows and 1 degree | 1 | 0.8 s | 0 |
| `classic_circle_step1.json` | room | 0 | 0 s | 0 |
| `classic_circle_step2.json` | room | 0 | 0 s | 0 |
| | hallway | 0 | 0 s | 0 |

In the one exit the car came to the first U-turn along the outer line, and went 3 mm over it.

The rest of this section was measured before the two drives.

With a false tip planted in every plain right turn, as in the real drive of 2026-12-23, eight more races
had no exit; those turns went on to 94-98 degrees instead of 73. On eight other tracks (`narrow:1` to
`narrow:8`, with the real car on them) `classic_circle.json` left the road 6 times, 30 s in all, and
`classic_out30.json` 15 times, 57 s.

The least room to a line in these laps is at the two U-turns: the wheels just touch the outer line
before the first one, and pass it by 0-5 mm after the second.

Put down at 24 places all around the mat, up to 2.5 cm off the middle and 20 degrees off its
direction, the simulated car left the road 18 times in 30 s each with `classic_out30.json` and 12
times with `classic_circle.json`, only where it was put down inside a turn. Seven of those 24 starts
end off the road with either file: finding the road again was not part of this work.

**Recordings.** Over ten real drives the new rules begin no lock to a wrong side while the car is on the
mat. The first left corner's locks stay where they were, and the second's come 1.2-2.0 s earlier; in the
hallway drive that is 1.5 s before the corner the car missed. A replay follows the recorded car, so what
the turns do after they begin is for a drive to show.

**The old settings on this code.** Some fixes have no switch: which pieces of a line are joined, the far
point's side by votes over half a second, and a left lock that is a U-turn's only with a believed tip.
So `classic_out30.json` does not drive exactly as before. Over the ten drives its locks begin on the same
sides and within 0.5 s of where they did.

**The prediction against the phone.** At the second left corner it said 0.3, -0.5 and -1.2 cm where
the car came out at -1.1, -0.4 and -1.3. At the first one it was up to 2 cm off either way. The
wanted value, -2.5 cm, leans to the inner side on purpose: an error to that side costs a few
millimeters of the inner line, one to the outer side the next U-turn.

## The first drive

Drive `20261224_112719` with `classic_circle.json`: two clean laps, 84.6 and 90.6 s (the drives of the
day before took 97-99 s with `classic_out30.json`). The first U-turn ended at 163, 161 and 162 degrees
and the second at 160 and 157. In the third lap the second U-turn's lock ended after 98 degrees and
the car drove straight on, off the mat.

**Why.** The mat lies on 60 cm tiles, and the joints between them are thin dark lines. One of them goes
straight on from the bottom of that U-turn, at the height of the middle of the road there, and that is
where the camera looks over the mat's corner. The lane finder took the road's color from the patch in
front of the car, by then the floor. Far ahead the joint broke into short pieces: a dashed road, straight
on, three frames in a row, and a lane that sure ends a turn at any angle. The scribble in that corner of
the mat has no part in it: with the scribble painted over in the recording, the turn ends in the same frame.

A least angle for a U-turn would not do: a plain right corner sometimes passes for one (54-91 degrees),
and there the turn has to end early.

**The rule** (`mat_color`, `driver/mat.py`): a line counts only with the mat's own color around it.

- The color is taken without its brightness (the red and green shares of B + G + R). It is learned from
  the patch in front of the car once thirty frames with both edges in view, one after the other, agree on
  it. On the pink mat 99 % of those frames do. On a video of a dark mat the light tinted the patch in up to
  five in a row; learned from those, a wrong color hid the lines in 60 % of that video.
- It then follows the light slowly, as long as the hue stays within 22 degrees: along the drives the mat's own
  moved by 16 at most, and brown wood, which would pass for a light pink mat, is 30 off a pink. It is kept until
  the car is driven by hand, measured with key C or put back on the road: only then may it be on another track.
- Something red in front of the camera has the mat's hue but is much stronger, so the color does not follow it.
  If the hue is right and the strength less than half or more than twice the kept one for ten frames in a row,
  the mat is in quite another light, and its color is learned again. Neither happened in the 18 drives.
- In 16 drives, one thin line in six up to 28 cm ahead lay on the floor. Around those the share of the
  mat's color was -0.5 to 0.3, around the ones on the mat 0.5 to 1.4; the limit is 0.4.
- Past the mat's corner, how bright the road is comes from the mat's own pixels near the car, not from
  the patch, which shows the floor there.
- Where the floor itself differs from the mat as a line does, a road line that touches it is one piece
  with it. Such a piece is taken apart, and the line stays.
- A road without a color of its own (white, black, grey) is driven as before: in three videos of dark mats
  and one of a white board the driver sees the same with the rule and without it.

**On the recordings.** In the third lap the full lock now stays on through all the views that ended it. Over
18 drives (38,873 frames) the road is lost in 6.2 % of the frames instead of 2.5 %. Outside a turn it is
lost for more than 0.3 s in four places where it was not before: in all of them the car stands on the floor,
off the mat. In 20 more frames, picked at random among those where the driver now sees something else, no
line of the road was dropped. A replay follows the recorded car, so how the car goes on from there is for
the next drive to show.

## The white board

Drive `20261224_122836`, the first on a white board (160 x 60 cm), with the same settings. At the first
right bend the full lock began about 10 cm too early and went on for 150 degrees, over the inner line. A
second later came another one, just as long, and the car left the board. Three things came together.

**The camera leans.** It sits 1.3 degrees to the left in its housing: in its picture the room's upright
edges lean to the right, by the median of 59 drives. The floor on the right side of the road then looks
nearer than it is. On the pink mat nobody saw it: its corners are sharp and the line across them is long.
On a wide bend the far piece of the outer line, on the right, came to 17 cm in one frame, and that begins
the lock. With the lean taken out of the recording the line stays 18-19 cm ahead there, and no lock begins.

Now the lean is part of the camera's mount (`Mount.roll_deg`, `car_specs.CAMERA_ROLL_DEG`). The driver turns
its view back by it, and on the three real boards the simulated camera leans the same way. Key C cannot
measure it, since the lines of a straight road meet in one point with a lean or without; nor can one look at
the room: the pink mat is not flat, and on its start straight the whole car leans 3-4 degrees the other way,
together with the road. Laid on the boards as they are drawn, the lines the car saw fit best with 1.3 degrees
on both of them. In 18 drives on the pink mat the right corners' locks begin where they did with it, the left
ones' 0.17 s earlier (medians). Recordings from before keep replaying without the lean, as they were driven.

**The bends are wider than the car's circle.** Their centers have a radius of 16-19 cm, the pink mat's
corners 10-11, and the car's full lock 11.8. A lock in such a bend is right for a part of it, and has to
end early.

**The lock did not end.** On this board only one edge is in view inside the bend, and one edge ends a right
corner only past 115 degrees (`corner_done_one_edge_right_deg`): in a U-turn whose island's tip was missed, one
edge shows a false road straight ahead at 62-90 degrees. What tells the two apart is the line across the
road: in such a U-turn the outer line lies there all along, on the white board there is none.

So one edge now ends a right corner from 60 degrees on, as it does a left one, once no line across was in view
for half a second (`corner_done_clear_s`). A frame that shows no road at all does not count for that: past the
mat's corner, where only the floor is in view, nobody knows what lies across. Of the 88 right turns of the 18
drives on the pink mat this ends five, each with both edges of the next road in view within half a second.

Two other rules were tried and left out. No lock at all in a bend measured wide changed nothing on the
white board, and the car left the road on `board:2001`. Ending a lock whose predicted end lies far inside
the road would have ended a real U-turn in the recordings.

**In the simulator.** `real_board` is that board, traced from the phone's video, and `real_mat2` a second pink
mat, traced from a photo. Of 30 races of 90 s, 18 of them on the three real boards both ways round, the lean
alone left three with an exit. One was on the white board and looked like the real drive: a lock of 154 degrees.
With the driver's horizon 2.6 rows wrong as well, another race on the white board ended like that. With the new
rule the car stayed on the road in all 24 races on the real boards, 12 of them with the horizon wrong by 2.6 rows
up or down.

**No rule by brightness.** The joints between the floor's tiles are no danger here as they are on the pink mat.
Next to a white road the whole floor is dark, one large area, and not a line. Only with the floor right in front
of the car, where the road's color is taken, would a joint look like one. On the simulated pink mat that is so in
11 % of the frames, in its U-turns at the mat's corners; on `real_board`, `white_board` and two of the `board:`
tracks, on the same floor, in none.
