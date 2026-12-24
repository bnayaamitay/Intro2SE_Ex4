# Turning by the car's own circle, on a simulated mat that is the real one

Issue #50 (classic driver). Status: built and tested in the simulator and on recordings,
2026-12-24. The settings are in `params/classic_circle.json`, and `params/classic_out30.json` (three
clean laps on 2026-12-23) is unchanged. Driven the same day: two clean laps of the pink mat and a
mistake with another cause ([the first drive](#the-first-drive)), then a white board, where the car left
the road at the first bend ([the white board](#the-white-board)). With both fixed it drove well on these two
boards and on a second pink mat, and cut the corners of a fourth one, a second white board
([a narrow road with round corners](#a-narrow-road-with-round-corners)). With that fixed as well it passed the right
corners there and cut the left bend around the island, whose lock now waits for the island's tip (not driven yet).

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
  puts the answer 3-5 cm off. (Later the path was moved onto the dashes, and right corners wait for it too:
  see "A narrow road with round corners".)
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
- A road without a color of its own (white, black, grey) cannot be told this way: in three videos of dark mats
  and one of a white board the driver sees the same with the rule and without it. (Since the afternoon's drives such
  a road is told from the floor by its brightness: [below](#a-narrow-road-with-round-corners).)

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

**The joints are no danger here** as they are on the pink mat. Next to a white road the whole floor is dark, one
large area, and not a line. Only with the floor right in front of the car, where the road's color is taken, would a
joint look like one. In simulated races on `real_board`, `white_board` and two of the `board:` tracks that was so in no
frame, and a rule by brightness was left out at first. The next drives showed that the floor in that place does harm
without any joint ([below](#a-narrow-road-with-round-corners)).

## A narrow road with round corners

Three more drives in the afternoon (`20261224_143314`, `_144606`, `_144831`) went well: three laps of the pink
mat in a row, 85, 92 and 98 s, and the long white board and a second pink mat. A second white board did not
(`20261224_144307`, `_145116`, `_145347`). It is 100 x 70 cm, drawn by hand, with a road of 9-14.5 cm and round
outer corners. The car cut its right corners, once locked to the wrong side, and came out of its long bends
before their end.

**The distance of the line is not enough.** A right corner's lock began when the line across the road was
17 cm ahead. That number is the mats': a road of 11-13 cm and outer corners that are nearly square. On a
narrower road the middle of the next road lies farther behind the same line, and where the outer line is round
its nearest piece comes sooner. `lock_end` knew it: at the start of the first corner's lock it says -8.9 and
-9.2 cm in two drives, and by its own camera the car came out 8.1 and 7.5 cm to the inner side, over the line.

**A lock waits** (`path_wait`): a corner's lock whose line is near enough waits until it would end 2.5 cm to the
inner side of the road's middle, as the left locks that begin by the path do.

- The way that is left goes down by the car's motion, so the lock also comes when the path or the line is
  lost on the way.
- With the line 12 cm ahead the lock begins whatever the path says.
- A U-turn waits for this and for its own 14 cm.
- One frame's answer jumps by up to 4 cm on this board. What counts is the median of the last nine, moved with
  the car.
- A line across a round corner hardly has a side. Where only the path to the right shows a corner, a line that
  reads left does not make the car lock left; in a simulated race one frame did.
- No answer is taken from a path that runs beside the road while the lane sees the road well. In the simulator
  the path once followed the floor's joints along the board, for ten frames, and showed a left corner on a
  straight.

**The path has to lie on the middle** (`onto_middle`). It is mostly one line moved in by half the road's width,
and it keeps one width for the whole road. In this board's bends that was 15.5-16.3 cm where the road has 12-13,
and the path lay 2-3 cm too far in; that is also why right corners could not be judged by it before. The dashes are
on the middle, and where both lines are in view so is the way between them. Moved onto those, the path is right for
right corners as well: on the pink
mats it said -3.0 to -3.8 at the start of nine of that afternoon's locks, and the car came out at -1.2 to -4.6.
On the long white board it is worse (-1.1 and -2.0, and the car came out at -6.1 and -5.6): there the bends are wider than the
car's circle, and the lock has to end early.

On the good boards the right corners' locks begin 0.2-0.7 s later than they did, nearer to the middle.

**The floor passed for the road** (`driver/mat.py`, with `mat_color`). In `_144307`, at 21.9 s, the car was on the road,
pointed 25 degrees to the left of it and was steering back, when it locked left. The road's color is taken from a patch
in front of the car, 10 x 12.5 cm. The car looked over the board's edge there, more than half of the patch was floor,
and its median went from the board's brightness, 489 (B + G + R), to the floor's, 324. The board itself was then "not
road": one line across, 7.7 cm ahead. The strip right before the wheels, 2.5 cm deep, was still the board, as in all such stretches of
the five drives on white boards and of the course's video of one: 470-590 against 230-340 in the patch, for up to
5.5 s deep in the turns. So the brightness of a road without a color is kept too, from 30 frames in a row with both
edges in view, and it follows the light on that strip. While the patch is not as bright as that and the strip is, the
lines are looked for against the strip. In all other frames nothing changes. When neither is, for ten frames, it is
forgotten: the car is off the board, or the light is another one.

**One frame shows no corner** (`corner_line_frames`, two of the last four). In `_145116`, at 109.4 s, on a straight
with both edges in view, a single frame showed a line 6.8 cm ahead, to the left. In the replay the driver locked left.

**The clock ended long turns** (`corner_stuck_deg_s`, 5 degrees a second). `corner_max_s`, 15 s, is for a car
that is stuck at full lock. One throttle turns this car at 14-24 degrees a second on the mats, and on this board
at 8-10: both of its long bends, 175 degrees each, were cut off after 144 and 132. The clock now ends only a turn
that takes more than 3 s for 15 degrees, as the camera sees it; any other ends by its angle.

**In the simulator** (`real_board2`, eight races of 90 s with different seeds, before and after all of the above):

| | Exits | Off the road | Laps a race |
|---|---|---|---|
| before | 50 | 200 s | 0.66 |
| after | 28 | 104 s | 0.86 |

An exit is a wheel over a line. With each corner driven alone from eight starts, the car's middle crossed a line in
12 of 40 before and in none after, and the car had to be put back 16 times before and 3 times after (all at the
second corner, where a wheel stands on the inner line for more than 5 s).

**On the recordings.** Replays of the eight drives of that day, five on white boards and three on pink mats, lock at
the same corners and to the same sides as before where the car drove well. The wrong lock of `_144307` is gone.

**The next drives: the lock waits for the island's tip** (runs `20261224_173827` and `_173948`, on the same board). The
right corners were good. At the bend around the island the left lock began with the island's tip 18 and 16.5 cm ahead,
by the path alone (`path_lock`): in single frames the path cut in front of the island, and its predicted end jumped from
-15 to -2 cm. The car drove into the island, and in the second drive off the board. The tip itself was seen well all
along, coming nearer evenly. So a left lock by the path now also needs the tip near enough: the road's middle goes
around it half a road beyond it, and by that too the car's circle must end at -2.5 cm or past it (about 10 cm from the
camera). In the two drives it would have ended at -13 and -14.5. The day's other 17 left locks had no tip in view, or
one right beside the car. The tip's place goes on with the car's motion when it is lost from view.

**The other way round** (runs `20261224_180222` and `_180318`). Driven in the opposite direction the board has four left
corners, and the car passed all of them but one: at the end of the long straight it left the board four times out of
four. Three causes, all found by replaying the four tries with a little noise in the picture, eight times each:

- `path_wait` held the left lock back too, until the line was 7-13 cm ahead. The car's left circle is wider than the
  right one (radius 16.4 cm against 11.8) and needs the whole 18 cm at which the line begins the lock. A left lock now
  waits only for an island's tip. The path's word was late as well: the car still rolled at 10-13 cm/s after the
  straight, more than twice what its command says.
- One of the four locks was to the right. The path bent to the right 30 cm beyond the corner, and the rule that the path
  names the side when a round corner's line has none took that for the corner. It now asks for a bend that near, and for
  a line that hardly any frame read as a left one.
- Key C gave a horizon 5-9 rows too low on this board, three times out of seven: its road narrows ahead, so its lines meet
  too low. A line 15 cm ahead then seems to be 18 cm ahead. C now refuses a horizon more than 5 rows from the camera's
  usual one (192.5, the median of 52 drives), and without C the car starts from that one, not from 199.

With this the lock begins to the left with the line 16.5-18 cm ahead in all 32 replays. The next drive
(`20261224_182022`) was three laps in a row, 77-86 s each. In the fourth the car left the road at the wide left bend:
there the lock had been dropped after 14 degrees in every lap, because the old road still lay straight ahead, and it
began a second time, once to the right. A lock is now not over before 45 degrees while a line lies across the road.

**What stays.** The board's bend around its island has a radius of 13 cm, and the car's left circle 16.3. However
the lock begins, the wheels touch the outer line on the bend's second leg, by about 1 cm. In `_145347` the car
hardly moved in that bend: 31 degrees in 5.6 s at full left lock and 6 %. That is not a matter of rules; the
faster files give it 7 % there.

Tried and left out, since they changed nothing or made it worse: a lock that ends farther out where the road is
narrower, and a left U-turn by the path instead of its 14 cm.
