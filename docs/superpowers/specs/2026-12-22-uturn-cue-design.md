# Classic driver: a U-turn seen from its island's tip (#50)

## Why

On the real mat the second right U-turn comes about 30 cm after the second left corner. The car
leaves the left corner on its outer side, which is the U-turn's inner side, so it reaches the
U-turn in the middle of the road or to its right. With a right-lock radius of about 11-12 cm on a
12.4 cm road, it needs to start at least 1.5 cm toward the outer side. It crosses the outer line
and leaves the mat (runs `car_20261222_202003`, `204440`, `204554`).

Neither early cue works there:

- **The far point (blue dot) points to the wrong side** (run 204554). In the 3 s before the right
  lock it names the right side in 21% of the frames and the left side in 47%. Three things cause it:
  - a road sign drawn on the mat, beyond the outer line, is typed a left edge and pulls the path
    toward it;
  - close to the car, the island's tip is a U only about 7 x 6 cm, and the edge length test
    measures its box, so it drops out;
  - the car's own turn out of the left corner takes the tip out of view.
- **The line across comes too late.** The U-turn's line across shows only at 15-19 cm: its far part
  is too faint for the line mask.

Patching the far point did not change the result: neither measuring a line along its length nor a
tighter side limit for edges helped (21% stayed 21%, or fell to 4% or 11%).

## The signature

A U-turn goes around an island's tip. On the approach, the island's edge on the inner side turns
back on itself. It forms one connected line, and its two ends both point back toward the car. Its
farthest point, the tip, lies ahead.

A prototype on the recordings found such a tip before the second U-turn in all three runs:
- 204554: from 42.8 s, 2.4 s before the lock;
- 204440: from 44.3 s;
- 202003: from 44.0 s.

The tip was 9.5-19 cm ahead and on the right. Elsewhere the prototype found only isolated frames,
more than 30 cm ahead (blurred far lines), and a real tip in front of the car while it stood still.

The sign drawing does not turn back. It is a closed ring, and ordered from its point nearest the
car, both of its halves run forward.

## What changes

1. **Tips among the points** (`driver/simple/points.py`, with `uturn_cue` on). `find_points` also
   tests each non-dash line, not only those long enough to be an edge. A line is an island's tip
   when all of these hold:
   - it holds at least half a road width of line;
   - ordered along the line from its end nearer the car (as the edge tangents are), the
     directions at its two ends are each consistent and are opposite, turned back by at least
     135 degrees;
   - its farthest point lies at least 1.5 cm beyond both ends, so the U opens toward the car;
   - its two legs lie at most a road width apart, measured across them. A wider U is the outer
     edge of the whole U-turn, not an island;
   - its point nearest the guide lies 0.2-0.7 road widths from it. A drawing beyond the outer line,
     or the next road over, lies farther;
   - its farthest point is at most 30 cm ahead.

   Its side (+1 right, -1 left) is the side of the guide it lies on. `Points` gains `tips`: for
   each tip, its side and that farthest point (the apex).
2. **A tip memory** (`TipMemory`, `driver/simple/memory.py`), kept by the path finder.
   - Each frame the remembered apex moves by the car's own motion (the path memory's arc model).
   - A sighting on the same side within 6 cm of the remembered apex updates it.
   - A new tip becomes active once it is seen twice within 5 frames. One stray sighting does not
     replace an active tip.
   - The tip is dropped when its apex is less than 3 cm ahead (the car is beside it), after 50 cm
     of driving without a new sighting, and on `forget` and `new_view`.
3. **The lane** gains `uturn_side` (+1, -1, or 0 for none) and `uturn_cm` (the apex's forward cm).
   The classic `Driver.step` fills them from the active tip. When the controller turns at full lock
   to the tip's side, the U-turn has begun, and the driver clears the tip.
4. **The controller** (with `uturn_cue` on):
   - `_turn_ahead`: a tip ahead is a turn ahead, to its side, at full strength. A line across with
     a known side still comes first; the tip comes before the far point. The early outside line
     then takes the car toward the outer side, up to the room (3.6 cm on a 12.2 cm road). It holds
     the car there until the corner turn, even after the tip has left the view.
   - `_exit_keep`: at the end of a corner turn, a tip ahead on the other side sends the car across
     to its outer side at once. This is the rule `_next_side` already applies to a far point seen
     during the turn.
   - `_corner`: when the line across shows no side, the tip's side counts before the far point's.
5. **The overlay** draws the active tip as a magenta ring at its apex, so the user can see when
   the driver has seen a U-turn coming.
6. **Params:** `uturn_cue` (default off; on in `params/classic_out30.json`). The shape limits stay
   as constants in `points.py` and `memory.py`, each with the measurement behind it.

## Not changed

- The far point and the path. The sign drawing stays on the mat, cannot be removed, and still
  pulls the path. Before a U-turn the outside line no longer depends on the path's far end.
- The first right U-turn: the car is already at full right lock from the corner before it and
  leaves that corner on the U-turn's outer side, so no tip is needed there.

## Checks

- **Tests on synthetic roads:**
  - a U-turn ahead, to the right and to the left, gives one tip with its side and apex;
  - a tip so close that the view cuts its legs is still found;
  - a ring beside the road, a straight road, a 90-degree corner, and a tip more than 30 cm ahead
    give none;
  - with the switch off there are no tips.
- **Tests on the memory:** two sightings, the car's motion, being passed, the 50 cm limit, a stray
  sighting.
- **Tests on the controller:**
  - the tip outweighs a far point on the other side;
  - the crossing at a corner turn's end;
  - the corner's side when the line shows none.
- **Replays of the real runs:**
  - tips are seen only before U-turns;
  - before the second U-turn of 204554, 204440 and 202003, the outside shift (open loop, the car's
    own commands) reaches the outer side before the lock.
- **The related test suites, and one 60 s `real_mat` race** with the switch on.

## Results (2026-12-22)

Replays of the real runs with `params/classic_out30.json`, open loop (the car's own commands move
the memory), the switch on and off side by side:

- **Where tips are held:** only before the second right U-turn: 204554 42.8-45.1 s, 204440
  44.3-46.7 s, 202003 44.2-47.5 s, and on each lap of 193052 (46.3-47.5, 72.5-73.2,
  124.6-125.6 s). Elsewhere: one frame off the mat (204554, 61.2 s), and a real tip while the car
  stood still (193052, 161-170 s). None before the first U-turn.
- **204554:** the shift stays at -3.5 cm, on the outer side, from 42.8 s to the corner turn at
  45.1 s. It holds through the far point's flip to the left (-9 to -16 cm, toward the drawn sign).
  In the 3 s before the lock the turn ahead names the lock's side in 91% of the frames. Without
  the cue it is 21%, and the other side 47%.
- **204440 and 202003:** the tip appears while the car is still in the second left corner's turn.
  At that turn's end the car crosses to the outer side at once.
  - In 204440 the replayed driver then turns right at 46.7 s, where the car had turned left.
  - In 202003 the left turn ends 0.1 s before the right lock, which leaves no time to move out.
    That is a matter of when the corner turn ends, not of the cue.
- **Other locks:** at every other lock the shift is the same with the cue on and off.
- **Cost:** the tips search takes 2.9 ms per frame on average (p95 4.5 ms), of a 21 ms step
  (204554, 20-46 s).
- **The 60 s `real_mat` race** with this set ends at 0.42 of a lap with the switch on and off alike
  (two exits, the first at 31 s). It does not reach the second U-turn, so it shows no change.

## The U-turn's full lock (runs 221846, 221944)

With the cue on, the car came to the second right U-turn on its outer side in both runs (shift
-2.6 cm) and began the lock there. Both times the lock ended after 5 s, on one edge
(`corner_done_one_edge_s`), with the car only about 90 degrees round. The phone video shows it
heading across the U-turn's bottom, just below the island's tip. The one edge was the U-turn's
straight outer line. The car then steered left and the next line across read as a left corner.

A corner turn that begins with a tip of its side ahead is now marked as a U-turn, and one edge
ends it only after `uturn_done_one_edge_s` (10 s on the car). The right lock turns about 16
degrees per second (90 degrees in 5.7 s), so the 173 degrees take 10-11 s. The first U-turn,
which has no tip in view, ended at `corner_max_s` (12 s) and came out right.

## A tip whose apex the view loses (run 223430)

The second right U-turn comes 1.6 s after the second left corner. In run 223430 the car left
that corner on its right, the U-turn's inner side. The tip showed only 0.8 s before the lock,
too late to cross. The right lock's circle (about 11 cm) ends about 22 cm across from where it
starts, so from the inner side the car left the mat at the U-turn's end.

The island was in the line mask well before that, but in two pieces. About 20 cm ahead the
apex, a line across the view, is too thin for the mask. Each leg alone is a straight line, and
the two legs' far ends were 4.0 to 1.6 cm apart (42.3-42.8 s).

When no line is a tip, each two lines whose far ends come within `TIP_JOIN_CM` (4.5 cm) are
bridged and tested as one, with every check of a tip. Each must reach `TIP_JOIN_LEG_CM` (7 cm)
ahead: the island's legs reach 11-12 cm. Without that rule, two short slanted pieces made a false
tip in 193052 (126.7 s).

**Results** (the seven runs, open loop):
- Tips are seen earlier:
  - 223430: 41.9 s at 21.9 cm (was 43.2 s at 16 cm). That is still in the second left turn,
    so at its end the car crosses to the U-turn's outer side (shift -3.0 cm; it was +2.9 cm).
  - 202003: 43.0 s (was 44.2 s).
  - 204440: 42.8 s (was 44.3 s).
  - 221846: 19.7 s (was 21.1 s).
  - 221944: 48.7 s (was 50.3 s).
- Some first U-turns now show their tip as well (202003, 223430).
- There are no other tips in the seven runs.
- Cost: the tips search now works on each line's box. It takes 2.65 ms per frame on average
  (p95 5.6 ms); the step peaks at 32 ms (223430, 30-46 s).

## Across to the U-turn's outer side, harder (run 231518)

With the earlier tip, the car crossed at the second left corner's exit and moved 4.1 cm in the
1.4 s before the lock: from 2.4 cm on the inner side to 1.7 cm on the outer side, of the 3.4 cm
of room. From there the U-turn ended on the outer line. The phone puts the right lock's radius
on the mat at about 13.5 cm, against 11 cm measured on 2026-12-15. After the lock the car stood
off the mat. It read a seam in the floor and the mat's edge as a road, and drove along them.

The crossing was held gentle: `far_out_wheel` (30) kept the wheel at 20, and then, with the
U-turn's line across ahead, `corner_out_right_wheel` (15) kept it at 35. While a tip is held and
the shift lies on its outer side, both limits are now `uturn_out_wheel` (50 on the car: the
road's own wheel is the only limit). Replayed, the wheel goes to 0-16 and then 23-28, where the
car had 18-20 and then 35.

## The same-side rest held the second left turn back (232852)

`corner_rest_s` (2 s, counted from the previous same-side turn's end) blocks the car's own corner
lines right after a turn. It also blocked the second left corner: in 17 of 26 laps of the
recordings the L95 -> L90 gap was 2.0-2.3 s, never less, and in the replay of 232852 the L90
turn waited 0.57 s (its line across came within reach at 16.3 cm and the turn began at 13.6 cm).
A late L90 is a wide L90, and a wide L90 leaves the car on the inner side of the second U-turn
(the phone put it 3.1-4.0 cm inside the center there). The car's own lines came at most 1.17 s
after a turn (204554, after an early U-turn end); the next corner's line came 1.30 s or more
after. classic_out30 now rests 1.2 s. Replayed, L90 begins 0.7 s (2.7 cm) earlier in 232852, and
five more runs (231518, 223430, 221944, 204554, 161323) show no extra turn; three of their turns
begin 2-6 cm earlier.

## One throttle byte faster (run 001936)

At corner_speed 7.06 % (byte 0x90, one above 6.05 %) the camera's yaw (the room above the horizon,
phase correlation) put the full lock at 16.0-16.3 deg/s right and 11.9-14.1 deg/s left, against
14.1-14.4 and 10.9-15.6 at 6.05 % in 232852: 1.13x, inside the 14-24 deg/s that one byte already
spans from run to run. Turn timers scaled for 1.4x cut the first U-turn at 148 deg (corner_max_s
9 s), and at the higher straight speed the steering swung 67 -> 11 -> 98 -> 0 within 4 s after an
early end of the first left turn, until the road was lost. params/classic_out30_fast.json keeps
the faster set with its timers set back for 1.13x. Time-based turn ends stay fragile while the
rate varies this much; an end by the measured angle would not.
