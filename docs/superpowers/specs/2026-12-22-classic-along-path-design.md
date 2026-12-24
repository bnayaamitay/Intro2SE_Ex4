# Classic driver: the path along the road in turns and for the far point (#50)

## Why

The classic lane finder scans the bird's-eye view row by row and fits the center as x(row). A
road that runs across the view cannot be written that way. In a full-lock turn the car looks at
the road from the side, so the yellow line and the road band jump to any shape. On run 132636
(2026-12-22) the car spent 58% of its time in full-lock turns. Two things depend on that line
there:

- **The end of the turn:** a turn ends when the road is straight ahead and near.
- **The far point:** it follows the line. A turn that goes off to the side shows late, and a
  left corner showed only at 16-18 cm, where the turn already starts.

The simple driver (#48) already builds a center path walked along the road, and a road running
sideways is no problem for it. Its memory carries the path between frames, moved by the car's
own commands, also through frames with no line in view.

## What changes

1. **One perception object for both drivers.** The simple driver's stages 1-3 move into
   `driver/simple/perception.py` (`PathFinder`): typed points, the road width, the kept road color,
   and the path memory. `find(bev, valid, birdseye, ran, dt)` returns the path. The simple driver
   uses it as before, so its behavior does not change.
2. **The classic driver runs it too** when the switch `along_path` is on (off by default). The
   path memory moves by the classic driver's own last command, or by `ran(cmd)` in a replay of
   a recording.
3. **Where the path is used.** Normal driving keeps the row-based lane for steering; it works on
   the real mat (1.5 laps on run 130226), and the simple driver's steering was weaker there.
   - **The far point** comes from the path whenever there is one: `far_point_cm` along it, and
     `far_side_cm` against the path's near direction. It keeps the rule that the far point lies
     at least `far_min_gap_cm` past the steering point.
   - **In a corner turn or the turn memory** (state at the frame's start), the lane the controller
     sees takes its center line, steering point and heading from the path. The steering point is
     `steer_lookahead_cm` from the camera, along the path, extended straight when the path is
     shorter (`extend_to`). The confidence, the road width and the line across stay the row
     finder's. The overlay draws that lane, so the yellow line and the band follow the road
     around the turn.
4. **Not in this step.** Steering from the path in normal driving, and choosing the side of a
   single line from the memory.

## Tests

- The simple driver's tests pass unchanged after the move to `PathFinder`.
- `along_path` off: the classic driver's results are the same as before.
- A synthetic road with a left corner 20 cm ahead: with `along_path`, the far point lies on the
  turn's side, and `far_side_cm` is negative.
- In a corner turn, on a road that runs across the view: the lane's center line spans sideways,
  and the heading is toward the road's direction.
- `forget_motion` and `set_calibration` clear the path memory, and the kept color and width.

## Checks before the real car

- A replay of run 132636 with its commands (`ran`): during the turns, the yellow line follows the
  road, and the turn end times do not get worse.
- How early the far point shows each turn, compared with the row-based far point.
- The frame time stays within the budget (the simple pipeline took about 20 ms).
