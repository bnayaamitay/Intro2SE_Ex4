# Driver: tight turns

Date: 2026-12-06
Status: approved in conversation (short design; Claude's calls are marked)
Issue: #6
Builds on: [2026-12-04-lane-following-design.md](2026-12-04-lane-following-design.md),
[2026-12-06-simulator-design.md](2026-12-06-simulator-design.md)

## Intent

In the simulator the default driver leaves the track in the first turn tighter than about
20 cm radius, which is every hairpin of the dark mat and the white board. The goal is that
it drives those tracks without leaving them, without getting worse on the real videos.

## What the simulator showed

- With one edge visible, the center is taken as the edge ± half the road width **sideways
  in the same row**. In a tight turn the edge is strongly tilted, so the real center is
  along the edge's normal, not sideways; the target came out about half the true offset.
- The target is the center **25 cm straight ahead**. On a turn this tight there is no center
  point that far forward.
- In a 180° hairpin the road after the turn is completely out of the camera's view. The
  estimate then jumps to "straight ahead" and the car leaves the road.
- A spike of the first two fixes: the first turn of the white board is followed with the
  target within ~1 cm of the true one, and the A0 oval is lapped when the turn speed is
  lower; the 180° hairpins still fail at the same spot at every speed.

## Approaches (the user picked A + C)

- **A. Correct center and target in turns.** Center from one edge along its normal; target
  at a fixed *distance* from the camera on the center curve (the farthest point if the
  curve is shorter). Fixes the first two causes.
- **B. Steer by the measured curvature of the outer edge.** Rejected: depends on a short,
  noisy curvature estimate and adds a second signal to tune.
- **C. Turn memory.** When the driver is already in a tight turn and the lane estimate
  suddenly jumps toward straight or the other way (or is lost), keep turning the same way,
  a little harder each frame, at a low speed, until the road comes back where expected or
  a short time passes. Fixes the third cause.

## Design

### A. Center and target (driver/lane.py)

- After the row scan, every row whose center came from one edge gets it from that edge's
  local direction instead (a line fit through the nearest 5 points of that edge): center =
  edge point + half the road width along the normal pointing into the road. The point keeps
  its own row, which may differ from the edge's row (even below the bird's-eye view); the
  center curve is fit through these points as before.
- Target: walk the fitted center curve from the nearest point outward and take the first
  point whose distance from the camera's ground point is at least `steer_lookahead_cm`; if
  none is that far, the farthest point. `target_cm` = that point's (lateral, forward) cm.
- `center_offset` (CSV) keeps its meaning: the center's lateral position at the look-ahead
  row (Claude's call, so logs stay comparable).

### C. Turn memory (driver/controller.py)

New parameters (Claude's starting values; the tuner may change them later):

| Parameter | Start | Meaning |
|---|---|---|
| `turn_commit_wheel` | 15 | a turn counts as tight when \|wheel − 50\| is at least this |
| `turn_commit_drop` | 12 | a sudden change of the wanted wheel by more than this, back toward straight or the other way, starts the memory |
| `turn_commit_s` | 0.6 | longest time the memory lasts |
| `turn_commit_ramp` | 3 | wheel units per frame added toward full lock while in memory |
| `turn_commit_speed` | 20 | speed % cap while in memory |

- The memory starts only when the last command was a tight turn, the new wanted wheel is
  more than `turn_commit_drop` away from it toward straight or the other side, and the
  frame's confidence is not `BOTH_EDGES` (with both edges seen the new lane is believed:
  that is what makes S-bends work).
- It ends when the wanted wheel is back within `turn_commit_drop` of the held wheel for
  `recover_frames` frames in a row, when a frame has `BOTH_EDGES`, or after
  `turn_commit_s`. Then normal steering resumes (speed rises gradually as usual).
- A `LOST` lane during a tight turn also uses the turn memory first, then the existing
  memory mode.

### Speed in turns

Lower default turn speeds (Claude's call, from the spike): speed table
`[[0, 70], [0.02, 45], [0.06, 20]]`, `cap_one_edge` 15, `cap_dashes` 25. The tuner (simulator
part 3) is what will push them back up.

## Done when

- The closed-loop tests for `dark_mat`, `white_board` and `oval` pass (their `xfail` removed)
  and `wide_oval` still passes.
- `drive.py` on the four reference FPV videos: the share of `LOST` frames is not higher than
  in the README table and the share of `BOTH_EDGES` + `DASHES` not lower (a few percent of
  noise allowed, Claude's call: ±3 points).

## Left to the builder

- Exact smoothing of the edge direction, and how "toward straight or the other way" is
  computed.
- If A + C are not enough, small changes of the starting values above are allowed; the
  simulator's realism is never weakened to pass.

## Second round: the wrong lock after two tight corners

After A + C the car took single hairpins (the A0 oval) but left the dark mat and the white
board after two tight corners in a row. A per-frame comparison of the driver's lane with the
true center line (from the frames' own camera pose) showed several separate causes:

- **Road width drifted in turns.** A row cuts a tilted road longer than its width, and in a
  hairpin "both edges" in a row were often two unrelated lines. On the dark mat the width
  fell from 32 to 17 cm, so every one-edge center was 8 cm off.
- **False edge pairs.** One curved line crossing a row twice, or a line and the border of
  the sheet, were paired as the two edges of a road.
- **The far end of the scan jumped to other lines** (another piece of road, the far side of
  the hairpin), while the points near the car were right.
- **The outer edge of a hairpin was dropped**, because an edge line had to reach far
  *forward*, and in a hairpin it runs sideways. Then only the sheet border was left.
- **A short visible piece of an edge line was taken for a dash** when the side of the view
  cut it.
- **Rows cannot follow a road that runs sideways**, so the steering point stopped just
  before the turn.
- **The turn memory fired on single wild frames** and in ordinary turns (a wheel of 65 counted
  as "tight", which is a 44 cm radius).

An "oracle" driver (the same controller and delays, steering to the true center line) laps
every track with a 15-20 cm look-ahead, also when it may only use center points that it
could infer from edges in view. So the camera sees enough; the lane finder had to use it
better. Pure pursuit cuts tight turns in proportion to the look-ahead: with the oracle the
car swings ±2.4 cm off the center at 13 cm, ±3.5 cm at 15 cm and ±7 cm at 20 cm, against
about 6.5 cm of room on the white board.

### Changes

Lane finder (`driver/lane.py`):

- Width is measured across the road (row width × cos of the road's slant), only from rows
  where the two edges run parallel, and only when at least `min_center_points` such rows
  agree (any number before the width is known).
- Edge pairs that are not parallel (`pair_max_slope_diff`) are dropped; the edge seen in
  fewer rows goes, and the row falls back to its dash or the other edge.
- Walking out from the car, the center line is cut at the first sideways jump larger than
  `center_max_step_frac` × width; the near part is kept.
- An edge line may instead be at least `edge_min_span_frac` × width long in any direction.
- A blob touching the side of the camera's view is never a dash.
- Where the rows end before the steering point and the road already runs at a slant
  (`march_min_tilt`), the road is followed along its own direction: step by step, look for
  the edges and the dash on a line across the road, until the steering distance is reached.
- The steering point is at `steer_lookahead_cm` = 20 cm. The lane counts as found when it
  has center points within `near_window_cm` = 25 cm (as before), so the confidence shares
  on real videos stay comparable.
- When a jump of the lane is rejected, the previous curve is used together with the rows it
  was fitted on (it was evaluated outside its own data before).

Controller (`driver/controller.py`):

- `turn_commit_wheel` = 30 (a radius of about 20 cm), and the turn memory starts only after
  `recover_frames` tight commands in a row on the same side.
- A dashed center line in view ends (and prevents) the turn memory, like both edges.

Tried and dropped: a look-ahead that shrinks with speed (the view right in front of the car
is too thin for a 13-15 cm steering point), a line fit instead of a parabola for points that
bend tighter than half a road width (worse on the real mat video), and keeping the center
piece that best matches the previous frame instead of the nearest one (more `LOST` frames
on the real videos).

### Results

Simulator, 10 seeds per track (seed = drawing details, steering offset, noise), laps
completed in 60 s without leaving the track:

| Track | Before | After |
|---|---|---|
| `dark_mat` | 0/5 seeds (38% of a lap with seed 0) | 9/10 |
| `white_board` | 0/5 seeds (45% of a lap with seed 0) | 6/10 |
| `oval` | 3/5 | 10/10 |
| `wide_oval` | 5/5 | 10/10 |

The remaining white board failures are in the S of the right hairpin into the 13 cm left
hairpin, and at the lower left corner where the car looks past the edge of the sheet. Both
are at the limit of what pure pursuit with a 20 cm look-ahead allows (see the oracle numbers
above); the tuner and the measured camera height decide how much room there really is.

Reference videos: see the README table; `LOST` is not higher on any video and
`BOTH_EDGES` + `DASHES` is higher on all four (white board: 34% → 54%).
