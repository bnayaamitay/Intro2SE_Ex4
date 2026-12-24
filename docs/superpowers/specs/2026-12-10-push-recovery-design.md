# Recovery from large pushes: design

Issue #37 (follow-up to #32). Branch `37-push-recovery`.

## Intent

The user wants a driver that is "good and smart": one that handles surprises such as
a bump, a slide or a hand pushing the car, on its own, in the simulator and on the
real car. Since #32 the driver gets back on the road after a 40° push, but from about
60° it usually ends stuck.

A probe (2026-12-10, `SimParams(effects=False)`, seed 0, push 2 s into the race,
heading only) found two causes:

| Track | -40° | -60° | -75° | -90° | -120° | +40° | +60° | +90° |
|---|---|---|---|---|---|---|---|---|
| oval | back | stuck | stuck | stuck | stuck | stayed on | stuck | stuck |
| dark_mat | stayed on | back | stuck | stuck | back | stayed on | stayed on | stuck |

1. **It does not notice it is lost.** After the push the camera still sees one edge
   line, often from outside the road. The lane finder reports `ONE_EDGE`, and the driver
   follows it off the road. The rewind never starts (oval +60° and +90°: 0 rewind frames).
2. **The rewind is too short.** It replays the last `rewind_s` of commands. That brings
   the car back near where it left the road, but still turned by the push. When the
   history runs out the car stops and waits until the 5 s limit (oval -60° to -90°).

## Goals

- The driver notices a push even when it still sees a line.
- When the rewind is not enough, it keeps trying: it backs up with the wheel turned,
  then searches forward. Each step turns the car's nose toward the road.
- It recovers even when it cannot reverse (the real car without `--allow-reverse`).
- A push benchmark measures all of this in numbers, before and after.

## Non-goals

- Pushes that move the car sideways, or lift it to another place. Only the heading
  changes, as in the probe and the existing 40° test.
- Retuning the driver, and adding the new parameters to `params/search_space.json`.
  The tuner's score has no pushes in it, so it could not learn them. This is a later
  step, if wanted.
- Changes to how the race judges an exit, the penalty or the 5 s limit (#32).
- Using any sensor but the camera and the driver's own commands.

## Anti-goals

- **Normal laps must not get worse.** The closed-loop lap tests must still pass, and
  the race benchmark must not lose more than noise. A jolt detector that fires in
  hairpins would make the driver stop and back up in the middle of good laps.
- The car must never back up when reverse is not allowed (`can_reverse=False`).
- No knowledge from the simulator: the driver sees only frames and its own commands.

## Approaches (picked by the user: C; revision 2 adds A and B, see the end)

- **A. Close the two holes.** Detect the jolt; when the history is used up, back up a
  little more with the wheel turned. Small, but it does nothing on the real car
  without reverse.
- **B. Search forward.** When lost, drive slowly at full lock toward the road.
  It works without reverse, but on a small mat it can reach another part of the track,
  which does not count as being back.
- **C. Both, in steps (picked):** detect, rewind, back up more, then search forward.
  Without reverse it goes straight to the search. The push benchmark shows whether
  each step helps.
- A fourth idea, dropped: dead reckoning, keeping a map of where the road is relative to
  the car and updating it from the commands. A push is exactly what breaks that map,
  at the moment it is needed.

## Design

### 1. Noticing the push: the jolt (driver/lane.py, driver/controller.py)

The user picked a detector that also catches gradual pushes (2026-12-10). On the real
car a bump or a hand push takes about a third of a second (several frames), not one.

- **The lane's direction.** `LaneEstimate` gets `heading_deg: Optional[float]`: the
  angle of the lane center at the steering point relative to the car's forward
  direction, positive when it points right, both axes in cm so the angle is real.
  - It is taken from **this frame's own fit, before the smoothing and the jump filter**.
    Otherwise `curve_smoothing` would halve a turn and the jump filter would hide it for
    up to 3 frames.
  - It is None when no curve was fitted (LOST).
- **What the car's own commands explain.** For every frame, the controller adds up the
  turn its own last command caused:
  `own_yaw = v / WHEELBASE_CM * tan(steer) * dt`, with
  - `v = speed / 100 * MAX_SPEED_CM_S` (signed: backing up turns the other way);
  - `steer = (wheel - 50) / 50 * MAX_STEER_DEG`;
  - all from `core/car_specs.py`.
  - `MAX_SPEED_CM_S` (83) is not measured on the real car yet, so the margin below covers
    an error in it.
- **A jolt** is a turn the commands do not explain. Over the last `jolt_window_s`
  (default 0.3 s), compare the oldest frame in the window that has a heading with the
  newest one:
  - `unexplained = |(heading_now - heading_then) + own_yaw over the same frames|`;
  - a jolt when `unexplained > jolt_deg` (default 35°).
  - When the car turns right by θ, the lane's heading relative to the car drops by θ,
    so the two cancel in normal driving. A push turns the car without a command, and
    nothing cancels it.
- **LOST frames inside the window are bridged:** the comparison uses the oldest and the
  newest frames that have a heading, so "lane, lost, an edge line seen from outside"
  is still caught. A gap longer than the window is not bridged (no heading to compare).
- **Not during turn memory** (my call). In a hairpin the road after the turn comes
  into view at a very different angle; that is the case turn memory exists for, and
  it would otherwise look like a jolt.
- **Doubt.** After a jolt, the controller does not trust `ONE_EDGE`: such a frame
  counts as LOST. The doubt ends:
  - after `recover_frames` frames in a row at `DASHES` or better;
  - when the ladder ends (the "wait" step, see 3), so a car that sees only one edge is
    not stopped for good (my call);
  - on `forget_motion` (manual driving, put-back).

  There is no time limit. A false jolt on a one-edge stretch therefore runs the ladder;
  the lap tests and the race benchmark guard against that.
- `Controller.doubting` is a property, for the window and the tests.
- New `Params`: `jolt_deg = 35.0`, `jolt_window_s = 0.3`.

### 2. Which side the road is on

- `road_side` is +1 (right) or -1 (left). It is **decided once, when the ladder starts**
  (when memory ends), and held through rewind, back and search (my call: a heading
  read while swinging at full lock would flip it back and forth). It is:
  - the sign of `heading_deg` at the last frame before the ladder that had any lane,
    even a doubted one (an edge line seen from outside still points along the road);
  - if that heading is under 5° or missing, the sign of the last forward wheel
    (`wheel - 50`);
  - and if that is 50 too, +1.
- Turning the nose toward the road: forward with the wheel at `road_side` full lock,
  or in reverse with the wheel at the opposite lock. A car backing up with the wheel
  right swings its nose left.

### 3. The escalation (driver/controller.py)

The controller's lost path becomes a short ladder. Each step starts when the one
before it ends with the lane still lost. "Found" means `recover_frames` trusted
frames in a row (doubt applied).

| Step | Starts | Command | Ends |
|---|---|---|---|
| memory (today) | lane lost | last wheel, `lost_speed` | after `memory_timeout_s` |
| rewind (today) | memory ends, history not empty | history replayed backward | found, or history used up |
| back | rewind used up | `-rewind_speed`, wheel = full lock opposite to `road_side` | found, or after `back_s` (default 1.0 s) |
| search | back ends; or memory ends with `can_reverse=False` | `+search_speed` (default 15 %), wheel = full lock toward `road_side` | found, or after `search_s` (default 3.0 s) |
| wait | search ends | stop | any lane is seen again (doubt is dropped here) |

- On "found", as today: one stop command, then normal driving from speed 0, with the
  lane memory and turn memory reset.
- **One pass per loss** (my call). The ladder runs once. After wait, a new ladder can start
  only after a lane has been seen and lost again (today's `_rewind_spent` rule).
- **Only normal driving goes into the history** (my call). Memory, back and search
  commands are not stored, so a later rewind replays real driving, not a search.
- With `can_reverse=False`, the rewind and back steps are skipped: memory goes straight
  to search.
- "Full lock" is wheel 100 or 0 (Command clamps it).
- `Controller.rewinding` stays true during rewind and back. The new
  `Controller.searching` is true during search. The window can show these.
- New `Params`, with their defaults: `jolt_deg = 35.0`, `back_s = 1.0`,
  `search_speed = 15.0`, `search_s = 3.0`.

### 4. Can the car reverse? (driver/driver.py, sim, car session)

- `Controller(params, can_reverse=True)` and `Driver(params, camera=None, can_reverse=True)`.
- `Race` keeps the default True: the simulated car reverses.
- `CarSession` passes `can_reverse=allow_reverse`, from `simulate.py --car
  --allow-reverse`. Today the car session does not know the flag, only `CarLink` does,
  so it has to be passed in.
- `drive.py` (videos) keeps True: its commands drive nothing.

### 5. Pushing the car in the simulator (sim/race.py, sim/session.py)

- `Race.push(angle_deg)` turns the car's heading by the angle. The car's speed and
  position are kept, and the driver is not told.
- **The window (my call: small, and good for a demo):** the key `B` ("bump") pushes
  the car by a random angle, 40° to 120° to a random side, with the session's own RNG.
  The README's key table gets the line.

### 6. The push benchmark (new sim/pushes.py)

- **Scenarios:** 3 tracks (`oval`, `dark_mat`, `white_board`), 3 push times
  (2, 4, 6 s), and 8 angles (±40°, ±60°, ±90°, ±120°): 72 pushes.
  - `SimParams()` defaults (as the race benchmark), seed 0.
  - `mode="headless"`, so the 5 s limit ends the race as stuck.
- **One push** runs the race to the push time, pushes, and runs on for 8 s or until the
  race ends. It returns `PushResult(track, time_s, angle_deg, exits, stuck, back_s)`,
  where `back_s` is the time from the first exit until the exit ended, or None.
- **Recovered** = not stuck within the 8 s. A push that never leaves the road counts as
  recovered.
- **The report:**
  - `python -m sim.pushes [--params FILE] [--workers 4]` prints a markdown table of
    the recovered share per track and per angle, with the mean exits;
  - one total line: `recovered 51/72 (71 %), mean exits 0.9`.
  - At most 4 workers (the project's limit on parallel simulations).
- The **baseline** (today's driver) and the result go into the README, next to the
  race benchmark, with a line on how to rerun.

## Tests

### Lane heading (tests/test_lane*.py)

- A straight synthetic lane gives `heading_deg ≈ 0`.
- The same lane rotated 30° in the BEV gives about +30 (and -30 to the other side),
  within 3°.

### Controller (tests/test_controller.py, synthetic LaneEstimates)

- **Jolt:**
  - a heading change of 60° in one frame sets `doubting`, and a following `ONE_EDGE`
    frame is treated as lost;
  - 60° spread over 6 frames (0.3 s at 20 fps), with the wheel straight, also sets it;
  - 60° over 6 frames while the commands turn the car about the same amount (full lock
    at a speed that explains it) does not;
  - 10° does not;
  - 60° with LOST frames in the middle, inside the window, sets it;
  - nothing while turn memory is on.
- **`heading_deg` bypasses smoothing:** a lane rotated 40° in one frame reports about 40°
  at once, not the smoothed half.
- **Doubt:** `recover_frames` frames at `DASHES` end it; `ONE_EDGE` frames do not.
- **Ladder:** with the lane always lost, the command sequence is:
  memory, then rewind (negative speed, history wheels), then back (negative speed, the
  wheel at full lock opposite to `road_side`, for `back_s`), then search (+`search_speed`,
  full lock toward `road_side`, for `search_s`), then stop.
- **`can_reverse=False`:** the same lost sequence has no negative speed, and goes
  memory, then search, then stop.
- **Found during back or search:** one stop, then normal driving.
- **`road_side`:** from the last heading, then the last wheel, then +1. It is fixed when
  the ladder starts: a heading of the other sign seen during search does not flip the
  wheel.
- **Doubt and one-edge stretches:** after a jolt, a long ONE_EDGE stretch leads through
  the ladder to wait, and in wait a ONE_EDGE frame ends it (doubt dropped).
- **History:** back and search commands are not replayed by a later rewind.

### Closed loop (tests/sim, slow)

- The existing 40° test still passes.
- The oval at -60° and +60°, which are stuck today, get back on the road within
  5 s + 1 s (the 40° test's rule).
- The same oval push at -60° with `can_reverse=False` gets back within 5 s + 1 s, by
  the forward search alone. If the probe shows this is not reachable, the builder
  ledgers it and asserts what the search does reach.
- All closed-loop lap tests still pass, which guards the jolt detector against false
  alarms.

### Push benchmark (tests/sim/test_pushes.py)

- `push_scenarios()` has 72 entries with the tracks, times and angles above.
- One push on the oval at -60° runs and returns a `PushResult` with `stuck` set
  (small, slow-marked).
- The markdown table has a row per track and the total line.

### Window

- `B` pushes the car: its heading changes by 40° to 120°.

### Race benchmark

- Run the existing race benchmark before and after (4 workers), and ledger both. A loss
  larger than noise in score or exits is a regression to fix before the PR.

## The real car

- A trial on the real car is not part of this issue (the project's safety rule: no car
  commands without the user's approval). Like the reverse check, the user runs it later:
  push the car by hand on the mat, with and without `--allow-reverse`. The README's
  real-car steps get that line.

## Left to the builder

- How `heading_deg` is taken from this frame's fit (the slope at the steering row, or a
  chord over the nearest rows), as long as the heading tests pass.
- The sign conventions of `heading_deg` and `own_yaw`, as long as they cancel in normal
  driving (a unit test pins that).
- The exact `jolt_deg`, `jolt_window_s`, `back_s`, `search_speed` and `search_s`, if the probe and the
  benchmark show better values than these defaults. Every change is ledgered.
- Whether the push benchmark shares the race benchmark's worker pool code.

## Revision 2 (2026-12-10): after the first measurement

Sections 1-6 above are built (the lane heading, the jolt and the doubt, the ladder,
`can_reverse`, the `B` key and the push benchmark). Measured before any tuning, they did
not help:

| Push benchmark (72 pushes) | Recovered | Mean exits |
|---|---|---|
| Before this issue | 45/72 | 0.94 |
| Sections 1-6, defaults | 42/72 | 1.00 |
| Sections 1-6, jolt off | 45/72 (the same table, cell by cell) | 0.94 |

Why (traces and frames of the failed pushes):

- **The car follows a false line.** After a push the camera often sees no road, only the
  sheet and the floor. The lane finder takes the **border between the sheet and the
  floor** for a road edge (`ONE_EDGE`): on `white_board` the dark floor is one huge
  "line" blob and its border is followed; on `oval` the white-to-grey border leaves a
  thin fringe in the line mask, and the floor's tile seams add more. In the 27 failed
  pushes, 58 % of the frames off the road were `ONE_EDGE` and 36 % `LOST`.
- **The jolt does not see it.** It compares headings, and the border's heading has
  nothing to do with the push (on `oval` at -60°: 20° after, 26° before).
- **The ladder is too slow.** The race calls the car stuck after 5 s off the road.
  Memory (0.5 s), a rewind of up to 2 s of history replayed at 25 % (several seconds
  when the history was driven fast), back (1 s) and search (3 s) do not fit: the rewind
  ran in most failed pushes, back in 4, search in none.

The user picked both fixes below (fix A and fix B) (2026-12-10).

### Fix A: a road edge has the sheet on both sides (driver/lane.py)

A painted edge line is drawn on the sheet, so the sheet continues beyond it. The border
of the sheet, a floor seam seen from the sheet, or a huge blob of floor is not a road
edge. The lane finder drops such edge points (row by row), so a frame that only sees
the sheet's border becomes `LOST`, and the ladder runs instead of the car following
the border.

**The rule is chosen from data, not guessed.** First a probe labels the finder's edge
points with the simulator's ground truth, then the candidate rules are scored on it:

- **The ground truth probe** (new `sim/edge_truth.py`): it runs races (no push) on 16
  tracks (`oval`, `wide_oval`, `dark_mat`, `white_board`, `random:1-6`, `board:1-4`,
  `long:1-2`) and the 72 pushes, and for every edge point the finder picked it maps
  the point to the floor (through the bird's-eye view and the car's pose when the frame
  was taken, i.e. with the video delay) and labels it **true** if it lies within
  `2 cm` of a road edge line of the track (the centre line +/- the half width), else
  **false**.
- **Candidate rules**, each as one function on (the BEV, the line mask, the row, the
  side, the picked position):
  - **thickness:** the line under the point, measured across the line (the run width
    in the row times the cosine of the line's tilt), is at most `edge_max_line_cm`;
  - **far side:** in a strip from `1 cm` to `4 cm` beyond the line's outer side, at least
    half of the pixels that are in view are not in the line mask and are within
    `line_diff_threshold / 2` of the road's surface colour. When less than half the strip
    is in view, the point is kept (we cannot tell);
  - **both:** thickness and far side.
  - **learned thickness** (added after the first probe run, picked by the user on
    2026-12-10): no fixed rule met the bar (the best, both at 2.5 cm and 3 cm, dropped
    85 % of the false points but 25 % of the true ones; the `long:*` tracks are scaled up,
    so their lines are thicker). The finder learns the usual edge line thickness the way
    it learns the road width (a running value, updated in frames with both edges), and
    drops a point whose line is more than `k` times that thickness, alone or with the
    far-side check. `k` is picked on the probe like the other thresholds.
- **Choice, changed after the second probe run (the user, 2026-12-10):** no rule met
  the per-point bar either (learned x4: 0.9 % of true points dropped in laps, 37 % of
  false points dropped after pushes; learned x3: 2.0 % / 44 %; learned x2.5 with the far
  side at 5 cm: 6.6 % / 72 %). Dropping a few true points in a frame rarely loses the
  road, so the per-point bar is too strict a proxy. The rule is now picked **in closed
  loop**: the finder gets the check as a parameter, and three candidates (learned x4,
  learned x3, learned x2.5 with the far side at 5 cm) each run the race benchmark and the
  push benchmark. The winner is the candidate with the most pushes recovered among those
  without a race-benchmark regression; if none recovers more pushes than `"none"`
  (no check), fix A is dropped.
- **Choice:** the rule that drops the most false points while dropping at most 2 % of the
  true points (over all tracks, and on no track more than 5 %). Its thresholds are
  picked in the same run (a small grid). If no rule drops at least half of the false
  points, fix A is dropped: the probe's numbers go to the user, and the issue goes on with fix B
  only.
- **Guards:** the lane tests, the two real frames (`tests/test_real_frames.py`) and the
  race benchmark (the regression rule below). A real sheet may end close to its
  edge lines; the far-side strip is short (4 cm) for that reason, and the real-car
  trial (left to the user, as before) is where it is checked.

(The edge check was removed on 2026-12-23: it did not help, and no parameter file turned it on.)
New `Params` (defaults from the closed-loop choice): `edge_check` (`"none"`,
`"learned"` or `"learned_far"`), `edge_max_ratio` (k) and `edge_far_side_cm`.

### Fix B: a ladder that fits in the time (driver/controller.py)

- **The rewind is capped:** new `rewind_max_s` (default `1.0`). The rewind step ends
  after that long even with history left, and back starts.
- **No rewind after a push:** when the ladder starts while doubting, the rewind is skipped
  (back starts at once). The history was driven before the push turned the car, so
  replaying it does not lead back to the road.
- **The steps' times fit the race's limit:** `memory_timeout_s + rewind_max_s + back_s +
  search_s <= 5.0`. The defaults for `back_s` and `search_s` are retuned with the push
  benchmark (a small grid, at most 4 workers), keeping that sum.

### Order and measurement

1. The ground truth probe, and the choice of fix A's rule (or dropping it).
2. Fix A in the lane finder, if chosen.
3. Fix B in the controller.
4. Then the closed-loop tests, the push benchmark (with and without reverse), the race
   benchmark and the README, as planned before.

The success bar is unchanged: more pushes recovered than before this issue (45/72), and
no regression in the race benchmark (more than 0.05 in the mean score, or a group's exits
up by more than 0.2 per race). If the bar is not met, the numbers go to the user before
any PR.

### Left to the builder (revision 2)

- How the probe maps a BEV point to the floor (the bird's-eye calibration of the driver's
  camera and the car's pose, delayed by `video_delay_frames`).
- Where in the lane finder the rule runs (when an edge is picked in a row, before it is
  followed further), as long as a dropped point is treated as "no edge in this row".
- The grid of thresholds for fix A and of times for fix B, within at most 4 workers.
