# Off-track recovery and penalty: design

## Intent

Today, leaving the road shows a banner in the broadcast window and a marshal puts the car
back on the road. In tuning and the benchmark, a race ends at the first exit. Two goals
follow from this:

- **Tuning should prefer a driver that recovers.** A driver that leaves the road and finds
  its way back is better than one that gets stuck.
- **The real car should get back by itself in a real race,** instead of someone lifting it
  back onto the track.

So the driver learns to recover by itself, and an exit costs points.

## Goals

- **Score:** laps driven in 60 s, minus **0.25 per exit** from the road. If the car is not
  back on the road within **5 s** of an exit, the race ends with the score it has.
- **Recovery by replaying backward.** The driver keeps its last commands. When it has lost
  the road, it replays them in reverse order with the speed reversed (same wheel), back to
  where it last saw the road, and then drives on.
- **Camera only.** The driver decides to recover only from what it sees and from its own
  commands. The simulator judges exits and never tells the driver. The same code then
  works on the real car.
- **Tunable recovery.** The recovery settings are driver parameters in the search space.
- **Window:** no automatic put-back on an exit. The window shows the exit and the penalty,
  and the car is put back only when the 5 s limit passes.
- **Real car:** reverse is off by default, behind a switch, until the car's response to
  reverse has been checked with the wheels in the air.

## Non-goals

- Avoiding exits in the first place (better turns): that is the tuner's job, and the
  penalty pushes it there.
- Reverse as a brake before turns (a separate open question in the README).
- Recovery that uses the track map, the simulator's ground truth, or anything else the
  real car does not have.

## Anti-goals

- **A driver that "knows" it is off the road** from simulator data. It would tune well and
  fail on the car.
- **A score that rewards cutting across the floor** to a later part of the track.
- **Reverse commands reaching the real car before the user enables them.**

## Approaches (recovery)

| | Approach | Trade-off |
|---|---|---|
| A | Reverse straight until the road is seen | Simplest. After an exit at an angle in a turn, it backs away from the road. |
| **B** | **Replay the last commands backward (chosen)** | Goes back along the path it came, to where it saw the road. It needs a short command history and two more parameters. |
| C | Reverse while steering toward where the road was last seen | Reacts to the scene, but with no road in view it is a guess, and it is the hardest to tune. |

**Why B:** with a car, reversing at the same wheel angle retraces the same arc. B
returns the car to a place where the driver knew where the road was. It uses only the
driver's own commands, so it is the same in the simulator and on the car.

## Penalty (decided with the user)

| | Penalty | Effect on tuning |
|---|---|---|
| A | Time only | A fast, careless driver that always recovers can win. |
| B | 0.25 laps per exit, plus the time lost | It prefers staying on the road, and still rewards recovering over getting stuck. |
| **C** | **B, plus the race ends after 5 s off the road (chosen)** | A stuck car cannot "recover" forever. It is the same as being lifted out. |

## Design

### What counts as an exit (simulator, unchanged)

- **Off the road:** a corner of the car's footprint is beyond the middle of an edge line.
  This is the current `Race._is_off_track`.
- **An exit:** the car goes off the road. The exit ends only when the car has been **back on
  the road for `back_on_road_s = 1.0` s in a row** (every corner on the road).
  - Touching the line again within that second is the same exit: no new penalty, and the
    5 s clock keeps running from the start of the exit.
  - A car riding the edge line pays once, and a car that touches the road for a moment
    every few seconds cannot escape the 5 s limit.
- **"Back" means near the place it left.** The car is located against the track only within
  `LOCATE_WINDOW_CM` of where it was, as today (`Track.locate` with a hint). A car that
  crosses the floor to another part of the track (the other leg of a hairpin, say) is not
  back. It stays in the same exit until the 5 s limit, so a shortcut never pays.
- Exits are counted with `Race.exits`. The time of the current exit is `Race.off_since`
  (None while there is no exit).

### The race (sim/race.py)

- **No put-back on an exit, in any mode.** The car keeps driving, and the driver may recover.
- **Progress counts only on the road.** While the car is off the road, the change in track
  position is ignored. When it comes back (near the exit point, see above), it compares
  the track position where it came back with the exit point, by the shortest signed arc:
  - if it came back **behind** the exit point, that distance is subtracted, so the car
    has to drive it again;
  - if it came back **ahead**, the gain is not counted.

  Laps keep counting from progress, as today: a lap is counted once, when progress first
  passes it.
- **The 5 s limit:**
  - `mode="headless"` (tuning, benchmark): the race ends, and `RaceResult.stuck = True`.
  - `mode="marshal"` (the window): the car is put back on the center line at the exit
    point, stopped, and the race goes on. The put-back counts no extra penalty, since
    the exit was already counted.
- **The score:** `RaceResult.score = progress_laps - OFF_TRACK_PENALTY_LAPS * exits`.
  It is not floored at 0, so fewer exits rank higher even in a bad race.
  - `RaceResult.off_track` and `off_track_time` are replaced by `exits`, `stuck` and
    `first_exit_time`.
  - `off_track_count` (frames off the road) is kept.
- **The settings:** `SimParams.off_track_penalty_laps = 0.25`,
  `SimParams.return_limit_s = 5.0` and `SimParams.back_on_road_s = 1.0`.

### Scoring in tuning and the benchmark

- `Summary` gets `exits`, `stuck` and `score`.
- The tuner maximises the mean `score`, which replaces mean `progress`.
- A candidate whose race raises an exception scores `CRASH_SCORE = -10.0` (today 0.0, which
  would now beat a real negative score).
- The benchmark tables get *Exits* (the mean per race) and *Stuck* (the share of races),
  and *Score* replaces *Mean laps*. *Lapped* stays.
- The texts that say "a race ends at the first off-track" are updated: in the benchmark,
  the tuning report and the README.
- Earlier results (`params/tuned*.json`, the benchmark tables in `params/` and in the
  README) were made with the old rule. The README says so next to the table. A new
  tuning and benchmark run is a separate, later step (about 3 hours with 4 workers), and
  the user decides when.

### The driver (driver/controller.py)

The controller gets a **rewind** state, next to the memory mode and the turn memory.

- **History:**
  - Every command the controller sends while not rewinding is kept, in a deque of the
    last `rewind_s` seconds of frames.
  - The deque length is `ceil(rewind_s * fps)`. The controller learns the frame rate from
    the times `t` it is given; with fewer than 2 times, it uses 25 fps.
  - A frame with speed 0 adds nothing to the history.
- **Start:** the lane has been lost for longer than `memory_timeout_s`, which is exactly
  where the memory mode stops the car today. If the history is not empty, the rewind
  starts. If it is empty, the car stops, as today.
- **While rewinding:**
  - Each frame takes the newest command from the history and sends `wheel` = its wheel
    and `speed = -rewind_speed`.
  - Each history entry covers `entry.speed / rewind_speed` frames. This matches the
    distance driven forward roughly (the car's speed lag is ignored), and a fraction is
    carried to the next entry.
  - The lane finder keeps running on every frame.
- **End:**
  - **The lane is found again:** `recover_frames` good frames in a row, so the rewind
    stops. The controller sends one stop command, then drives as usual: its speed ramps
    up from 0, and the lane memory and turn memory are reset.
  - **The history is used up and the lane is still lost:** the car stops and waits. A
    new rewind starts only after the lane has been seen again and lost again.
  - The part of the history that was not replayed is kept. The replayed part is gone.
- **New driver parameters:**
  - `rewind_s = 2.0` (seconds of history, search range 0.5-4);
  - `rewind_speed = 25.0` (% reverse speed, search range 10-30).

  Both go into `params/search_space.json`.
- **The command type:** `Command.speed` may now be negative, down to `-REVERSE_MAX_PCT = -30`
  in `core/controls.py`. Only the rewind sends a negative speed. The overlay text and the
  CSV show the signed value (`Speed: -25%`).

### The simulated car

- No change. `Car.step` already limits speed to `-reverse_max_pct .. 100` (30 %) and
  models the reverse.

### The real car (core/controls.py, core/car_link.py, simulate.py)

- `speed_to_byte(speed, max_byte=None, allow_reverse=False)`:
  - With `allow_reverse=False`, a negative speed sends the stop byte (`0x80`), as today.
  - With `allow_reverse=True`, a negative speed maps below `0x80`, down to `0x80 - (SPEED_MAX_BYTE - 0x80)`
    at -100 %.
- `CarLink(allow_reverse=False)` passes the flag on.
- `simulate.py --car --allow-reverse` turns it on, and prints a one-line warning that
  reverse has not been checked on this car.
- With reverse off, a rewind on the real car only stops it. The driver then waits, and
  someone lifts the car as today.
- **Unknown, for the wheels-in-the-air check:**
  - Many hobby speed controllers first brake, need a moment at neutral, and only then
    reverse. If this car's controller does, a short neutral step before reverse is added
    then, in `CarLink`.
  - Until then, the step-by-step replay assumes reverse starts at once.

### The window (sim/broadcast.py, sim/session.py)

- **While the car is off the road:** a red banner `OFF TRACK  -0.25` and a countdown of
  the seconds left before the put-back.
- **Chips:** a chip `Exits <n>` next to the lap chips, and the race-over banner shows the
  score.
- **Manual driving:** the user drives back, and the penalty and the 5 s put-back apply the
  same way.
- **The real car session** (`--car`): there is no track to judge, so there are no exits
  and no penalty. The driver's rewind works there too, if reverse is on.

### README and docs

- The scope line "Out of scope: reverse driving by the driver" becomes: the driver
  reverses only to recover from losing the road, and on the real car only with
  `--allow-reverse`.
- The simulator sections describe:
  - the exit, the penalty and the 5 s rule;
  - the recovery;
  - the new score in tuning and the benchmark.

## Tests

### Race

- **One exit:** a car driven off the road and back counts one exit. Its score is
  progress − 0.25.
- **Edge riding:** crossing the line several times within 1 s counts one exit. The 5 s
  clock does not reset for a return shorter than 1 s.
- **The 5 s limit, headless:** a car left off the road ends the race after 5 s, with
  `stuck`.
- **The 5 s limit, marshal:** the car is put back and the race goes on.
- **Progress off the road:** returning ahead of the exit point adds no progress, and
  returning behind it subtracts the distance.
- **A shortcut:** a car that crosses the floor to another part of the track is not back.
  In headless mode the race ends as `stuck` after 5 s.
- **Reversing over the start line** does not count a lap twice.

### Controller

- After the lane is lost past `memory_timeout_s`, the commands are the history in reverse
  order, with speed `-rewind_speed` and the recorded wheels.
- `recover_frames` good frames end the rewind, with one stop command, and then normal
  driving ramps up from 0.
- When the history is used up, the car stops.
- With an empty history, it stops as today.

### End to end (simulator)

- **A forced exit:** a race where the driver is made to leave the road, by a scripted bad
  command for a few frames on a straight. The driver gets back on the road within 5 s by
  itself, and the race goes on with one exit.

### Real car link

- Without `allow_reverse`, a negative speed sends `0x80`.
- With it, the speed maps below `0x80`.
- `--allow-reverse` is accepted only with `--car`.

### Scoring

- `Summary.score` and the tuner use the new score.
- The benchmark table has the new columns.

## Left to the builder

- **The exact look of the banner, the countdown and the chip,** using the window's
  palette.
- **How the end-to-end test forces an exit,** as long as the driver itself is not told
  anything.
