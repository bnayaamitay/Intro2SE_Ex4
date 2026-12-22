# A path along the road, with a far point for the speed (#48)

## Why

The simple driver keeps its path as one curve, lateral = f(forward). It has one center point
for each distance ahead. The pink mat breaks that form in two places.

- **A U-turn.** The road comes back toward the car. At some distances ahead there are two
  centers (both legs of the U), or none. The curve cannot hold that. In the simulator
  (`real_mat`, U-turn at track s 125-155), the fitted path runs straight ahead onto the floor.
  The true center bends right and comes back.
- **A road across the view.** After a 90-degree corner, the edges run sideways. Today an
  edge point moves half a road width along its normal, toward the road's center. The point's
  tangent is only fixed to point forward, so a sideways edge has no known inner side. Its
  center estimates land about 6 cm in front of it or behind it, at random. The 3 cm outlier
  pass then drops the estimates past the corner, because the first fit leans on the straight.

What the frame-by-frame study of 2026-12-20 showed:

- In the simulator, the driver left the road at the first 90-degree corner. It never steered
  past wheel 63, and it held about 40 cm/s into the corner.
- One cause was the floor beside the mat, counted as a line. It was fixed in 831da00. After the
  fix, the car takes that corner at full lock and 7.5 %, and the first exit moved from 2.8 s
  to 5.6 s.
- On the real recordings of 2026-12-16 (`car_20261216_190015`, `_191245`, `_193011`), the
  driver sees a corner only once the path shrinks to 15-20 cm. It then steers hard and slows
  to 7-8 %. So it sees corners late, and it sets the speed only once it is already in the
  turn.

## Approaches

- **A. A path along the road (chosen).** The path is an ordered chain of center points from
  the car outward. It may bend 90 degrees or more, and even come back. It is built by walking
  along the road from the car, one step at a time.
- **B. Today's path plus a corner detector.** A sideways edge ahead means "corner, slow down,
  then turn hard toward it". It is a smaller change, but the path stays wrong in U-turns. It
  also adds a special rule for one case, which this driver was written to avoid.
- **C. Fit lateral = f(forward) in a turned frame.** The frame is turned toward the road's
  direction. It handles 90 degrees, but not 180.

## The design

### 1. The path is a chain

`Path` holds the center as points `xy` (N x 2, cm, car frame), 0.5 cm apart along the road,
near to far. With them it keeps `seen` (N), which marks the points that this frame's lines
support.

The path offers:
- `length`, the path's length along the road;
- `point_at(s)`, the point at distance s along the road;
- `heading_at(s)`;
- `curvature_at(s)`, from the heading change over a 2 cm window, + = bends right;
- `offset(xy)`, the signed distance of a point from the path, + = right of the path's
  direction, measured to the nearest path point.

`offset` replaces every use of `lateral(forward)`. The users are: the left/right/dash labels in
`points.py` (place across the road), the drawing in `driver.py`, the side chosen for the search
in recovery (`_road_side`), and `tools/steady_road.py`.

### 2. Build the path by walking along the road

The walk starts at the car. The first point is the carried path's nearest point, if there is
one. Otherwise it is the mean of the estimates in the nearest 3 cm, with the heading straight
ahead. Each step moves `step_cm` (1 cm) along the current heading, and does three things:

1. **Orient the lines near the predicted point.** The lines are the typed points of stage 1.
   The step takes those within `reach_cm` (3 cm) of the predicted point. It flips each
   tangent so that it points along the walk's heading. Now an edge's inner side is known, even
   for a sideways edge. LEFT moves half the road width to its right, RIGHT to its left, and
   DASH by the dash offset. This is today's estimate rule, with a tangent whose direction is
   now known.
2. **Take the center there.** It is the weighted mean of those estimates and of the carried
   points within `reach_cm`, weighted as today (a carried point by its age). A point farther
   than `outlier_cm` from the predicted point does not count. This replaces the outlier pass of
   the whole fit.
3. **Turn the heading toward it.** The turn in one step is limited to `step_cm / min_radius_cm`
   (min_radius_cm = 5: the mat's tightest center radius is about 6 cm). A wrong point can turn
   the walk only a little, and a road that really turns is followed within a few steps.

The walk stops in three cases: after `gap_cm` (4 cm, about one dash gap) without any estimate
or carried point; at the edge of the bird's-eye view; or after `max_length_cm` (60). Then the
chain is smoothed with a 3-point moving average, and resampled every 0.5 cm.

**Why a walk, and not a global fit:** the walk only looks near where it is, so a far leg of a
U-turn (about 18 cm from center to center on the mat) is never mixed in. `reach_cm` must stay
below half of that distance, so 3 cm is safe.

### 3. The memory

The memory keeps the chain's points, as today, and moves them with the car's commands
(`move_points`, unchanged). `store` keeps this frame's chain where it is `seen`. A carried
point within 1 cm of a seen point is replaced; the others stay, with their age.

### 4. The red point and the blue point

- **Red, the steering point.** It stays as today: the first path point at least
  `lookahead_cm` (12 cm) from the camera, and ahead of it, after the move by the camera delay.
  Pure pursuit and `steer_to_wheel` are unchanged.
- **Blue, the far point (new).** It is the path point `far_cm` (30 cm) along the road from the
  car. If the path is shorter, it is the path's end. It sets the speed.
  - **Curvature:** the speed comes from the highest curvature on the path between the car and
    the blue point, kept below `lateral_accel_cm_s2` as today. It replaces `preview_cm`, which
    counted forward distance, not distance along the road.
  - **A short path:** when the path ends before the blue point, the car must still take
    `reach_s` to get to the path's end (today's rule).

  Why 30 cm: at the 30 % cap (53 cm/s) the command lands about 0.18 s after its frame, which
  is 10 cm. The car has no brakes, so it needs the rest of the distance to coast down before
  the corner. This is a first value, to be tuned once the car's coast-down is measured on the
  tiles (with `tools/tile_odometry.py`).

The drawing shows both points on the yellow line: red as today, and blue (new) at the far
point. The two points also show in the debug view.

### 5. What stays

These stay unchanged:
- the line finding of stage 1 (`find_points`, with the floor fix), apart from the labels by
  place, which now use `offset`;
- the road width (`width.py`), steering, the recovery ladder, the car window and the
  simulator.

### Parameters

New:
- `step_cm` 1.0;
- `reach_cm` 3.0;
- `min_radius_cm` 5.0;
- `gap_cm` 4.0;
- `max_length_cm` 60;
- `far_cm` 30.

Gone: `curve_min_span_cm` and `preview_cm`.

The others keep their meaning: `outlier_cm` now applies per step, and the memory and control
parameters stay.

## Tests

- **A new helper:** `tests/synth.py` gets a road drawn along a center chain. `make_bev` takes
  lateral = f(forward), so it cannot draw a U-turn. The helper draws the edges and the dashes
  at plus and minus half the width along the chain's normals.
- **Path:** one test each, on a straight road, a 90-degree right corner, a 90-degree left
  corner, a U-turn, and a U-turn with its other leg in view. In each, the chain stays within
  1 cm of the true center for at least 20 cm of road. The other leg is never joined.
- **Orientation:** a sideways LEFT edge beyond a right corner gives estimates on the road's
  side, not behind the edge.
- **Memory:** carried points replaced where they are seen, and kept elsewhere.
- **Control:** the blue point lies `far_cm` along the road. On a road that turns 90 degrees
  25 cm ahead, the speed is already low while the corner itself is not yet near the car.
- **Existing tests:** the stage 1-4 tests move to the new path calls. Their meaning stays.

## How to judge it

1. **Simulator:** `python -m sim.run --track real_mat --driver simple`. It must get past both
   U-turns, with the first exit later than 5.6 s (today's value). Then `board:2000` and
   `board:2001` must not get worse.
2. **Real recordings, open loop:** the three recordings of 2026-12-16, at the corners. The
   speed must drop before the corner, not inside it. The path must follow the corner in the
   drawing (the user checks by eye).
3. **Real track:** the user drives at the 30 % cap.

## Risks

- **The walk can follow the wrong line**, for example the island's edge in a U-turn. Against
  that: the turn limit, `reach_cm` well below the gap between the legs, and the start from the
  carried path.
- **Jitter from frame to frame:** the walk can jump where a dash is missing. Against that:
  the carried points weigh in every step, and the 3-point smoothing.
- **Time per frame:** about 60 steps, each a small numpy query over about 1000 points. That
  should take under 2 ms. It is checked against the current fit's time in the tests' timing
  run.
