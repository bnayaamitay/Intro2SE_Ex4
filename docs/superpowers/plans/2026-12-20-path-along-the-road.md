# Plan: a path along the road, with a far point (#48)

Design: `docs/superpowers/specs/2026-12-20-path-along-the-road-design.md`.
Branch `48-simple-driver`. Each task is test first: the test fails, then the code, then the
related tests pass, then a commit (`feat:` / `fix:` ... `(#48)`). Run only the related tests per
task. Run the full suite once, at the end, in the background.

## Task 1: a road drawn along a center chain (tests/synth.py)

- `make_bev_chain(params, center_xy, width_cm, line_cm, dash_len_cm, dash_gap_cm, outside)`.
  - It draws both edges at plus and minus half the width along the chain's normals, and the
    dashes on the chain.
  - Helpers build the chains: `straight_chain`, `corner_chain(radius, angle_deg, side, start_cm)`
    (a straight, then an arc, then a straight) and a U-turn (angle 180).
- Test: on a straight chain, `find_points` gives LEFT, RIGHT and DASH at -6, +6 and 0, as with
  `make_bev`.

## Task 2: the chain path (driver/simple/path.py)

- `Path(xy, seen)` replaces the polynomial `Path`. It offers:
  - `length`, `point_at(s)`, `heading_at(s)` and `curvature_at(s)`;
  - `max_abs_curvature(s0, s1)`;
  - `offset(xy)`: signed, + = right of the path's direction;
  - `samples()`: its points;
  - `seen_any`: in place of `seen0 is not None`.
- `Path.from_points(xy, seen)` resamples every 0.5 cm along the chain.
- Tests: on a straight, a circle of R 10 (curvature 0.1 within 15 %) and a U-turn, `offset`
  gives the sign of the side, and `point_at` gives the arc length.

## Task 3: the walk (driver/simple/path.py: `walk_path`)

- `walk_path(points, carried_xy, carried_w, sp, start=None) -> Optional[Path]`. It follows
  section 2 of the design:
  - start, step, reach, orientation of the tangents along the heading, estimates inside the
    step;
  - per-step outlier, turn limit, stops (gap, end of view, max length);
  - 3-point smoothing.
- `center_estimates` takes oriented tangents, through a helper used by the walk.
- Tests, with Task 1 roads and `find_points`:
  - straight;
  - 90 degrees right and left;
  - a U-turn;
  - a U-turn with the other leg in view (it is never joined);
  - a sideways LEFT edge beyond a right corner (estimates on the road's side);
  - carried points alone make a path;
  - nothing gives None.

## Task 4: labels by place along the chain (driver/simple/points.py)

- `_across`, `_guide_slope`, `_near_end_offset` and the dash keep use `guide.offset` and
  `heading_at` in place of `lateral` and `coeffs`.
- The existing point tests move to a chain guide. Their meaning stays.

## Task 5: memory (driver/simple/memory.py)

- `store(path)`: a carried point within 1 cm of a seen path point is replaced by the new
  points. The others keep their age.
- `guide()`: `walk_path` on the carried points alone.
- The memory tests move to the chain path.

## Task 6: control with the blue point (driver/simple/control.py, params.py)

- `far_point(path, far_cm)`: the point `far_cm` along the road, or the path's end.
- `speed_pct(path, sp, arc_kappa)`: the curvature from the start of the path to `far_cm`. The
  reach rule uses the path's length.
- Params: add `step_cm`, `reach_cm`, `min_radius_cm`, `gap_cm`, `max_length_cm` and `far_cm`.
  Drop `curve_min_span_cm` and `preview_cm`.
- Test: a 90-degree corner 25 cm ahead along the road already gives a low speed.
- The control tests move to the chain path.

## Task 7: the driver and the drawing (driver/simple/driver.py, driver/driver.py, driver/overlay.py)

- `step` uses `walk_path` (points, carried) in place of the estimates plus `fit_path`.
- `_confidence` uses `offset` of the estimates.
- `_views`: the borders along the chain's normals.
- `_road_side`: the side comes from the path's end point.
- `DriveResult.far_image` (new, optional): the blue point in the frame. `draw_center` draws it
  as a blue dot in a white ring.
- Tests:
  - the driver on a corner chain steers the right way;
  - the drawing shows the blue dot;
  - the existing driver tests pass.

## Task 8: tools

- `tools/steady_road.py`: the error measure uses `offset` of the true center.
- Check that `replay_stats` and `drive.py` still run.

## Task 9: judge

- Sim: `python -m sim.run --track real_mat --driver simple`, then `board:2000` and `board:2001`.
  Compare with today: real_mat first exit 5.6 s, 0.41 lap.
- The three real recordings: at the corners, the speed drops before the corner. The user looks
  at the drawing.
- The full suite, in the background.
- A fresh final review (Opus) of the whole change.
- Report to the user. Ask before any push.
