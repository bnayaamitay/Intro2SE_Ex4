# Classic driver: a far point, and the outside line taken early (#50)

## Why

On the real mat (recordings `car_20261222_112348` and `113050`, 2026-12-22) the classic driver
passes more of the track than the simple one, but it moves to the outside of the lane only just
before a turn. Before a right full lock the wheel sits at the outward clamp (35) for about 2 s,
and before a left corner it does not move out at all. The move out comes from
`corner_out_right_cm`, which acts only on a right corner's line across, and only once that line is
within `corner_out_from_cm` (25 cm).

The car's full lock is tight: about 15.5 cm radius to the left and 11 cm to the right, on a road
about 12.4 cm wide. Every centimetre the car gains toward the outer edge before a turn widens the
arc it can drive.

## What changes

1. **A far point on the center line.** The lane finder walks its center line (`center_bev`, in cm)
   from the near end, and stops `far_point_cm` (30 cm) along it, or at the line's end if the line
   is shorter. `LaneEstimate` gains two fields:
   - `far_point_cm`: that point, (lateral, forward) in cm;
   - `far_side_cm`: how far that point lies to the side of the line's near direction, + = right.
     The near direction is the chord from the line's first point to the point `far_dir_cm` (8 cm)
     along it.

   The overlay draws the far point as the blue dot, the same dot the simple driver draws.
2. **A turn ahead.** A turn is ahead when the far point lies far enough to one side
   (`|far_side_cm| >= far_bend_min_cm`), or when a corner's line across is within `far_point_cm`
   and its side was seen lately (the same side rule as the corner turn). A line across counts as
   full strength. A bend counts as a ramp from `far_bend_min_cm` to `far_bend_full_cm`.
3. **The outside line, early.** While a turn is ahead, the steering point moves toward the outer
   side by up to the room the road leaves: `(road_width - car_width)/2 - wide_margin_cm`, the
   room the wide line already uses. The shift grows and shrinks at the wide line's rates
   (`wide_step_cm`, `wide_return_cm`), so the steering point never jumps. While the car moves out,
   the wheel stays within `far_out_wheel` (15) of straight on the outer side, so the move is
   gentle, not a swerve. Steering out does not count as a "tight" frame for the turn memory.
4. **The turn itself does not change.** The full-lock corner turn starts at the same
   distances. As before, any frame that is not normal driving (the corner turn, the turn memory,
   a loss, the ladder) sets the shift back to zero, so a shift from before a turn never carries
   past it.

It is a switch, `far_point` (off by default). The real-car set `params/classic_new_scale.json`
turns it on and drops `corner_out_right_cm`, which the switch replaces. The far point and the
blue dot are computed whether the switch is on or off.

## Relation to the wide line

The wide line (`wide_line`, off) takes the bend from the fitted curvature near the steering
point. On the real mat that curvature is noisy, and a 90 degree corner shows up as a line across,
not as a curvature. The far point looks farther ahead along the line, and it also takes the line
across. Both switches share the shift state and its rates. When both are on, the larger
shift wins.

## Tests

- Lane finder: on a synthetic road that turns, the far point lies on the turn's side, and
  `far_side_cm` has the turn's sign; on a straight road, `far_side_cm` is about 0; on a short
  line, the far point is the line's end.
- Controller (made-up lanes, as in `tests/test_wide_line.py`):
  - with no bend and no corner, no shift;
  - a bend or a line across shifts the steering point to the outer side, up to the room, at
    the step rate;
  - a left turn shifts right, and a right turn shifts left;
  - the outward wheel stays within `far_out_wheel`;
  - the corner turn sets the shift back to zero;
  - with the switch off, nothing changes.
- Overlay: the classic driver's `DriveResult.far_image` is set when the lane is seen.

## Checks before the real car

- A short replay of `car_20261222_112348` with its commands: the move out should start where the
  far point first sees the turn, before both left and right turns.
- One 60 s `real_mat` race with the classic set, switch on and off.
- Then the user drives it on the real mat.
