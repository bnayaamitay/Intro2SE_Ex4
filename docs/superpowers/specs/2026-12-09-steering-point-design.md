# Steering point dot: design

## Intent

Show where the driver is looking: a dot at the point on the lane center it steers toward.
It helps to understand the driver's choices while watching a race or a recording.

## Goals

- A dot at the driver's steering point (`LaneEstimate.target_cm`, the pure-pursuit point
  at least `steer_lookahead_cm` ahead), drawn on the camera picture.
- It shows in the broadcast window and in the saved overlay videos (`drive.py`,
  simulator recordings), because both use `driver/overlay.draw_center`.
- No dot while the lane is lost (`target_cm` is None) or when the point falls outside the
  picture.

## Non-goals

- A dot for the speed look-ahead point, or a debug view of the curvature.
- Changing how the driver steers.

## Approaches

There is one sensible way. The steering point exists already, in BEV centimetres. It is
converted to picture pixels the same way the yellow center is (`BirdsEye.bev_to_image`,
then scaled to the frame size). Drawing it from the simulator's ground truth instead
would show where the road is, not where the driver is looking.

## Design

- `DriveResult` gets `target_image: Optional[Tuple[float, float]]`, the steering point in
  the input frame's pixels. It is None when the lane is lost or the point falls outside
  the frame.
- The cm to BEV pixel conversion uses the BEV's own mapping: column `w/2 + lateral * ppc`,
  and row `BirdsEye.forward_cm_to_row(forward)`.
- `draw_center` draws the dot after the yellow line: a red disc with a white ring. Its
  radius scales with the frame height, like the line width.
- The dot also goes into the overlay videos, so a recording shows what the driver aimed at.

## Tests

- On a frame where the lane is found, `target_image` lies within a few pixels of the
  drawn yellow center line.
- With the lane lost, `target_image` is None.
- `draw_center` changes pixels at `target_image` to the dot's colours, and draws nothing
  extra when it is None.
