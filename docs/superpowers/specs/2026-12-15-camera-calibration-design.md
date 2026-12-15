# Camera calibration: the lens once, the mount at every start

## Why

The bird's-eye view comes from a fixed camera model: height 3 cm, focal length 305 px,
horizon at row 199, looking straight ahead from column 320, measured once with a ruler
(`core/car_specs.py`). Two things break it on the real car:

- **The mount.** The camera sits on a magnet and moves a few millimetres. One degree of
  pitch moves the horizon about 5 px, which is about 17 % distance error at 25 cm. One degree
  of yaw makes a straight road look shifted and turned, so the car leans to one side.
- **The lens.** It sees about 93 degrees across and bends straight lines near the frame's
  edges. The model has no distortion, so the road comes out curved in the top view.

Standing still on a straight road, the drawn road was curved and tilted. Fixing what the
driver sees comes before tuning how it drives.

## Goals

- Measure the lens once (focal length, centre, distortion) and use it in every run.
- At every start on the real car, measure the camera's pitch and yaw from the road itself,
  with one key, C, while the car stands centred and straight on a straight section.
- No extra time per frame.

**Non-goals:** camera height and roll are not calibrated; they stay as measured. Driving
behaviour is unchanged. Nothing is sent to the car by either tool.

**Anti-goals:** a calibration that silently makes things worse. A bad result must be
refused, keep the previous values, and say why.

## Approaches

Lens: (A, picked) a chessboard shown on the laptop screen, read through the car's stream,
OpenCV's `calibrateCamera`; standard and accurate, about 3 minutes of moving the car in front
of the screen. (B) the plumb-line method on the mat's straight lines: no setup, but the lines
do not reach the frame's corners where distortion is strongest. Rejected.

Mount: (A, picked) the vanishing point where the two edges and the dashes meet: its row
gives pitch, its column yaw, and the top view is then checked for a straight road 11-13 cm
wide. (B) search the pose that makes the top view straightest at 12 cm: could also fit the
height, but is slower and harder to check. Rejected for now.

## Design

### 1. Lens, once: `python -m tools.lens_calibration`

- Shows a chessboard full screen on the laptop (9 x 6 inner corners) and reads the camera
  through the same reader as the driver (`core.stream.open_stream`), read-only.
- The user holds the car so the camera sees the screen at several distances and angles,
  covering the frame's corners. A view is kept when the board is found
  (`findChessboardCorners`, refined with `cornerSubPix`), and differs enough from the views
  already kept (its centre or size). The window shows how many views, and which parts of the
  frame are covered.
- After 15 views (or on ENTER with at least 10), it runs `calibrateCamera` at 1280 x 720
  and prints the reprojection error. Below 1 px it writes `core/camera_lens.json`:
  `{"size": [1280, 720], "K": [[...]], "dist": [...], "rms_px": ..., "date": ...}`.
  The file is committed; the lens does not change with the magnet.
- No file: everything works as today (no distortion, f 305, centre 320 x 180).

### 2. One camera model for the top view

- A camera model: lens (K and distortion scaled to the 640 x 360 driver frame, or the
  current pinhole), height, pitch and yaw. It projects floor points (cm, car frame) to
  undistorted frame pixels and builds the existing `Calibration` (the A4 sheet's four image
  points) from that, so `BirdsEye`'s homography is unchanged.
- `BirdsEye` maps from the top view to the raw frame: homography to undistorted pixels, then
  the lens distortion to raw pixels, all folded into the remap tables it already builds.
  Same cost per frame.
- `bev_to_image` and `image_to_bev` (drawing on the frame) apply and remove the distortion,
  so the drawing lands on the raw picture.
- Defaults (no lens file, no C press): pitch from horizon 199, yaw 0; the top view is exactly
  as today.

### 3. The mount, every start: C in the car window

- C (car window only, any mode, the car at rest) collects 1 s of frames. In each, the
  simple driver's points (left edge, right edge, dashes) are mapped back to undistorted frame
  pixels; a straight line is fitted to each kind that spans enough of the frame; the
  lines' common point (least squares) is that frame's vanishing point. The median over the
  second is used.
- Pitch = atan((v - cy) / f), yaw = atan((u - cx) cos(pitch) / f).
- Refused, with the reason on screen, keeping the previous values: fewer than two kinds of
  line in most frames; the vanishing point moving more than 3 px over the second (the car or
  camera moving); pitch or yaw more than 3 degrees from the measured defaults; or the new top
  view's road width outside 9-15 cm or its two edges not parallel within 3 degrees.
- Accepted: both drivers' top views are rebuilt with the new pose; the window says
  "Calibrated: pitch +0.8, yaw -1.2 deg", and the recording's log notes it. Values are not
  kept between runs: each run starts from the defaults until C.

## Left to the builder

The chessboard's square size on screen, how "differs enough" is measured, where the C
logic lives (a small module the car session calls), and the exact text on screen.
