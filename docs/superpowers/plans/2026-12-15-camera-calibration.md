# Camera Calibration Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Measure the car camera's lens once (a chessboard on the laptop screen) and its pitch and yaw at every start (C on a straight road), and use both in the bird's-eye view at no extra cost per frame.

**Architecture:** A `Lens` (K, distortion) lives in `core/lens.py` and a JSON file. The car's `Calibration` (the A4 sheet's four image points) is built from a small camera model (horizon row, yaw, lens) in `driver/camera.py`, so `BirdsEye`'s homography stays as it is; `BirdsEye` adds the lens distortion to its remap tables and to its point mappings. Mount calibration (`driver/mount.py`) turns the simple driver's typed points into a vanishing point and a new horizon row and yaw.

**Tech Stack:** Python, NumPy, OpenCV (`findChessboardCorners`, `calibrateCamera`, `projectPoints`, `undistortPoints`), pygame window (existing).

**Spec:** `docs/superpowers/specs/2026-12-15-camera-calibration-design.md`

## Global Constraints

- Nothing in either tool sends anything to the car; the lens tool only reads the stream (`core.stream.open_stream`).
- No lens file and no C press: the bird's-eye view is exactly as today (horizon 199, column 320, f 305, h 3 cm).
- The simulator and its tests keep today's pinhole calibration; only the real-car session loads the lens.
- Refusal limits: pitch or yaw more than 3 degrees from the defaults; the vanishing point moving more than 3 px over the second; fewer than two kinds of line; road width outside 9-15 cm; edges not parallel within 3 degrees.
- Lens accepted only with reprojection error below 1 px; at least 10 views (15 to finish on its own).
- Repo docs: minimal references to the course.

## Ruling made while planning

The spec words pitch as `atan((v - cy) / f)`. Today's model treats pitch as a shift of the horizon row (`v = horizon + f h / Z`). The plan keeps that model so the defaults stay exact: C sets the **horizon row** to the vanishing point's row; the pitch is only *reported* as `atan((horizon - cy) / f)`, and the 3-degree limit becomes `|horizon - 199| <= f tan 3°`. Yaw is a true rotation of floor points (below). Cost if wrong: for large pitch the shift model drifts from a real rotation; at ±3° the difference is under 0.5 px.

## Review Focus

1. Floor points far outside the lens's measured field (beyond the frame's corners): the distortion polynomial folds back and maps them into the frame. Expected: such bird's-eye pixels are invalid, not ghost copies. Test in Task 3.
2. A lens file measured at 1280 x 720 used on 640 x 360 frames: K must scale by 0.5, distortion not. Test in Task 1.
3. C pressed while the car is moving, or with no road seen: refused with a reason, previous values kept, the car not commanded. Test in Task 5.
4. C pressed with the classic driver: says it needs the simple driver; nothing changes. Test in Task 5.
5. A damaged or missing lens file: the car still runs on the pinhole model and says so once. Test in Task 4.

---

### Task 1: The lens: K and distortion, saved and loaded

**Files:**
- Create: `core/lens.py`
- Test: `tests/test_lens.py`

**Interfaces:**
- Produces: `LENS_PATH = Path(__file__).with_name("camera_lens.json")`; `@dataclass(frozen=True) class Lens: size: Tuple[int, int]; K: np.ndarray (3x3); dist: np.ndarray (5,); rms_px: float`; `Lens.scaled(w: int, h: int) -> Lens`; `Lens.distort(px: np.ndarray) -> np.ndarray` ((N,2) undistorted pixels -> raw pixels, same K); `Lens.undistort(px) -> np.ndarray` (inverse, `cv2.undistortPoints(..., P=K)`); `Lens.max_radius` (property: largest normalized radius of the frame's border, undistorted: beyond it the polynomial is not trusted); `save_lens(lens, path=LENS_PATH)`, `load_lens(path=LENS_PATH) -> Optional[Lens]` (None when missing; ValueError naming the file when damaged).

- [ ] **Step 1: Write the failing tests**

```python
def test_distort_and_undistort_are_inverse():   # K f=600 c=(640,360), dist (-0.3, 0.1, 0, 0, 0), points on a 9x5 grid inside the frame
    assert np.allclose(lens.undistort(lens.distort(px)), px, atol=0.05)
def test_barrel_distortion_pulls_corners_in():  # k1 < 0: a corner point moves toward the centre
def test_scaled_halves_K_and_keeps_dist():      # Lens 1280x720 -> scaled(640, 360): K[:2] halved, dist equal, size (640, 360)
def test_save_and_load_round_trip(tmp_path):
def test_missing_file_is_none(tmp_path):
def test_damaged_file_names_it(tmp_path):       # pytest.raises(ValueError, match="camera_lens")
def test_no_distortion_max_radius_is_the_corner():  # dist zeros: max_radius == hypot(cx, cy) / f
```

- [ ] **Step 2:** Run `python -m pytest tests/test_lens.py -q`. Expected: FAIL (no module `core.lens`).
- [ ] **Step 3:** Implement `core/lens.py`. `distort`: normalize with K, `cv2.projectPoints` of `(x, y, 1)` with zero rvec/tvec, K, dist. `max_radius`: undistort 40 points around the frame border, normalize, take the max radius.
- [ ] **Step 4:** Run the same command. Expected: 7 passed.
- [ ] **Step 5:** Commit `feat: the camera lens (K and distortion), saved and loaded (#48)`.

### Task 2: `python -m tools.lens_calibration`

**Files:**
- Create: `tools/lens_calibration.py`
- Test: `tests/test_lens_calibration.py`

**Interfaces:**
- Consumes: `Lens`, `save_lens` (Task 1); `core.stream.open_stream`, `core.car_link.CarCamera`, `RTSP_URL` (as `tools/camera_latency.py` uses them).
- Produces: `PATTERN = (9, 6)`; `chessboard_image(w: int, h: int, pattern=PATTERN) -> np.ndarray` (uint8 gray, white margin of one square); `class ViewPicker(size: Tuple[int,int])` with `add(corners: np.ndarray) -> bool` and `views: List[np.ndarray]`, `covered: np.ndarray` (bool 3x4 grid of the frame the kept boards touched); `calibrate(views, size, pattern=PATTERN) -> Lens`.

- [ ] **Step 1: Write the failing tests**

```python
def test_the_board_is_found_in_its_own_image():   # findChessboardCorners(chessboard_image(1280, 720)) finds 54 corners
def test_a_view_like_a_kept_one_is_not_kept():     # same corners shifted 5 px: add -> False; shifted 20 % of the width: True
def test_a_view_of_another_size_is_kept():         # same centre, scaled 1.3x around it: True
def test_coverage_marks_the_cells_touched():
def test_calibrate_recovers_a_known_lens():
    # 15 poses of the 9x6 board (projectPoints with f=600, c=(640,360), dist (-0.3,0.1,0,0,0)),
    # tilted up to 30 degrees and spread over the frame -> calibrate: f within 1 %, k1 within 0.03, rms < 0.5
```

- [ ] **Step 2:** Run `python -m pytest tests/test_lens_calibration.py -q`. Expected: FAIL (no module).
- [ ] **Step 3:** Implement. A view is kept when its centre is at least 10 % of the frame width from every kept view's centre, or its size (corner spread) differs by at least 20 % from every kept view's at a similar centre. `calibrate` uses `cv2.calibrateCamera` with the 5-coefficient model. `main()`: like `tools/camera_latency.py` (argparse `--reader`, `--out`), a full-screen OpenCV window showing the chessboard, with a small corner text "views 7/15, ENTER to finish (10+), ESC to quit" and the coverage grid; a camera preview is not needed. Finishes after 15 views or ENTER with at least 10; prints `rms 0.42 px, f 612.3 px, k1 -0.31`; saves only when rms < 1 px, else prints why and saves nothing. Docstring: how to hold the car (screen at 15-40 cm, tilt it, reach the frame's corners).
- [ ] **Step 4:** Run the same command. Expected: 5 passed.
- [ ] **Step 5:** Commit `feat: a tool that measures the camera lens from a chessboard on the screen (#48)`.

After this task, tell the user the tool is ready and give the command:
`python -m tools.lens_calibration` (on the car's WiFi).

### Task 3: A camera model and the lens in the bird's-eye view

**Files:**
- Create: `driver/camera.py`
- Modify: `driver/params.py` (`Calibration` gains `lens: Optional[Lens] = None`), `driver/birdseye.py`
- Test: `tests/test_camera_model.py`, `tests/test_birdseye.py` (add)

**Interfaces:**
- Consumes: `Lens` (Task 1).
- Produces: `@dataclass(frozen=True) class Mount: horizon_row: float = car_specs.HORIZON_ROW; yaw_deg: float = 0.0` (+ = camera turned right); `floor_to_pixel(x_cm, z_cm, mount, f_px, cx, h_cm) -> (u, v)` (undistorted 640x360 pixels: rotate the floor point by yaw, then `u = cx + f X/Z`, `v = horizon + f h/Z`); `car_calibration(mount=Mount(), lens: Optional[Lens]=None, h_cm=car_specs.CAMERA_HEIGHT_CM, near_cm=20.0) -> Calibration` (f, cx from `lens.scaled(640, 360)` when given, else `FOCAL_PX`, 320; the lens kept in `Calibration.lens`, scaled); `pitch_deg(mount, lens=None) -> float` (`atan((horizon - cy) / f)`, for display); `BirdsEye.bev_to_pinhole(points) -> np.ndarray` (homography only: undistorted pixels).

- [ ] **Step 1: Write the failing tests**

```python
def test_default_mount_without_lens_is_todays_calibration():
    assert car_calibration().image_points == pytest.approx(Params().calibration("car").image_points, abs=0.05)
def test_yaw_right_moves_the_road_to_the_left():   # yaw +2: the point (0, 1000 cm) at u = 320 - 305 tan 2deg (within 0.5 px)
def test_horizon_moves_far_points_down():           # horizon 205: v of (0, 1000) is ~205
# tests/test_birdseye.py
def test_no_lens_maps_are_unchanged():               # BirdsEye(P, car_calibration()) maps equal today's within 1e-3
def test_with_a_lens_a_floor_point_lands_on_its_distorted_pixel():
    # lens f=305*2, c=(640,360), dist (-0.3,0.1,0,0,0); bev_to_image(p) == lens.scaled(640,360).distort(bev_to_pinhole(p))
def test_image_to_bev_undoes_bev_to_image_with_a_lens():
def test_floor_beyond_the_lens_field_is_invalid():  # a bev pixel whose normalized radius > lens.max_radius: valid False
def test_the_warp_costs_the_same_with_a_lens():     # warp time with a lens <= 1.3x without (100 warps)
```

- [ ] **Step 2:** Run `python -m pytest tests/test_camera_model.py tests/test_birdseye.py -q`. Expected: the new tests FAIL.
- [ ] **Step 3:** Implement `driver/camera.py`; in `BirdsEye._build_maps`, when `calibration.lens` is set, mark pixels beyond `max_radius` invalid and pass the rest through `lens.distort` before storing the maps; `bev_to_image` = homography then distort; `image_to_bev` = undistort then homography. Keep `driver.params._estimated_calibration` for the reference-video cameras.
- [ ] **Step 4:** Run the same command, then `python -m pytest tests/simple tests/test_overlay.py -q`. Expected: all pass.
- [ ] **Step 5:** Commit `feat: a camera model with yaw and the lens, folded into the bird's-eye maps (#48)`.

### Task 4: The car session uses the lens; drivers can take a new calibration

**Files:**
- Modify: `sim/car_session.py`, `driver/driver.py`, `driver/simple/driver.py`
- Test: `tests/sim/test_car_session.py`, `tests/simple/test_simple_driver.py`

**Interfaces:**
- Consumes: `car_calibration`, `Mount`, `load_lens`.
- Produces: `set_calibration(calibration: Calibration) -> None` on both drivers (rebuilds `birdseye` and whatever holds its sizes: the classic driver's `lane_finder`); `CarSession(..., lens: Optional[Lens] = <loaded>)`, `CarSession.mount: Mount`, `CarSession.notice: Optional[str]` (a line the window shows for 4 s; `notice_until`).

- [ ] **Step 1: Write the failing tests**

```python
def test_the_car_session_builds_the_car_calibration_with_the_lens():   # session.driver.birdseye has the lens
def test_without_a_lens_file_the_session_says_so_once():               # lens file missing -> notice "No lens file: ...", drives as today
def test_a_damaged_lens_file_is_reported_and_ignored():
def test_set_calibration_moves_where_the_road_is_seen():               # simple driver: horizon 199 -> 209, same frame: the road's points come out nearer
```

- [ ] **Step 2:** Run `python -m pytest tests/sim/test_car_session.py tests/simple/test_simple_driver.py -q`. Expected: new tests FAIL.
- [ ] **Step 3:** Implement. The session copies `self.params` with `calibrations["car"] = car_calibration(self.mount, lens)` and calls `driver.set_calibration` after `_reset`; `simulate.py --car` loads the lens with `load_lens()` and passes it (a damaged file becomes `notice`). The window draws `session.notice` with `_banner` when set (`sim/broadcast.py`, guarded by `getattr`).
- [ ] **Step 4:** Run the same command. Expected: all pass.
- [ ] **Step 5:** Commit `feat: the real-car session drives on the measured lens (#48)`.

### Task 5: C: the mount from the road's vanishing point

**Files:**
- Create: `driver/mount.py`
- Modify: `sim/session.py` (`Action.CALIBRATE`), `sim/broadcast.py` (`K_c`), `sim/car_session.py`, `driver/simple/driver.py` (keeps `last_points: Points`)
- Test: `tests/test_mount.py`, `tests/sim/test_car_session.py`

**Interfaces:**
- Consumes: `Mount`, `car_calibration`, `pitch_deg`, `BirdsEye.bev_to_pinhole`, `image_to_bev`, `Points` (LEFT/RIGHT/DASH), `set_calibration`.
- Produces: `vanishing_point(lines: Sequence[np.ndarray]) -> Optional[Tuple[float, float]]` (each (N,2) undistorted pixels; a line counts when it spans at least 40 px in rows; needs two; least-squares common point); `@dataclass class MountResult: ok: bool; mount: Mount; reason: str`; `class MountCalibration(birdseye, mount, lens, f, cx, seconds=1.0)` with `add(points: Points, t: float)`, `done(t) -> bool`, `result() -> MountResult`.

- [ ] **Step 1: Write the failing tests** (synthetic frames from `tests.synth` rendered with a known mount, driven by `SimpleDriver`)

```python
def test_lines_through_one_point_give_that_point():
def test_one_line_is_not_enough():
def test_a_straight_road_seen_with_a_lower_horizon_is_measured():    # rendered with horizon 206: result.mount.horizon_row within 1 px of 206
def test_a_yawed_camera_is_measured():                               # rendered with yaw +2: yaw within 0.3 deg
def test_a_mount_beyond_3_degrees_is_refused():                       # horizon 199 + 305 tan 4deg: ok False, reason mentions "3"
def test_a_moving_vanishing_point_is_refused():                       # half the frames at horizon 199, half at 207
def test_no_road_is_refused():
def test_a_road_too_wide_after_calibration_is_refused():              # road 20 cm wide: ok False
# tests/sim/test_car_session.py
def test_c_calibrates_and_rebuilds_the_drivers_view():                # fake camera with a horizon-206 frame; handle(CALIBRATE), tick 1.1 s -> notice "Calibrated: pitch ..."
def test_c_with_the_classic_driver_says_it_needs_the_simple_one():
def test_c_while_driving_is_refused_and_does_not_move_the_car():      # mode auto: notice, wanted unchanged by the calibration
```

- [ ] **Step 2:** Run `python -m pytest tests/test_mount.py tests/sim/test_car_session.py -q`. Expected: new tests FAIL.
- [ ] **Step 3:** Implement. Per frame: each kind's points (cm) -> bev px (`cm_to_bev`) -> `bev_to_pinhole` (undistorted pixels of the *current* calibration, which the points came from) -> `vanishing_point`. Over the second: at least two kinds in more than half the frames; 80 % of the vanishing points within 3 px of their median; horizon = median row, yaw = `atan((cx - u) / f)` (degrees); limits from Global Constraints. The width check rebuilds a `BirdsEye` with the new calibration, maps the last frame's edge points (pinhole pixels -> `image_to_bev` without distortion) to cm, fits each edge `lateral = a + b forward`, and needs |angle difference| <= 3 deg and the distance at 15 cm in 9-15 cm (with one edge and dashes: twice the edge-to-dash distance). The session accepts C only in manual mode with `wanted.speed == 0`; while calibrating it keeps the car stopped; on success: `self.mount = result.mount`, `set_calibration`, notice `Calibrated: pitch +0.8, yaw -1.2 deg`; on refusal: notice `Not calibrated: <reason>`. Both are also printed to the terminal, with the time, as the run's log (the spec's "the recording's log notes it"; the CSV's columns stay as they are). Restart keeps the mount; a new run starts from the defaults.
- [ ] **Step 4:** Run the same command, then `python -m pytest tests/sim tests/simple -q`. Expected: all pass.
- [ ] **Step 5:** Commit `feat: C calibrates the camera's pitch and yaw from a straight road (#48)`.

After this task, tell the user and give: `python simulate.py --car --driver simple --record`, then C on a straight section, then M to drive.
