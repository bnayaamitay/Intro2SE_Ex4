# Lane Following Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A driver that turns each FPV frame into a `Command` plus the lane center it used, and a runner that writes an overlay video and a CSV for any video file.

**Architecture:** A `driver/` package of small, pure-Python pieces (params → bird's-eye warp → color-independent line mask → lane finder → controller), glued by a stateful `Driver.step(frame, t)`. The runner `drive.py` is the only part that touches files. Tests use synthetic bird's-eye scenes drawn in code, so no video is needed to run them.

**Tech Stack:** Python 3.8+, `opencv-python`, `numpy`, `pytest`. Reuses `core/controls.py` unchanged.

**Spec:** [docs/superpowers/specs/2026-12-04-lane-following-design.md](../specs/2026-12-04-lane-following-design.md)

## Global Constraints

- Work on branch `bnaya`; commit at the end of each task (user's standing instruction).
- Every frame is resized to `FRAME_WIDTH × FRAME_HEIGHT` (640 × 360) from `core.controls` before anything else.
- Use `core.controls.Command`, `overlay_text`, `csv_row`, `CSV_COLUMNS` as they are; do not edit `core/`.
- Nothing about the track is a fixed number: every track-dependent limit is a fraction of the current measured road width `W`. Only car/camera distances (look-ahead, wheelbase) are in cm.
- Line detection must not depend on line color: "line" = differs strongly from the road surface color measured in front of the car.
- Center priority per row: both edges → midpoint; else accepted dash; else one edge ± W/2; else no point.
- Confidence levels, best first: `BOTH_EDGES`, `DASHES`, `ONE_EDGE`, `LOST`. Frame level = weakest rule used in the steering region; a failed sanity check or a sharp jump lowers it by one.
- `center_offset` = (center x at the steer look-ahead row − BEV width/2) / (BEV width/2); `None` when `LOST`.
- Speed: curvature table, confidence caps, rises ≤ `speed_rise_per_frame` per frame, drops at once. Memory mode keeps last wheel at `lost_speed`, then `Command.stop()` after `memory_timeout_s`.
- Example defaults from the spec: straight 70 %, hairpin 35 %, one edge ≤ 30 %, lost 20 %, memory timeout 0.5 s.
- Runner processes every frame of a file in order; `time = frame_index / fps`; outputs go to `output/` (git-ignored).
- Real time: ≥ 25 frames per second at 640 × 360; the runner prints the achieved rate.
- Code must be readable by non-CS students: short functions, docstrings that say what, not how.

## Review Focus

- Video path missing or unreadable, or a video with zero frames → the runner prints a one-line error and exits with code 2, no traceback (Task 8).
- Video whose fps reads as 0 or NaN (some phone files) → `time` falls back to 25 fps and a warning is printed, CSV is still written (Task 8).
- Frames of any size or aspect (848×478, 1920×1080, portrait) → the driver resizes and works; overlay is drawn at the frame's own size (Task 7).
- A frame with no usable road (black, all one color, or "everything is a line") → `LOST`, no exception, no NaN in the command (Task 4).
- A params JSON with an unknown key or a wrong type → a clear error naming the key, not a silent default (Task 1).

Each item has a test in the named task.

## File Structure

| File | Responsibility |
|---|---|
| `driver/__init__.py` | empty |
| `driver/params.py` | `Params`, `Calibration`, JSON load/save, default calibrations |
| `driver/birdseye.py` | `BirdsEye`: 640×360 frame ↔ top-down view (fixed px per cm) |
| `driver/lines.py` | surface color estimate and color-independent line mask |
| `driver/lane.py` | `Confidence`, `LaneEstimate`, `LaneFinder` (tracking, dash filter, center, smoothing) |
| `driver/controller.py` | `Controller`: pure pursuit, speed rules, memory mode |
| `driver/driver.py` | `Driver`, `DriveResult`: glue, any frame size in, original-size center out |
| `driver/overlay.py` | draw yellow center + text on a frame; debug view |
| `drive.py` | command-line runner (video file → overlay mp4 + CSV) |
| `tests/synth.py` | synthetic bird's-eye road scenes for tests |

---

### Task 1: Parameters and calibrations

**Files:**
- Create: `driver/__init__.py`, `driver/params.py`
- Test: `tests/test_params.py`

**Interfaces:**
- Produces (in `driver.params`):
  - `@dataclass Calibration: image_points: list[tuple[float, float]]` — 4 points in the 640×360 frame, order near-left, near-right, far-right, far-left, of an A4 sheet lying portrait, centered in front of the car; `a4_near_cm: float` — forward distance from the camera's ground point to the sheet's near edge.
  - `A4_WIDTH_CM = 21.0`, `A4_LENGTH_CM = 29.7`.
  - `@dataclass Params` with these fields and defaults (all flat, all JSON-serializable):
    - bird's-eye: `bev_px_per_cm=4.0`, `bev_width_cm=80.0`, `bev_length_cm=100.0`, `bev_near_cm=8.0` (forward distance of the BEV bottom row from the camera ground point)
    - lines: `line_diff_threshold=60.0`, `surface_patch_frac=0.1` (bottom fraction of BEV rows used for the surface estimate)
    - tracking (fractions of road width W): `row_step_px=4`, `edge_window_frac=0.15`, `center_band_frac=0.15`, `startup_band_frac_of_bev=0.25`, `startup_width_frac_of_bev=0.4`
    - dashes: `dash_min_len_frac=0.05`, `dash_max_len_frac=0.8`, `dash_max_thick_frac=0.15`, `dash_min_aspect=2.0`, `dash_max_angle_deg=35.0`
    - checks/smoothing: `sanity_max_frac=0.2`, `max_jump_frac=0.25`, `width_smoothing=0.2`, `curve_smoothing=0.5`, `poly_degree=2`, `min_center_points=5`
    - steering: `steer_lookahead_cm=25.0`, `speed_lookahead_cm=60.0`, `wheelbase_cm=7.0`, `camera_to_rear_axle_cm=4.0`, `max_steer_deg=30.0`, `steer_gain=1.0`
    - speed: `speed_table=[[0.0, 70.0], [0.02, 50.0], [0.06, 35.0]]` (curvature 1/cm → speed %, linear, clamped at the ends), `cap_dashes=40.0`, `cap_one_edge=30.0`, `lost_speed=20.0`, `speed_rise_per_frame=3.0`, `memory_timeout_s=0.5`, `recover_frames=3`
    - cameras: `calibrations: dict[str, Calibration]` (default: two placeholder entries `"dark_mat"` and `"white_board"`, both `Calibration([(220,250),(420,250),(400,200),(240,200)], 15.0)`; Task 9 replaces them), `default_camera="dark_mat"`
  - `Params.calibration(name: Optional[str] = None) -> Calibration` — `None` → `default_camera`; unknown name → `KeyError` listing known names.
  - `load_params(path: Optional[str]) -> Params` — `None` → defaults; missing keys → defaults; unknown key → `ValueError` naming it; wrong type (e.g. string for a float) → `ValueError` naming it.
  - `save_params(params: Params, path: str) -> None` — JSON, indented, round-trips through `load_params`.

- [ ] **Step 1: Write the failing tests** in `tests/test_params.py`

```python
import json, pytest
from driver.params import Params, Calibration, load_params, save_params

def test_defaults_match_spec_examples():
    p = Params()
    assert p.speed_table[0] == [0.0, 70.0] and p.speed_table[-1][1] == 35.0
    assert p.cap_one_edge == 30.0 and p.lost_speed == 20.0 and p.memory_timeout_s == 0.5

def test_round_trip(tmp_path):
    p = Params(steer_gain=1.7)
    p.calibrations["mine"] = Calibration([(1, 2), (3, 4), (5, 6), (7, 8)], 12.0)
    save_params(p, tmp_path / "p.json")
    q = load_params(tmp_path / "p.json")
    assert q.steer_gain == 1.7
    assert q.calibrations["mine"].a4_near_cm == 12.0
    assert [tuple(pt) for pt in q.calibrations["mine"].image_points] == [(1, 2), (3, 4), (5, 6), (7, 8)]

def test_missing_keys_take_defaults(tmp_path):
    (tmp_path / "p.json").write_text(json.dumps({"steer_gain": 2.0}))
    assert load_params(tmp_path / "p.json").lost_speed == 20.0

def test_unknown_key_is_an_error(tmp_path):
    (tmp_path / "p.json").write_text(json.dumps({"stear_gain": 2.0}))
    with pytest.raises(ValueError, match="stear_gain"):
        load_params(tmp_path / "p.json")

def test_wrong_type_is_an_error(tmp_path):
    (tmp_path / "p.json").write_text(json.dumps({"steer_gain": "fast"}))
    with pytest.raises(ValueError, match="steer_gain"):
        load_params(tmp_path / "p.json")

def test_calibration_lookup():
    p = Params()
    assert p.calibration() is p.calibrations[p.default_camera]
    with pytest.raises(KeyError, match="dark_mat"):
        p.calibration("nope")
```

- [ ] **Step 2: Run to verify they fail**

Run: `python -m pytest tests/test_params.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'driver'`

- [ ] **Step 3: Implement** the Task 1 interfaces in `driver/params.py`. Type check: ints are accepted for float fields; bools are not numbers.

- [ ] **Step 4: Run to verify they pass**

Run: `python -m pytest tests/test_params.py -v`
Expected: all PASS

- [ ] **Step 5: Commit**

```bash
git add driver/ tests/test_params.py
git commit -m "feat: driver parameters and named camera calibrations"
```

---

### Task 2: Bird's-eye view

**Files:**
- Create: `driver/birdseye.py`
- Test: `tests/test_birdseye.py`

**Interfaces:**
- Consumes: `Params`, `Calibration`, `A4_WIDTH_CM`, `A4_LENGTH_CM` (Task 1).
- Produces (in `driver.birdseye`):
  - `class BirdsEye(params: Params, calibration: Calibration)` with attributes `width_px = round(bev_width_cm * px_per_cm)`, `height_px = round(bev_length_cm * px_per_cm)` (320 × 400 with defaults).
  - BEV coordinates: x to the right, y down (image convention); the car looks "up"; bottom-center pixel is straight ahead of the car at `bev_near_cm`.
  - `warp(frame: np.ndarray) -> tuple[np.ndarray, np.ndarray]` — input must be 640×360 BGR; returns `(bev_bgr, valid)` where `valid` is a bool array, False where the BEV pixel maps outside the frame.
  - `bev_to_image(points: np.ndarray) -> np.ndarray` and `image_to_bev(points: np.ndarray) -> np.ndarray` — (N, 2) float arrays.
  - `forward_cm_to_row(forward_cm: float) -> float` and `row_to_forward_cm(row: float) -> float` — forward distance from the camera ground point ↔ BEV row.
  - `lateral_px_to_cm(dx_px: float) -> float` (just `/ px_per_cm`).
  - The BEV area (`bev_near_cm` … `bev_near_cm + bev_length_cm` forward, `bev_width_cm` wide) is what the spec's "work only below the horizon" means: nothing above the ground area is warped, so no separate horizon parameter is needed.
  - Homography: A4 corners map to BEV points `(W/2 ∓ 10.5·ppc, row(a4_near_cm))` (near) and `(W/2 ± 10.5·ppc, row(a4_near_cm + 29.7))` (far), in the calibration's point order.

- [ ] **Step 1: Write the failing tests** in `tests/test_birdseye.py`

```python
import numpy as np, pytest
from driver.params import Params, Calibration
from driver.birdseye import BirdsEye

CAL = Calibration([(220, 250), (420, 250), (400, 200), (240, 200)], 15.0)

def be():
    return BirdsEye(Params(), CAL)

def test_size_from_params():
    b = be()
    assert (b.width_px, b.height_px) == (320, 400)

def test_a4_corners_land_on_fixed_scale():
    b = be()
    got = b.image_to_bev(np.array(CAL.image_points, float))
    near, far = b.forward_cm_to_row(15.0), b.forward_cm_to_row(15.0 + 29.7)
    want = [(160 - 42, near), (160 + 42, near), (160 + 42, far), (160 - 42, far)]
    np.testing.assert_allclose(got, want, atol=0.5)

def test_rows_and_forward_distance():
    b = be()
    assert b.forward_cm_to_row(8.0) == pytest.approx(400)       # bev_near_cm is the bottom row
    assert b.row_to_forward_cm(b.forward_cm_to_row(42.0)) == pytest.approx(42.0)

def test_round_trip_points():
    b = be()
    pts = np.array([[100.0, 300.0], [250.0, 120.0]])
    np.testing.assert_allclose(b.image_to_bev(b.bev_to_image(pts)), pts, atol=1e-6)

def test_warp_shapes_and_valid_mask():
    frame = np.full((360, 640, 3), 128, np.uint8)
    bev, valid = be().warp(frame)
    assert bev.shape == (400, 320, 3) and valid.shape == (400, 320) and valid.dtype == bool
    assert valid[-1, 160]                       # straight ahead, near: inside the frame
    assert not valid.all()                      # far corners fall outside a 640x360 frame
```

- [ ] **Step 2: Run to verify they fail**

Run: `python -m pytest tests/test_birdseye.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'driver.birdseye'`

- [ ] **Step 3: Implement** `BirdsEye` with `cv2.getPerspectiveTransform` (image→BEV and its inverse), `cv2.warpPerspective` for the BEV, and warping an all-255 mask the same way for `valid`.

- [ ] **Step 4: Run to verify they pass**

Run: `python -m pytest tests/test_birdseye.py -v`
Expected: all PASS

- [ ] **Step 5: Commit**

```bash
git add driver/birdseye.py tests/test_birdseye.py
git commit -m "feat: bird's-eye warp with fixed px-per-cm scale"
```

---

### Task 3: Synthetic scenes and color-independent line mask

**Files:**
- Create: `tests/synth.py`, `driver/lines.py`
- Test: `tests/test_lines.py`

**Interfaces:**
- Consumes: `Params` (Task 1).
- Produces:
  - `tests.synth.make_bev(params, *, style="dark", center_cm=lambda f: 0.0, width_cm=30.0, dash_len_cm=6.0, dash_gap_cm=6.0, line_cm=1.5, edges=("left", "right"), edge_until_cm=None, dashes=True, extras=(), neighbor_offset_cm=None) -> np.ndarray` — a BEV-sized BGR image. `center_cm(f)` = lateral center (cm, + right) at forward distance `f` cm from the camera ground point; `width_cm` is a number or a function of `f`. `style="dark"`: surface (60, 50, 45), lines (235, 235, 235), outside the road (90, 140, 200) (curb/decoration colour). `style="white"`: surface (235, 235, 235), lines (20, 20, 20), outside (60, 50, 45) (the mat under the board). `edge_until_cm`: edges are drawn only up to this forward distance (simulates edges leaving the frame in a turn). `extras` ⊂ {"chevrons", "checkered", "crossing"} drawn inside the lane between 30 and 50 cm forward. `neighbor_offset_cm`: a second full road (edges + dashes) whose center is that many cm to the right of ours.
  - `tests.synth.CENTER_COLS` is not needed; tests compute expected pixels with `BirdsEye`-free math: `x_px = W/2 + center_cm * ppc`, row for forward `f` = `H - (f - bev_near_cm) * ppc`.
  - `driver.lines.surface_color(bev: np.ndarray, valid: np.ndarray, params: Params) -> np.ndarray` — per-channel median of valid pixels in the bottom `surface_patch_frac` of rows, central half of columns; shape (3,).
  - `driver.lines.line_mask(bev: np.ndarray, valid: np.ndarray, params: Params) -> np.ndarray` — bool mask: valid and mean absolute per-channel difference from `surface_color` > `line_diff_threshold`.

- [ ] **Step 1: Write the failing tests** in `tests/test_lines.py`

```python
import numpy as np
from driver.params import Params
from driver.lines import surface_color, line_mask
from tests.synth import make_bev

P = Params()
H, W, PPC = 400, 320, 4.0

def row(f_cm):
    return int(H - (f_cm - P.bev_near_cm) * PPC)

def all_valid(img):
    return np.ones(img.shape[:2], bool)

def test_surface_is_road_color_even_with_dash_in_front():
    for style, surf in (("dark", (60, 50, 45)), ("white", (235, 235, 235))):
        img = make_bev(P, style=style)
        np.testing.assert_allclose(surface_color(img, all_valid(img), P), surf, atol=3)

def test_lines_found_in_both_color_styles():
    for style in ("dark", "white"):
        img = make_bev(P, style=style, dashes=False)
        m = line_mask(img, all_valid(img), P)
        r = row(20)
        left, right = int(W / 2 - 15 * PPC), int(W / 2 + 15 * PPC)
        assert m[r, left - 2: left + 3].any() and m[r, right - 3: right + 2].any()
        assert not m[r, W // 2]                      # road surface is not a line

def test_invalid_pixels_are_never_lines():
    img = make_bev(P)
    valid = all_valid(img); valid[:, :40] = False
    img[:, :40] = 0
    assert not line_mask(img, valid, P)[:, :40].any()
```

- [ ] **Step 2: Run to verify they fail**

Run: `python -m pytest tests/test_lines.py -v`
Expected: FAIL with `ModuleNotFoundError` (`tests.synth` or `driver.lines`)

- [ ] **Step 3: Implement** `tests/synth.py` (draw with `cv2.polylines`/`cv2.fillPoly` along the center curve sampled every 1 cm; dashes as short thick segments along the curve; chevrons as "V" shapes pointing forward, ~0.5 W wide; checkered as a band of squares of side ~0.1 W across the road; crossing as 4 yellow (0, 220, 255) bars across the road, each ~0.08 W thick) and `driver/lines.py`.

- [ ] **Step 4: Run to verify they pass**

Run: `python -m pytest tests/test_lines.py -v`
Expected: all PASS

- [ ] **Step 5: Commit**

```bash
git add tests/synth.py driver/lines.py tests/test_lines.py
git commit -m "feat: color-independent line mask and synthetic road scenes"
```

---

### Task 4: Lane finder — one frame (tracking, dashes, center, confidence)

**Files:**
- Create: `driver/lane.py`
- Test: `tests/test_lane.py`

**Interfaces:**
- Consumes: `Params` (Task 1), `line_mask` (Task 3), `tests.synth.make_bev` (tests only).
- Produces (in `driver.lane`):
  - `class Confidence(IntEnum): LOST = 0; ONE_EDGE = 1; DASHES = 2; BOTH_EDGES = 3`
  - `@dataclass LaneEstimate`: `center_bev: np.ndarray` ((N, 2) BEV px, sampled from the fitted curve over the rows that had points, bottom to top; empty (0, 2) when lost), `confidence: Confidence`, `center_offset: Optional[float]`, `target_cm: Optional[tuple[float, float]]` ((lateral cm + right, forward cm from camera ground point) of the curve at `steer_lookahead_cm`), `curvature: float` (max |κ| in 1/cm over forward distances `steer_lookahead_cm`…`min(speed_lookahead_cm, farthest point)`; 0.0 when lost), `road_width_cm: Optional[float]` (current running estimate).
  - `class LaneFinder(params: Params, px_per_cm: float, bev_near_cm: float)`; `find(bev: np.ndarray, valid: np.ndarray) -> LaneEstimate`. Holds state between calls: running road width, previous center curve. `reset()` clears it.

Algorithm outline (details are the builder's): rows from the bottom up every `row_step_px`. The reference center for a row is the center of the row below, else the previous frame's curve at that row, else (start-up) the BEV middle. Find runs of line pixels. Dash candidates are connected components of the mask that pass the dash filter (`minAreaRect`: long side in [`dash_min_len_frac`·W, `dash_max_len_frac`·W], short side ≤ `dash_max_thick_frac`·W, long/short ≥ `dash_min_aspect`, direction within `dash_max_angle_deg` of the local road direction, centroid within `center_band_frac`·W of the band center defined in spec step 5). Edges: on each side of the reference center, the innermost run that is not an accepted dash, continuing within `edge_window_frac`·W of that edge's position in the row below. Per-row center by the Global Constraints priority. Road width: per-frame median of (right − left) over both-edge rows, blended into the running value with `width_smoothing`. Before any width is measured, W = `startup_width_frac_of_bev`·BEV width and only lines within `startup_band_frac_of_bev`·BEV width of the bottom middle are accepted in the bottom quarter of rows. Fit `x(row)` with `np.polyfit(deg=poly_degree)` when ≥ `min_center_points` points, else `LOST`. Steering region = rows from the bottom up to `steer_lookahead_cm`; if it has no center point → `LOST`. Confidence = weakest per-row rule in the steering region, minus one if any steering-region row fails the sanity check (`|midpoint − dash| > sanity_max_frac`·W), never below `ONE_EDGE` from this penalty (a frame with points is not `LOST`).

- [ ] **Step 1: Write the failing tests** in `tests/test_lane.py`

```python
import math, numpy as np, pytest
from driver.params import Params
from driver.lane import LaneFinder, Confidence
from tests.synth import make_bev

P = Params()
W_PX, PPC = 320, 4.0

def finder():
    return LaneFinder(P, PPC, P.bev_near_cm)

def run(f, img, times=1):
    valid = np.ones(img.shape[:2], bool)
    for _ in range(times):
        est = f.find(img, valid)
    return est

def offset_for(center_cm):            # expected center_offset for a lateral center in cm
    return center_cm * PPC / (W_PX / 2)

@pytest.mark.parametrize("style", ["dark", "white"])
def test_straight_road_both_styles(style):
    est = run(finder(), make_bev(P, style=style))
    assert est.confidence == Confidence.BOTH_EDGES
    assert est.center_offset == pytest.approx(0.0, abs=0.03)
    assert est.road_width_cm == pytest.approx(30.0, rel=0.1)

def test_shifted_road():
    est = run(finder(), make_bev(P, center_cm=lambda f: 6.0))
    assert est.center_offset == pytest.approx(offset_for(6.0), abs=0.03)

def test_right_curve_bends_right_and_has_curvature():
    R = 50.0                                          # radius in cm, curving right
    est = run(finder(), make_bev(P, center_cm=lambda f: R - math.sqrt(max(R * R - (f - 8) ** 2, 0))))
    assert est.center_offset > 0.02 and est.curvature == pytest.approx(1 / R, rel=0.4)

def test_missing_left_edge_uses_dashes():
    est = run(finder(), make_bev(P, edges=("right",)))
    assert est.confidence == Confidence.DASHES
    assert est.center_offset == pytest.approx(0.0, abs=0.04)

def test_one_edge_no_dashes_uses_learned_width():
    f = finder()
    run(f, make_bev(P), times=5)                      # learn the width first
    est = run(f, make_bev(P, edges=("right",), dashes=False))
    assert est.confidence == Confidence.ONE_EDGE
    assert est.center_offset == pytest.approx(0.0, abs=0.05)

@pytest.mark.parametrize("extra", ["chevrons", "checkered", "crossing"])
def test_road_markings_are_not_dashes(extra):
    est = run(finder(), make_bev(P, extras=(extra,)))
    assert est.center_offset == pytest.approx(0.0, abs=0.04)
    assert est.confidence == Confidence.BOTH_EDGES

def test_neighbor_road_is_ignored():
    est = run(finder(), make_bev(P, neighbor_offset_cm=40.0))
    assert est.center_offset == pytest.approx(0.0, abs=0.04)

@pytest.mark.parametrize("extra", [None, "chevrons"])
def test_turn_case_edges_leave_frame(extra):
    f = finder()
    run(f, make_bev(P, neighbor_offset_cm=40.0), times=3)
    img = make_bev(P, neighbor_offset_cm=40.0, edge_until_cm=20.0, extras=(extra,) if extra else ())
    est = run(f, img)
    assert est.center_offset == pytest.approx(0.0, abs=0.05)

def test_width_and_dash_size_change_along_the_road():
    img = make_bev(P, width_cm=lambda f: 24.0 + 0.2 * f, dash_len_cm=4.0)
    est = run(finder(), img)
    assert est.confidence == Confidence.BOTH_EDGES
    assert est.center_offset == pytest.approx(0.0, abs=0.04)

@pytest.mark.parametrize("width", [18.0, 40.0])
def test_same_params_work_for_narrow_and_wide_roads(width):
    est = run(finder(), make_bev(P, width_cm=width, dash_len_cm=width / 5, line_cm=width / 20))
    assert est.confidence == Confidence.BOTH_EDGES
    assert est.road_width_cm == pytest.approx(width, rel=0.15)

@pytest.mark.parametrize("fill", [0, 128, 255])
def test_no_road_is_lost_without_errors(fill):
    img = np.full((400, 320, 3), fill, np.uint8)
    est = run(finder(), img)
    assert est.confidence == Confidence.LOST and est.center_offset is None
    assert est.center_bev.shape == (0, 2) and est.curvature == 0.0

def test_everything_is_a_line_is_lost():
    img = np.full((400, 320, 3), 60, np.uint8); img[-40:, :] = (60, 50, 45)
    img[:-40, :] = 235                                # all rows above the patch differ
    assert run(finder(), img).confidence == Confidence.LOST
```

- [ ] **Step 2: Run to verify they fail**

Run: `python -m pytest tests/test_lane.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'driver.lane'`

- [ ] **Step 3: Implement** `Confidence`, `LaneEstimate`, `LaneFinder.find` (single-frame logic above; temporal smoothing comes in Task 5, so for now the fitted curve is used as is).

- [ ] **Step 4: Run to verify they pass**

Run: `python -m pytest tests/test_lane.py -v`
Expected: all PASS

- [ ] **Step 5: Commit**

```bash
git add driver/lane.py tests/test_lane.py
git commit -m "feat: lane finder with edge tracking, dash filter and per-row center"
```

---

### Task 5: Lane finder — smoothing and jumps over time

**Files:**
- Modify: `driver/lane.py`
- Test: `tests/test_lane_temporal.py`

**Interfaces:**
- Consumes: `LaneFinder`, `LaneEstimate`, `Confidence` (Task 4).
- Produces: same interface; `find` now (a) blends the new curve coefficients with the previous ones: `new = curve_smoothing·prev + (1 − curve_smoothing)·fit`; (b) if the fitted curve's x at the steer look-ahead row differs from the previous smoothed curve's by more than `max_jump_frac`·W, keeps the previous curve and lowers confidence by one (not below `ONE_EDGE`); (c) after `LOST`, the next fit is taken as is (no blending with a stale curve).

- [ ] **Step 1: Write the failing tests** in `tests/test_lane_temporal.py`

```python
import numpy as np, pytest
from driver.params import Params
from driver.lane import LaneFinder, Confidence
from tests.synth import make_bev

P = Params()
V = np.ones((400, 320), bool)

def f():
    return LaneFinder(P, 4.0, P.bev_near_cm)

def test_center_moves_smoothly_not_in_one_frame():
    lf = f()
    for _ in range(5): lf.find(make_bev(P), V)
    est = lf.find(make_bev(P, center_cm=lambda c: 4.0), V)       # small real shift
    full = 4.0 * 4.0 / 160
    assert 0.0 < est.center_offset < full

def test_sharp_jump_is_not_followed_and_lowers_confidence():
    lf = f()
    for _ in range(5): lf.find(make_bev(P), V)
    est = lf.find(make_bev(P, center_cm=lambda c: 20.0), V)      # jump > 0.25 W
    assert est.center_offset == pytest.approx(0.0, abs=0.05)
    assert est.confidence == Confidence.DASHES

def test_no_stale_blend_after_lost():
    lf = f()
    for _ in range(5): lf.find(make_bev(P), V)
    lf.find(np.zeros((400, 320, 3), np.uint8), V)
    est = lf.find(make_bev(P, center_cm=lambda c: 4.0), V)
    assert est.center_offset == pytest.approx(4.0 * 4.0 / 160, abs=0.03)
```

- [ ] **Step 2: Run to verify they fail**

Run: `python -m pytest tests/test_lane_temporal.py -v`
Expected: FAIL (first two tests: offset equals the full shift / jump is followed)

- [ ] **Step 3: Implement** (a)–(c) in `LaneFinder.find`.

- [ ] **Step 4: Run the lane tests together**

Run: `python -m pytest tests/test_lane.py tests/test_lane_temporal.py -v`
Expected: all PASS (Task 4 tests use single frames or steady scenes, so smoothing must not break them)

- [ ] **Step 5: Commit**

```bash
git add driver/lane.py tests/test_lane_temporal.py
git commit -m "feat: smooth lane center over frames and reject sharp jumps"
```

---

### Task 6: Controller

**Files:**
- Create: `driver/controller.py`
- Test: `tests/test_controller.py`

**Interfaces:**
- Consumes: `Params` (Task 1), `LaneEstimate`, `Confidence` (Task 4), `core.controls.Command`.
- Produces (in `driver.controller`):
  - `steer_to_wheel(target_cm: tuple[float, float], params: Params) -> float` — pure pursuit: target relative to the rear axle `(x, y + camera_to_rear_axle_cm)`, `δ = atan(2·wheelbase·x / (x² + y²))`, `wheel = 90 + steer_gain · (deg(δ) / max_steer_deg) · 90` (not clamped here; `Command` clamps).
  - `speed_for_curvature(kappa: float, params: Params) -> float` — linear interpolation in `speed_table`, clamped at the ends.
  - `class Controller(params: Params)`; `step(lane: LaneEstimate, t: float) -> Command`. State: last command, memory-mode start time, consecutive good frames. Target speed = min(curvature speed, cap for confidence: `BOTH_EDGES` none, `DASHES` `cap_dashes`, `ONE_EDGE` `cap_one_edge`). Speed may rise by at most `speed_rise_per_frame` per call; it drops to the target at once. `LOST`: wheel = last wheel, speed = min(last speed, `lost_speed`); once `t − lost_start > memory_timeout_s` → `Command.stop()` and stay stopped while lost. Leaving memory mode needs `recover_frames` consecutive non-`LOST` frames; until then behave as lost (but do not restart the timer).

- [ ] **Step 1: Write the failing tests** in `tests/test_controller.py`

```python
import numpy as np, pytest
from core.controls import Command
from driver.params import Params
from driver.lane import LaneEstimate, Confidence
from driver.controller import Controller, steer_to_wheel, speed_for_curvature

P = Params()

def lane(x_cm=0.0, kappa=0.0, conf=Confidence.BOTH_EDGES):
    if conf == Confidence.LOST:
        return LaneEstimate(np.zeros((0, 2)), conf, None, None, 0.0, 30.0)
    return LaneEstimate(np.zeros((5, 2)), conf, x_cm / 40, (x_cm, P.steer_lookahead_cm), kappa, 30.0)

def test_straight_ahead_is_wheel_90():
    assert steer_to_wheel((0.0, 25.0), P) == pytest.approx(90.0)

def test_target_right_turns_right_and_left_turns_left():
    assert steer_to_wheel((5.0, 25.0), P) > 90 > steer_to_wheel((-5.0, 25.0), P)

def test_speed_table_matches_spec_examples():
    assert speed_for_curvature(0.0, P) == 70.0
    assert speed_for_curvature(0.06, P) == 35.0
    assert speed_for_curvature(1.0, P) == 35.0
    assert 50.0 < speed_for_curvature(0.01, P) < 70.0

def ramp(c, l, n, t0=0.0):
    out = None
    for i in range(n):
        out = c.step(l, t0 + i * 0.04)
    return out

def test_speed_rises_slowly_and_drops_at_once():
    c = Controller(P)
    first = c.step(lane(), 0.0)
    assert first.speed <= P.speed_rise_per_frame
    assert ramp(c, lane(), 40, 0.04).speed == pytest.approx(70.0)
    assert c.step(lane(kappa=0.06), 2.0).speed == pytest.approx(35.0)

@pytest.mark.parametrize("conf,cap", [(Confidence.DASHES, 40.0), (Confidence.ONE_EDGE, 30.0)])
def test_confidence_caps(conf, cap):
    assert ramp(Controller(P), lane(conf=conf), 60).speed == pytest.approx(cap)

def test_memory_mode_then_stop():
    c = Controller(P)
    ramp(c, lane(x_cm=3.0), 40)
    last_wheel = c.step(lane(x_cm=3.0), 1.6).wheel
    held = c.step(lane(conf=Confidence.LOST), 1.64)
    assert held.wheel == pytest.approx(last_wheel) and held.speed == pytest.approx(20.0)
    assert c.step(lane(conf=Confidence.LOST), 1.64 + 0.51) == Command.stop()

def test_recovery_needs_several_good_frames():
    c = Controller(P)
    ramp(c, lane(), 40)
    c.step(lane(conf=Confidence.LOST), 2.0)
    c.step(lane(conf=Confidence.LOST), 2.6)                       # stopped
    assert c.step(lane(), 2.64) == Command.stop()                 # 1 good frame: still stopped
    c.step(lane(), 2.68)
    assert c.step(lane(), 2.72).speed > 0                         # 3rd good frame: driving
```

- [ ] **Step 2: Run to verify they fail**

Run: `python -m pytest tests/test_controller.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'driver.controller'`

- [ ] **Step 3: Implement** the Task 6 interfaces in `driver/controller.py`.

- [ ] **Step 4: Run to verify they pass**

Run: `python -m pytest tests/test_controller.py -v`
Expected: all PASS

- [ ] **Step 5: Commit**

```bash
git add driver/controller.py tests/test_controller.py
git commit -m "feat: pure-pursuit steering, curvature speed and memory mode"
```

---

### Task 7: Driver glue and overlay

**Files:**
- Create: `driver/driver.py`, `driver/overlay.py`
- Modify: `tests/synth.py` (add `render_frame`)
- Test: `tests/test_driver.py`

**Interfaces:**
- Consumes: Tasks 1–6, `core.controls` (`FRAME_WIDTH`, `FRAME_HEIGHT`, `overlay_text`, `Command`).
- Produces:
  - `driver.driver.DriveResult` dataclass: `command: Command`, `center_image: np.ndarray` ((N, 2) in the *input frame's* pixel coordinates), `center_offset: Optional[float]`, `confidence: Confidence`, `bev: np.ndarray`, `lane: LaneEstimate` (last two for the debug view).
  - `driver.driver.Driver(params: Params, camera: Optional[str] = None)`; `step(frame: np.ndarray, t: float) -> DriveResult` — resize to 640×360, warp, find lane, controller; project the center back with `bev_to_image` and scale to the input size.
  - `driver.overlay.draw(frame: np.ndarray, result: DriveResult) -> np.ndarray` — a copy with the center as a yellow polyline `(0, 255, 255)`, thickness ≈ frame height / 120 (min 2), and three text lines at the bottom right: the two from `overlay_text(result.command)` and `confidence.name`.
  - `driver.overlay.draw_debug(result: DriveResult) -> np.ndarray` — the BEV with the center points drawn, for tuning.
  - `tests.synth.render_frame(bev_img: np.ndarray, birdseye: BirdsEye) -> np.ndarray` — 640×360 frame made by inverse-warping a synthetic BEV (above the BEV area: gray (150, 150, 150) "room").

- [ ] **Step 1: Write the failing tests** in `tests/test_driver.py`

```python
import math, time, cv2, numpy as np, pytest
from driver.params import Params
from driver.birdseye import BirdsEye
from driver.driver import Driver
from driver.overlay import draw
from driver.lane import Confidence
from tests.synth import make_bev, render_frame

P = Params()

def frame(**kw):
    return render_frame(make_bev(P, **kw), BirdsEye(P, P.calibration()))

def drive(d, img, n=10):
    r = None
    for i in range(n):
        r = d.step(img, i / 25)
    return r

def test_straight_road_drives_straight():
    r = drive(Driver(P), frame())
    assert r.confidence == Confidence.BOTH_EDGES
    assert r.command.wheel == pytest.approx(90, abs=4) and r.command.speed > 0

def test_right_curve_steers_right():
    R = 50.0
    r = drive(Driver(P), frame(center_cm=lambda f: R - math.sqrt(max(R * R - (f - 8) ** 2, 0))))
    assert r.command.wheel > 95

@pytest.mark.parametrize("size", [(848, 478), (1920, 1080), (360, 640)])
def test_any_input_size(size):
    big = cv2.resize(frame(), size)
    r = drive(Driver(P), big)
    assert r.confidence != Confidence.LOST
    xs, ys = r.center_image[:, 0], r.center_image[:, 1]
    assert 0 <= xs.min() and xs.max() < size[0] and 0 <= ys.min() and ys.max() < size[1]
    out = draw(big, r)
    assert out.shape == big.shape and not np.shares_memory(out, big)

def test_overlay_draws_yellow_center():
    img = frame(); r = drive(Driver(P), img)
    out = draw(img, r)
    yellow = (out[:, :, 0] < 60) & (out[:, :, 1] > 200) & (out[:, :, 2] > 200)
    assert yellow.sum() > 100

def test_real_time_budget():
    d, img = Driver(P), cv2.resize(frame(), (1920, 1080))
    drive(d, img, 5)
    t0 = time.perf_counter(); drive(d, img, 50)
    assert (time.perf_counter() - t0) / 50 < 0.040      # 25 frames per second
```

- [ ] **Step 2: Run to verify they fail**

Run: `python -m pytest tests/test_driver.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'driver.driver'`

- [ ] **Step 3: Implement** `render_frame`, `Driver`, `DriveResult`, `draw`, `draw_debug`.

- [ ] **Step 4: Run the whole suite**

Run: `python -m pytest -q`
Expected: all PASS. If `test_real_time_budget` fails, profile `LaneFinder.find` (vectorize the row scan with numpy) before touching the test.

- [ ] **Step 5: Commit**

```bash
git add driver/driver.py driver/overlay.py tests/synth.py tests/test_driver.py
git commit -m "feat: driver glue and yellow center overlay"
```

---

### Task 8: Command-line runner

**Files:**
- Create: `drive.py`
- Modify: `README.md` (how to run it)
- Test: `tests/test_drive_cli.py`

**Interfaces:**
- Consumes: `Driver`, `draw`, `draw_debug` (Task 7), `load_params` (Task 1), `core.controls.csv_row`, `CSV_COLUMNS`.
- Produces:
  - CLI: `python drive.py --video PATH [--params JSON] [--camera NAME] [--out-dir output] [--show] [--debug]`.
  - Writes `<out-dir>/<stem>_overlay.mp4` (codec `mp4v`, the input's fps and size, one output frame per input frame), `<out-dir>/<stem>.csv` (header `CSV_COLUMNS`, one row per frame from `csv_row(frame_time(i, fps), i, result.command, result.center_offset)`), and with `--debug` `<out-dir>/<stem>_debug.mp4`. `--show` opens a live window (ESC stops early; outputs still close cleanly).
  - At the end prints e.g. `1505 frames, 61.3 fps processing, BOTH_EDGES 82% DASHES 9% ONE_EDGE 4% LOST 5%`.
  - `frame_time(index: int, fps: float) -> float` in `drive.py`: `index / fps`, falling back to 25 fps with a printed warning when `fps` is 0, negative or NaN.
  - Errors: missing/unreadable video or zero frames → one line on stderr, exit code 2. Params errors from `load_params` → one line, exit code 2.

- [ ] **Step 1: Write the failing tests** in `tests/test_drive_cli.py`

```python
import csv, math, subprocess, sys, cv2, numpy as np, pathlib
from driver.params import Params
from driver.birdseye import BirdsEye
from tests.synth import make_bev, render_frame
import drive

ROOT = pathlib.Path(__file__).parent.parent

def make_video(path, n=12, fps=25):
    p = Params(); img = cv2.resize(render_frame(make_bev(p), BirdsEye(p, p.calibration())), (848, 478))
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (848, 478))
    for _ in range(n): w.write(img)
    w.release()

def run(*args):
    return subprocess.run([sys.executable, "drive.py", *args], cwd=ROOT, capture_output=True, text=True)

def test_writes_csv_and_overlay_for_every_frame(tmp_path):
    make_video(tmp_path / "clip.mp4")
    res = run("--video", str(tmp_path / "clip.mp4"), "--out-dir", str(tmp_path / "out"))
    assert res.returncode == 0, res.stderr
    rows = list(csv.DictReader(open(tmp_path / "out" / "clip.csv")))
    assert len(rows) == 12 and list(rows[0]) == ["time", "frame", "wheel", "speed", "center_offset"]
    assert float(rows[5]["time"]) == 5 / 25
    cap = cv2.VideoCapture(str(tmp_path / "out" / "clip_overlay.mp4"))
    assert int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) == 12
    assert "fps" in res.stdout

def test_missing_video_is_a_clean_error(tmp_path):
    res = run("--video", str(tmp_path / "nope.mp4"))
    assert res.returncode == 2 and "Traceback" not in res.stderr and "nope.mp4" in res.stderr

def test_bad_params_is_a_clean_error(tmp_path):
    make_video(tmp_path / "clip.mp4", n=2)
    (tmp_path / "p.json").write_text('{"stear_gain": 1}')
    res = run("--video", str(tmp_path / "clip.mp4"), "--params", str(tmp_path / "p.json"))
    assert res.returncode == 2 and "stear_gain" in res.stderr and "Traceback" not in res.stderr

def test_frame_time_falls_back_to_25_fps(capsys):
    assert drive.frame_time(50, 0) == 2.0
    assert drive.frame_time(50, math.nan) == 2.0
    assert drive.frame_time(30, 30.0) == 1.0
```

- [ ] **Step 2: Run to verify they fail**

Run: `python -m pytest tests/test_drive_cli.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'drive'`

- [ ] **Step 3: Implement** `drive.py` (argparse; guard the main logic with `if __name__ == "__main__":` so the test can import `frame_time`). Add a "Run the driver on a video" section to `README.md`: the command, what the three outputs are, and the confidence levels in one line each.

- [ ] **Step 4: Run the whole suite**

Run: `python -m pytest -q`
Expected: all PASS

- [ ] **Step 5: Commit**

```bash
git add drive.py tests/test_drive_cli.py README.md
git commit -m "feat: drive.py runner writing overlay video and CSV"
```

---

### Task 9: Default calibrations and the reference-video check

**Files:**
- Modify: `driver/params.py` (the two default calibrations and, if needed, default values)
- Create: `tools/pick_points.py` (optional helper: show a frame, click 4 points, print them)
- Modify: `README.md` (results table)

**Interfaces:**
- Consumes: everything above. Reference videos from `C:\Users\Bnaya\Downloads\` (never copied into the repo).

- [ ] **Step 1: Estimate the calibrations by eye.** On a straight stretch of each camera's video, pick 4 points on the road that form a rectangle on the floor (e.g. points on the two edges at two distances), size the rectangle relative to an A4 sheet from the car's apparent size, and write them as `Calibration` values for `"dark_mat"` (from `2026110811243200.mp4`, ~t = 0 s) and `"white_board"` (from `4.mp4`, ~t = 0 s). Check by running `--debug` and confirming the edges look parallel in the debug video on that stretch.

- [ ] **Step 2: Run the reference videos**

Run (one per video):
`python drive.py --video C:\Users\Bnaya\Downloads\2026110811243200.mp4 --camera dark_mat --debug`
`python drive.py --video C:\Users\Bnaya\Downloads\2026110811251900.mp4 --camera dark_mat`
`python drive.py --video C:\Users\Bnaya\Downloads\2026110811270800.mp4 --camera dark_mat`
`python drive.py --video C:\Users\Bnaya\Downloads\4.mp4 --camera white_board --debug`
Expected: each finishes with exit code 0 and a processing rate ≥ 25 fps; the overlay videos show the yellow line on our own road in straights and most turns.

- [ ] **Step 3: Tune defaults** that are clearly off (threshold, dash limits, look-ahead) by watching the overlay/debug videos; re-run Step 2. Keep `python -m pytest -q` green after each change.

- [ ] **Step 4: Record results** in `README.md`: a table with video, frames, processing fps, and the share of frames per confidence level, plus one sentence on where it fails (e.g. "loses the line in hairpins on the mat for ~0.3 s").

- [ ] **Step 5: Commit**

```bash
git add driver/params.py tools/ README.md
git commit -m "feat: default calibrations and reference-video results"
```
