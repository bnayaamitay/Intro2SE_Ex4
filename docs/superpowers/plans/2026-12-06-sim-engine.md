# Simulator Engine (headless) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A headless FPV race simulation: the existing `Driver` drives a simulated car around drawn tracks (random A0, dark mat, white board), with laps, off-track detection and recording.

**Architecture:** A `sim/` package of small pieces: `SimParams` → `Track` (centerline geometry) → texture drawing → car model → camera render (same flat-floor pinhole as the driver) → `Race` (delays, laps, off-track, result). The recording code moves out of `drive.py` into `driver/recording.py` so both runners share it. A small CLI `python -m sim.run` runs and records a race.

**Tech Stack:** Python 3.13, `opencv-python`, `numpy`, `pytest`. No new dependencies in this part (pygame comes in part 2).

**Spec:** [docs/superpowers/specs/2026-12-06-simulator-design.md](../specs/2026-12-06-simulator-design.md) (part 1 of "Delivery in parts"; issue #4)

## Global Constraints

- Work on branch `4-sim-engine`; commit at the end of each task. Commit messages end with `Refs #4`.
- Do not change `core/`. Driver code and defaults may change only under the spec's closed-loop rules (bug fix with a failing test first; default changes must not worsen `drive.py` confidence shares on the real videos). Realism effects are never weakened below the defaults below to make a test pass.
- The simulator calls the same `driver.Driver`, `driver.overlay.draw` and `core.controls.csv_row`; no copy of driving logic in `sim/`.
- Frames are `FRAME_WIDTH × FRAME_HEIGHT` = 640 × 360 at 25 fps; one simulation step = one frame, `dt = 1/25 s`.
- World coordinates: cm, x to the right, y **down** (image convention), so texture pixel = (x·ppc, y·ppc) relative to the texture origin. Heading θ: direction (cos θ, sin θ); the car's right is (−sin θ, cos θ); a right turn increases θ.
- Car pose = rear axle. Camera ground point = pose + `camera_to_rear_axle_cm` forward.
- Camera model (pixel → floor), the inverse of `driver.params._estimated_calibration`: for row v > horizon, forward `Z = f·h / (v − horizon)`, lateral `X = (u − 320)·Z / f`.
- One camera for every track: the driver always runs with `camera="dark_mat"`; `SimParams` camera defaults equal that calibration (h 6 cm, f 370 px, horizon 177).
- Wheel → steering angle: `δ = (wheel − 50)/50 · max_steer_deg` (+ the race's steering offset); positive = right.
- Track widths: dark mat 32 cm, white board 18 cm, random A0 15–30 cm with up to ±15 % smooth variation. A0 sheet = 84.1 × 118.9 cm. Minimum centerline turn radius for generated tracks 15 cm (was 20; see ledger ruling, Task 3). Random style: white paper 80 %, dark mat 20 %.
- Off-track: any corner of the car footprint farther from the centerline than half the road width + half the edge line width. Headless mode: the race ends at the first off-track. Marshal mode: car is put back on the centerline at the nearest point, stopped, counter +1.
- Every random choice comes from a seeded `numpy.random.Generator`; same seed + params ⇒ same result.
- Read images with `cv2.imdecode(np.fromfile(path, np.uint8), ...)`, never `cv2.imread` (Hebrew repo path). Write images with `cv2.imencode(...)[1].tofile(path)`.
- Readable for non-programmers: short functions, docstrings that say what, not how (same style as `driver/`).

## Review Focus

- The car drives off the paper or off the texture → camera pixels that see beyond the texture show the floor colour (no black hole, no exception) (Task 7).
- Two sections of track close together (S-bends, hairpins) → progress never jumps to the neighbouring section; lap counting and off-track use a local search around the last known position (Tasks 2 and 9).
- Progress wrapping at the start line (s goes from L − 1 to 1 cm) → counted as +2 cm, not −(L − 2) (Task 9).
- The driver stops the car for good (lane lost) → the race still ends at 60 s with laps 0 and no error or NaN in the result (Task 9).
- Bad input on the command line: unknown track name, `random:abc`, a broken params JSON → one-line error, exit code 2, no traceback (Task 10).

Each item has a test in the named task.

## File Structure

| File | Responsibility |
|---|---|
| `pytest.ini` | registers the `slow` marker |
| `sim/__init__.py` | empty |
| `sim/params.py` | `SimParams` (car, delays, camera, effects), JSON load/save |
| `sim/track.py` | `Track`: smooth closed centerline, widths, style; locate / pose queries; JSON IO; `load_track(name)` |
| `sim/generate.py` | `generate_track(seed)`, `oval_track(...)` on an A0 sheet |
| `sim/draw.py` | `Texture`, `render_texture(track, ppc, seed)`: white paper and dark mat styles |
| `sim/tracks/dark_mat.json`, `sim/tracks/white_board.json` | traced layouts |
| `sim/car.py` | `CarState`, `Car`: kinematic bicycle, steering rate, speed lag |
| `sim/camera.py` | `Camera`: FPV render (floor remap, backdrop, effects) |
| `sim/assets/backdrop.jpg` | lecture-hall strip above the horizon |
| `driver/recording.py` | `Recorder`: original video, overlay video, CSV (shared with `drive.py`) |
| `sim/race.py` | `Race`, `StepInfo`, `RaceResult`: delays, laps, off-track, marshal |
| `sim/run.py` | CLI: run one race headless, print the result, optionally record |
| `tests/sim/` | tests per module (`__init__.py` + one file per task) |

---

### Task 1: Simulation parameters

**Files:**
- Create: `pytest.ini`, `sim/__init__.py`, `sim/params.py`, `tests/sim/__init__.py`
- Test: `tests/sim/test_sim_params.py`

**Interfaces:**
- Consumes: `driver.params.Params`, `driver.params._estimated_calibration`, `driver.params._check`, `driver.params._is_number`
- Produces: `SimParams` dataclass with exactly these fields and defaults:
  car `wheelbase_cm=7.0, max_steer_deg=30.0, camera_to_rear_axle_cm=4.0, steer_rate_deg_s=300.0, steer_offset_max_deg=1.5, max_speed_cm_s=150.0, speed_tau_up_s=0.3, speed_tau_down_s=0.15, speed_noise=0.03, car_length_cm=10.0, car_width_cm=5.0`;
  timing `fps=25.0, video_delay_frames=3, command_delay_frames=1, race_seconds=60.0`;
  camera `cam_height_cm=6.0, focal_px=370.0, horizon_row=177.0`;
  drawing `texture_px_per_cm=8.0`;
  effects `effects=True, bounce_pitch_deg=0.5, bounce_roll_deg=0.7, motion_blur=0.35, brightness_jitter=0.15, vignette=0.25, jpeg_quality=60, noise_std=3.0`.
  `load_sim_params(path: str | Path | None) -> SimParams`, `save_sim_params(p: SimParams, path) -> None`.

- [ ] **Step 1: Write the failing tests**

```python
import json, math, pytest
from driver.params import Params, _estimated_calibration
from sim.params import SimParams, load_sim_params, save_sim_params

def test_car_and_camera_defaults_match_the_driver():
    s, p = SimParams(), Params()
    assert (s.wheelbase_cm, s.max_steer_deg, s.camera_to_rear_axle_cm) == \
           (p.wheelbase_cm, p.max_steer_deg, p.camera_to_rear_axle_cm)
    cal = _estimated_calibration(s.horizon_row, h_cm=s.cam_height_cm, f_px=s.focal_px)
    assert cal == p.calibration("dark_mat")

def test_round_trip(tmp_path):
    s = SimParams(max_speed_cm_s=120.0, video_delay_frames=2, effects=False)
    save_sim_params(s, tmp_path / "s.json")
    assert load_sim_params(tmp_path / "s.json") == s

@pytest.mark.parametrize("text, word", [
    ('{"max_sped_cm_s": 1}', "max_sped_cm_s"),
    ('{"max_speed_cm_s": NaN}', "max_speed_cm_s"),
    ('{"video_delay_frames": 1.5}', "video_delay_frames"),
    ('{"max_speed_cm_s": 0}', "max_speed_cm_s"),
    ('{"video_delay_frames": -1}', "video_delay_frames"),
    ('{"jpeg_quality": 101}', "jpeg_quality"),
])
def test_bad_values_name_the_key(tmp_path, text, word):
    (tmp_path / "s.json").write_text(text)
    with pytest.raises(ValueError, match=word):
        load_sim_params(tmp_path / "s.json")

def test_none_gives_defaults():
    assert load_sim_params(None) == SimParams()
```

- [ ] **Step 2: Run them to see them fail**

Run: `python -m pytest tests/sim/test_sim_params.py -q`
Expected: FAIL with `ModuleNotFoundError: No module named 'sim'`

- [ ] **Step 3: Implement `sim/params.py`, `sim/__init__.py`, `tests/sim/__init__.py`, `pytest.ini`**

Loading mirrors `driver.params.load_params`, reusing `_check`. Validation: every float field must be > 0 except `steer_offset_max_deg`, `speed_noise`, `bounce_*`, `motion_blur`, `brightness_jitter`, `vignette`, `noise_std` (≥ 0); `video_delay_frames`, `command_delay_frames` ≥ 0; `jpeg_quality` in 1..100. `pytest.ini`:

```ini
[pytest]
markers =
    slow: full closed-loop races (deselect with -m "not slow")
```

- [ ] **Step 4: Run them to see them pass**

Run: `python -m pytest tests/sim/test_sim_params.py -q`
Expected: 9 passed

- [ ] **Step 5: Commit**

```bash
git add pytest.ini sim/__init__.py sim/params.py tests/sim/__init__.py tests/sim/test_sim_params.py
git commit -m "feat(sim): simulation parameters with strict JSON loading

Refs #4"
```

---

### Task 2: Track geometry

**Files:**
- Create: `sim/track.py`
- Test: `tests/sim/test_track.py`

**Interfaces:**
- Consumes: nothing from earlier tasks.
- Produces:
  - `smooth_closed(control_pts: np.ndarray, step_cm: float = 1.0) -> np.ndarray` — periodic Catmull-Rom through the control points (N, 2) in cm, resampled every `step_cm` along the curve; returns (M, 2) with no repeated last point.
  - `@dataclass class Track`: `name: str`, `points: np.ndarray` (M, 2) cm resampled centerline, `widths: np.ndarray` (M,) cm, `style: str` (`"white_paper"` | `"dark_mat"`), `sheet_cm: tuple[float, float]` (width, height of the paper/mat; the centerline lies inside `[0, w] × [0, h]`), `floor: str` (`"dark_mat"` | `"tiles"` | `"wood"`; what is around the sheet), `line_cm: float = 1.0` (edge line width).
  - `Track.length -> float` (cm, closed loop); `Track.s -> np.ndarray` (M,) arc length of each point; both computed in `__post_init__` from `points`, so a `Track` can also be built directly from already-dense points.
  - `Track.pose_at(s: float) -> tuple[float, float, float]` → (x, y, heading rad), s taken modulo length.
  - `Track.locate(p: (x, y), hint: int | None = None, window_cm: float = 40.0) -> tuple[int, float, float]` → (index, s, signed lateral cm, + = right of the travel direction). With `hint`, searches only points within ± `window_cm` of arc length around `hint`; without, searches all.
  - `Track.half_width_at(index: int) -> float`.
  - `Track.from_control_points(name, control_pts, width_cm: float | np.ndarray, style, sheet_cm, floor, line_cm=1.0) -> Track` (a width array is given per control point and interpolated along the curve).
  - `Track.to_json(path)`, `Track.from_json(path) -> Track`. JSON keys: `name, style, floor, sheet_cm, line_cm, width_cm` (number or list per control point), `control_points` ([[x, y], ...]).
  - `oval_track(sheet_cm=(84.1, 118.9), width_cm=20.0, margin_cm=6.0) -> Track` — an ellipse filling the sheet minus `width/2 + margin`, style `white_paper`, floor `tiles`, name `"oval"`.

- [ ] **Step 1: Write the failing tests**

```python
import math, numpy as np, pytest
from sim.track import Track, smooth_closed, oval_track

def square(n=40):
    return np.array([[0, 0], [100, 0], [100, 100], [0, 100]], float)

def test_smooth_closed_passes_through_control_points_and_is_evenly_spaced():
    pts = smooth_closed(square(), step_cm=1.0)
    d = np.linalg.norm(np.diff(np.vstack([pts, pts[:1]]), axis=0), axis=1)
    assert np.allclose(d, 1.0, atol=0.05)
    for c in square():
        assert np.min(np.linalg.norm(pts - c, axis=1)) < 0.6

def test_circle_length_and_pose():
    a = np.linspace(0, 2 * math.pi, 24, endpoint=False)
    t = Track.from_control_points("c", np.c_[50 + 40 * np.cos(a), 60 + 40 * np.sin(a)], 20.0,
                                  "white_paper", (100, 120), "tiles")
    assert t.length == pytest.approx(2 * math.pi * 40, rel=0.01)
    x, y, h = t.pose_at(0.0)
    assert (x, y) == pytest.approx((90, 60), abs=0.5)
    assert math.sin(h) == pytest.approx(1.0, abs=0.02)      # y-down: counter-clockwise in math = moving +y

def test_locate_gives_signed_lateral_offset():
    t = oval_track()
    x, y, h = t.pose_at(50.0)
    right = np.array([-math.sin(h), math.cos(h)])
    i, s, lat = t.locate(np.array([x, y]) + 5 * right)
    assert s == pytest.approx(50.0, abs=1.0) and lat == pytest.approx(5.0, abs=0.2)

def test_locate_with_hint_ignores_a_close_neighbouring_section():
    # hairpin: two straights 30 cm apart; a point on the second one, hint on the first
    ctrl = np.array([[20, 20], [20, 100], [35, 115], [50, 100], [50, 20], [35, 5]], float)
    t = Track.from_control_points("hp", ctrl, 10.0, "white_paper", (80, 130), "tiles")
    i0, s0, _ = t.locate(np.array([20.0, 60.0]))
    i, s, lat = t.locate(np.array([48.0, 60.0]), hint=i0, window_cm=20.0)
    assert abs(s - s0) <= 20.5                      # stayed near the hint, did not jump
    assert abs(lat) > 20                             # and reports the point as far off

def test_json_round_trip(tmp_path):
    t = oval_track(width_cm=25.0)
    t.to_json(tmp_path / "o.json")
    u = Track.from_json(tmp_path / "o.json")
    assert u.name == t.name and u.style == t.style and u.sheet_cm == t.sheet_cm
    assert np.allclose(u.points, t.points) and np.allclose(u.widths, t.widths)

def test_oval_fits_the_sheet():
    t = oval_track(width_cm=30.0)
    w, h = t.sheet_cm
    assert t.points[:, 0].min() >= 15 and t.points[:, 0].max() <= w - 15
    assert t.points[:, 1].min() >= 15 and t.points[:, 1].max() <= h - 15
```

- [ ] **Step 2: Run them to see them fail**

Run: `python -m pytest tests/sim/test_track.py -q`
Expected: FAIL with `ModuleNotFoundError: No module named 'sim.track'`

- [ ] **Step 3: Implement `sim/track.py`**

Catmull-Rom (centripetal or uniform; uniform is fine) sampled densely (e.g. 50 samples per segment), then resampled by arc length with `np.interp`. `locate`: distance to every candidate point, take the nearest, refine on the two adjacent segments by projection; sign from the cross product with the local tangent in the y-down frame (right = (−sin θ, cos θ)). Window by arc length must wrap around the start.

- [ ] **Step 4: Run them to see them pass**

Run: `python -m pytest tests/sim/test_track.py -q`
Expected: 6 passed

- [ ] **Step 5: Commit**

```bash
git add sim/track.py tests/sim/test_track.py
git commit -m "feat(sim): track centerline geometry, locate and JSON

Refs #4"
```

---

### Task 3: Random A0 track generator

**Files:**
- Create: `sim/generate.py`
- Test: `tests/sim/test_generate.py`

**Interfaces:**
- Consumes: `Track`, `Track.from_control_points`, `smooth_closed`, `oval_track` (Task 2).
- Produces: `A0_CM = (84.1, 118.9)`; `MIN_RADIUS_CM = 20.0`; `generate_track(seed: int, sheet_cm=A0_CM) -> Track` named `f"random:{seed}"`; `check_track(track, min_radius_cm=MIN_RADIUS_CM, gap_cm=6.0) -> list[str]` (empty = drivable; otherwise human-readable problems; the off-sheet problem text contains the word "sheet").

`check_track` rules: (1) every point at least `half width + 3 cm` inside the sheet; (2) curvature (circle through points i−5, i, i+5) never above `1 / min_radius_cm`; (3) any two points more than `π · max width` apart along the track are at least `max width + gap_cm` apart in space (no crossing, sections do not touch).

Generator (Claude's call within the spec): pick width W uniform 15–30 cm and a smooth variation (two random sinusoids along s, total ≤ ±15 %); pick 5–10 control points at sorted random angles around the sheet centre with radii 0.45–1.0 of the usable half-size (sheet minus W/2 + 3 cm), random portrait/landscape orientation of the shape; build, `check_track`; retry with the same generator up to 200 times; if nothing passes, fall back to `oval_track` with that W (still seeded, still valid). Style `white_paper` with probability 0.8 else `dark_mat`; floor one of `dark_mat`, `tiles`, `wood` uniformly. `line_cm` uniform 0.6–1.5.

- [ ] **Step 1: Write the failing tests**

```python
import numpy as np
from sim.generate import generate_track, check_track, A0_CM
from sim.track import oval_track

def test_many_seeds_are_drivable():
    for seed in range(40):
        t = generate_track(seed)
        assert check_track(t) == [], (seed, check_track(t))
        assert t.sheet_cm == A0_CM

def test_same_seed_same_track_and_seeds_differ():
    a, b, c = generate_track(7), generate_track(7), generate_track(8)
    assert np.array_equal(a.points, b.points) and a.style == b.style
    assert not (len(a.points) == len(c.points) and np.allclose(a.points, c.points))

def turns_both_ways(t):
    d = np.diff(np.vstack([t.points, t.points[:1]]), axis=0)
    cross = d[:-1, 0] * d[1:, 1] - d[:-1, 1] * d[1:, 0]
    return (cross > 1e-3).any() and (cross < -1e-3).any()

def test_widths_and_styles_cover_the_ranges():
    ts = [generate_track(s) for s in range(60)]
    widths = np.concatenate([t.widths for t in ts])
    assert widths.min() >= 15 * 0.85 - 1e-6 and widths.max() <= 30 * 1.15 + 1e-6
    share_paper = np.mean([t.style == "white_paper" for t in ts])
    assert 0.6 <= share_paper <= 0.95
    assert sum(turns_both_ways(t) for t in ts) >= 5          # not all ovals: some S-bends

def test_check_track_catches_a_track_off_the_sheet():
    t = oval_track(sheet_cm=(84.1, 118.9), width_cm=20.0)
    t.points = t.points + np.array([30.0, 0.0])
    assert any("sheet" in p for p in check_track(t))
```

- [ ] **Step 2: Run them to see them fail**

Run: `python -m pytest tests/sim/test_generate.py -q`
Expected: FAIL with `ModuleNotFoundError: No module named 'sim.generate'`

- [ ] **Step 3: Implement `sim/generate.py`** as described above.

- [ ] **Step 4: Run them to see them pass**

Run: `python -m pytest tests/sim/test_generate.py -q`
Expected: 4 passed (allow up to ~20 s)

- [ ] **Step 5: Commit**

```bash
git add sim/generate.py tests/sim/test_generate.py
git commit -m "feat(sim): random drivable tracks on an A0 sheet

Refs #4"
```

---

### Task 4: Drawing the floor texture

**Files:**
- Create: `sim/draw.py`
- Test: `tests/sim/test_draw.py`

**Interfaces:**
- Consumes: `Track` (Task 2).
- Produces: `@dataclass Texture`: `image: np.ndarray` (BGR uint8), `ppc: float`, `origin_cm: tuple[float, float]` (world cm of pixel (0, 0)), `floor_bgr: tuple[int, int, int]` (colour used for anything outside the image). `Texture.world_to_px(xy: np.ndarray) -> np.ndarray`. `render_texture(track: Track, ppc: float = 8.0, seed: int = 0) -> Texture`.

Layout: the image covers the sheet plus a 60 cm border of floor on every side (`origin_cm = (-60, -60)`). Floors: `dark_mat` (the mat's sand/grass/asphalt look, no lines), `tiles` (light grey with darker grout every 30 cm), `wood` (brown with grain). Styles:
- `white_paper`: the sheet rectangle in off-white (tint varies by seed); road = paper; two edge lines at ±w/2 and a dashed centre line, colour black (or, with probability 0.25, blue/red/green marker), thickness `track.line_cm` varying ±30 % along the line, positions wobbling by a smooth random offset of up to 0.3 cm; dashes 4–8 cm long with 4–8 cm gaps, varying per dash; faint creases (a few light-grey lines across the sheet).
- `dark_mat`: everything inside the sheet outside the road is sand (orange) with patches of grass (green); road asphalt blue-grey `(64, 52, 45)` BGR; white edge lines; white dashes 6 cm / 6 cm; red/white curbs 3 cm wide just outside the edge line where curvature > 1/60 cm⁻¹ on the outer side; a checkered start line at s = 0; chevrons (">>") at two random places on straights; three crossing stripes at one random place; soft fold shading (a few wide, low-contrast bands).

Exact colours and sizes beyond these are the builder's (match the reference videos by eye).

- [ ] **Step 1: Write the failing tests**

```python
import numpy as np
from sim.draw import render_texture
from sim.track import oval_track
from sim.generate import generate_track

def sample(tex, xy):
    c, r = np.round(tex.world_to_px(np.array([xy], float))[0]).astype(int)
    return tex.image[r, c].astype(int)

def test_white_paper_has_dark_edge_lines_on_white_road():
    t = oval_track(width_cm=20.0)
    tex = render_texture(t, ppc=8.0, seed=1)
    x, y, h = t.pose_at(30.0)
    right = np.array([-np.sin(h), np.cos(h)])
    road = sample(tex, np.array([x, y]) + 5 * right)            # between centre and edge
    edge = sample(tex, np.array([x, y]) + 10 * right)           # on the right edge line
    assert road.mean() > 180 and road.mean() - edge.mean() > 80

def test_dark_mat_has_light_lines_on_dark_road():
    t = generate_track(3); t.style = "dark_mat"
    tex = render_texture(t, ppc=8.0, seed=1)
    i = len(t.points) // 3
    x, y, h = t.pose_at(t.s[i])
    right = np.array([-np.sin(h), np.cos(h)])
    road = sample(tex, np.array([x, y]) + 0.25 * t.widths[i] * right)
    edge = sample(tex, np.array([x, y]) + 0.5 * t.widths[i] * right)
    assert road.mean() < 100 and edge.mean() - road.mean() > 80

def test_same_seed_same_texture():
    t = oval_track()
    assert np.array_equal(render_texture(t, 4.0, 5).image, render_texture(t, 4.0, 5).image)

def test_texture_covers_sheet_and_border():
    t = oval_track()
    tex = render_texture(t, ppc=4.0)
    assert tex.image.shape[1] == round((84.1 + 120) * 4) and tex.origin_cm == (-60.0, -60.0)
```

- [ ] **Step 2: Run them to see them fail**

Run: `python -m pytest tests/sim/test_draw.py -q`
Expected: FAIL with `ModuleNotFoundError: No module named 'sim.draw'`

- [ ] **Step 3: Implement `sim/draw.py`.** Draw with `cv2.polylines`/`fillPoly` using `cv2.LINE_AA` and the `shift` argument (sub-pixel), offsetting the centerline along its normal for edges, dashes and curbs.

- [ ] **Step 4: Run them to see them pass**

Run: `python -m pytest tests/sim/test_draw.py -q`
Expected: 4 passed

- [ ] **Step 5: Save a preview and look at it.** Write `render_texture(generate_track(s), 4.0, s)` for seeds 0–5 (a mix of both styles) as PNGs into the scratchpad and view them. Each must look like a hand-drawn A0 track or like the dark mat; fix anything that does not before committing.

- [ ] **Step 6: Commit**

```bash
git add sim/draw.py tests/sim/test_draw.py
git commit -m "feat(sim): draw white-paper and dark-mat track textures

Refs #4"
```

---

### Task 5: Traced tracks and `load_track`

**Files:**
- Create: `sim/tracks/dark_mat.json`, `sim/tracks/white_board.json`
- Modify: `sim/track.py` (add `load_track`)
- Test: `tests/sim/test_traced_tracks.py`

**Interfaces:**
- Consumes: `Track.from_json`, `oval_track` (Task 2), `generate_track`, `check_track` (Task 3), `render_texture` (Task 4).
- Produces: `load_track(name: str) -> Track` in `sim/track.py`: `"dark_mat"` / `"white_board"` → the JSON files; `"oval"` → `oval_track()`; `"random:<int>"` → `generate_track(int)`; anything else → `ValueError` listing the valid names.

Tracing (manual work, done by the implementer by looking at images):
- **Dark mat**: extract the top-down photo of the mat from page 1 of `C:\Users\Bnaya\Downloads\I2SE_Exe4.docx.pdf` (find the `/DCTDecode` image streams in the PDF bytes and save each `stream … endstream` payload as `.jpg`; no PDF library is installed). Overlay a grid, pick 15–30 control points along the road centre, check against frames of `C:\Users\Bnaya\Downloads\demo1.mp4`. Scale so the road is 32 cm wide; `style "dark_mat"`, `floor "dark_mat"`, `sheet_cm` = mat size at that scale.
- **White board**: from `C:\Users\Bnaya\Downloads\demo2.mp4` (third person) and `4.mp4`; road 18 cm; `style "white_paper"`, `floor "dark_mat"`; sheet = board size at that scale.
- Extracted images and frames stay in the scratchpad, not in git.

- [ ] **Step 1: Write the failing tests**

```python
import pytest
from sim.track import load_track
from sim.generate import check_track

@pytest.mark.parametrize("name, width", [("dark_mat", 32.0), ("white_board", 18.0)])
def test_traced_tracks_load_and_are_drivable(name, width):
    t = load_track(name)
    assert t.name == name and abs(t.widths.mean() - width) < 0.5
    assert check_track(t, min_radius_cm=15.0, gap_cm=2.0) == []   # real mats pack sections closer
    assert t.length > 300

def test_other_names():
    assert load_track("oval").name == "oval"
    assert load_track("random:3").name == "random:3"

@pytest.mark.parametrize("bad", ["moon", "random:", "random:abc"])
def test_unknown_names_are_clear_errors(bad):
    with pytest.raises(ValueError, match="dark_mat"):
        load_track(bad)
```

- [ ] **Step 2: Run them to see them fail**

Run: `python -m pytest tests/sim/test_traced_tracks.py -q`
Expected: FAIL with `ImportError: cannot import name 'load_track'`

- [ ] **Step 3: Trace the two layouts, write the JSON files, implement `load_track`.**

- [ ] **Step 4: Run the tests and compare previews.** Run: `python -m pytest tests/sim/test_traced_tracks.py -q` → Expected: 6 passed. Then render each traced texture at 2 px/cm next to its source image in the scratchpad and view them: the layout (number and order of turns, relative sizes) must match by eye.

- [ ] **Step 5: Commit**

```bash
git add sim/track.py sim/tracks/ tests/sim/test_traced_tracks.py
git commit -m "feat(sim): dark mat and white board traced from the reference footage

Refs #4"
```

---

### Task 6: Car model

**Files:**
- Create: `sim/car.py`
- Test: `tests/sim/test_car.py`

**Interfaces:**
- Consumes: `SimParams` (Task 1), `core.controls.Command`.
- Produces: `@dataclass CarState(x: float, y: float, heading: float, speed: float = 0.0, steer_deg: float = 0.0)`; `Car(sim: SimParams, state: CarState, rng: np.random.Generator)` with `.state`, `.steer_offset_deg` (drawn once: uniform ± `steer_offset_max_deg`), `step(cmd: Command, dt: float) -> CarState`; `Car.footprint() -> np.ndarray` (4, 2) world corners (rear axle at 2 cm from the back of the body, Claude's call).

Model per step (4 equal sub-steps inside `dt`): steering target `δ* = (wheel − 50)/50 · max_steer_deg + steer_offset_deg`, steer moves toward it by at most `steer_rate_deg_s · dt`; speed target `v* = speed/100 · max_speed_cm_s · (1 + speed_noise · N(0,1))` (noise drawn once per step), `v += (v* − v)(1 − exp(−dt/τ))` with `τ = speed_tau_up_s` if `v* > v` else `speed_tau_down_s`; `v ≥ 0`; then `x += v cos θ dt`, `y += v sin θ dt`, `θ += v tan δ / wheelbase · dt`.

- [ ] **Step 1: Write the failing tests**

```python
import math, numpy as np, pytest
from core.controls import Command
from sim.car import Car, CarState
from sim.params import SimParams

def car(**kw):
    s = SimParams(steer_offset_max_deg=0.0, speed_noise=0.0, **kw)
    return Car(s, CarState(0.0, 0.0, 0.0), np.random.default_rng(0))

def test_constant_wheel_drives_a_circle_of_the_expected_radius():
    c = car()
    pts = []
    for _ in range(25 * 20):
        c.step(Command(wheel=75, speed=30), 1 / 25)
        pts.append((c.state.x, c.state.y))
    pts = np.array(pts[25 * 5:])                         # after steering and speed settled
    centre = pts.mean(axis=0)
    r = np.linalg.norm(pts - centre, axis=1).mean()
    assert r == pytest.approx(7.0 / math.tan(math.radians(15.0)), rel=0.05)
    assert centre[1] > 0                                  # turning right = towards +y when heading +x

def test_steering_rate_is_limited():
    c = car()
    c.step(Command(wheel=100, speed=0), 1 / 25)
    assert c.state.steer_deg == pytest.approx(300.0 / 25, abs=1e-6)

def test_speed_approaches_target_with_time_constant():
    c = car()
    for _ in range(7):                                    # 0.28 s
        c.step(Command(wheel=50, speed=100), 1 / 25)
    assert c.state.speed == pytest.approx(150 * (1 - math.exp(-0.28 / 0.3)), rel=0.03)

def test_braking_is_faster_than_speeding_up_and_never_reverses():
    c = car()
    for _ in range(50): c.step(Command(wheel=50, speed=100), 1 / 25)
    for _ in range(4): c.step(Command(wheel=50, speed=0), 1 / 25)
    assert 0.0 <= c.state.speed < 150 * math.exp(-0.16 / 0.15) * 1.05

def test_seeded_steering_offset():
    s = SimParams()
    a = Car(s, CarState(0, 0, 0), np.random.default_rng(4)).steer_offset_deg
    b = Car(s, CarState(0, 0, 0), np.random.default_rng(4)).steer_offset_deg
    assert a == b and abs(a) <= s.steer_offset_max_deg
```

- [ ] **Step 2: Run them to see them fail**

Run: `python -m pytest tests/sim/test_car.py -q`
Expected: FAIL with `ModuleNotFoundError: No module named 'sim.car'`

- [ ] **Step 3: Implement `sim/car.py`** as described.

- [ ] **Step 4: Run them to see them pass**

Run: `python -m pytest tests/sim/test_car.py -q`
Expected: 5 passed

- [ ] **Step 5: Commit**

```bash
git add sim/car.py tests/sim/test_car.py
git commit -m "feat(sim): kinematic bicycle car with steering rate and speed lag

Refs #4"
```

---

### Task 7: Camera render

**Files:**
- Create: `sim/camera.py`, `sim/assets/backdrop.jpg`
- Test: `tests/sim/test_camera.py`

**Interfaces:**
- Consumes: `SimParams` (Task 1), `Texture` (Task 4), `CarState` (Task 6), `core.controls.FRAME_WIDTH/FRAME_HEIGHT`.
- Produces: `Camera(sim: SimParams, texture: Texture, rng: np.random.Generator, backdrop: np.ndarray | None = None)` (None = load `sim/assets/backdrop.jpg`); `Camera.render(state: CarState) -> np.ndarray` (360, 640, 3) BGR uint8; `Camera.clean(state) -> np.ndarray` (same without any effects, used by tests).

Render (per the spec): precompute once, for every pixel with row > horizon + 0.5, the floor point (forward Z, lateral X) via the Global Constraints formula, capping Z at 600 cm; per frame move it to world with the camera ground point and heading, convert with `texture.world_to_px`, `cv2.remap` (INTER_LINEAR, `BORDER_CONSTANT` with `texture.floor_bgr`). Above the horizon: the backdrop strip, 360° wide (`round(360 / hfov · 640)` px, hfov = 2·atan(320 / f)), shifted by heading, with a 6-row blend at the horizon. Backdrop asset: the upper part (rows above the horizon) of a 1920×1080 frame of `C:\Users\Bnaya\Downloads\2026110811243200.mp4` without people, resized to 640 wide, mirrored and tiled to the 360° width; saved as JPEG ≤ 150 kB.

Effects (only when `sim.effects`), in this order: bounce (pitch shifts the image by `focal_px · tan(pitch)` rows, roll rotates about the image centre; both drawn each frame from N(0, σ) with σ = `bounce_*_deg · (0.5 + speed / max_speed)`), applied as one `cv2.warpAffine` with `BORDER_REFLECT`; motion blur (blend with the previous rendered frame, weight `motion_blur · speed / max_speed`); brightness (one factor per race, uniform 1 ± `brightness_jitter`); vignette (corner darkening `vignette`); Gaussian noise `noise_std`; JPEG round trip at `jpeg_quality`.

Floor-only texture sampling filtering against far-dash shimmer is the builder's choice (spec: "Left to the builder").

- [ ] **Step 1: Write the failing tests**

```python
import numpy as np, pytest
from driver.driver import Driver
from driver.lane import Confidence
from driver.params import Params
from sim.camera import Camera
from sim.car import CarState
from sim.draw import render_texture
from sim.params import SimParams
from sim.track import Track

def straight(width=30.0):
    """A stadium: left straight x = 100 from y = 400 up to y = 100, then around."""
    up = np.c_[np.full(300, 100.0), np.linspace(400, 100, 300, endpoint=False)]
    a = np.linspace(np.pi, 2 * np.pi, 314, endpoint=False)
    top = np.c_[200 + 100 * np.cos(a), 100 + 100 * np.sin(a)]
    down = np.c_[np.full(300, 300.0), np.linspace(100, 400, 300, endpoint=False)]
    bottom = np.c_[200 + 100 * np.cos(a - np.pi), 400 + 100 * np.sin(a - np.pi)]
    pts = np.vstack([up, top, down, bottom])
    return Track("long", pts, np.full(len(pts), width), "white_paper", (400, 600), "tiles")

def drive_straight(lateral_cm, width=30.0):
    t = straight(width)
    cam = Camera(SimParams(effects=False), render_texture(t, 4.0, 0), np.random.default_rng(0))
    d = Driver(Params(), "dark_mat")
    state = CarState(100.0 + lateral_cm, 400.0, -np.pi / 2)        # heading -y, on the left straight
    for k in range(5):
        r = d.step(cam.clean(state), k / 25)
    return r

def test_driver_sees_a_centred_straight_road():
    r = drive_straight(0.0)
    assert r.confidence != Confidence.LOST
    assert abs(r.center_offset) < 0.03
    assert r.lane.road_width_cm == pytest.approx(30.0, rel=0.08)

def test_driver_sees_the_car_shifted_right():
    r = drive_straight(5.0)                         # car 5 cm right of centre -> lane centre to the left
    assert r.center_offset < -0.05

def test_frame_shape_and_effects_change_pixels_deterministically():
    t = straight()
    tex = render_texture(t, 4.0, 0)
    s = CarState(100.0, 400.0, -np.pi / 2, speed=100.0)
    a = Camera(SimParams(), tex, np.random.default_rng(1)).render(s)
    b = Camera(SimParams(), tex, np.random.default_rng(1)).render(s)
    c = Camera(SimParams(), tex, np.random.default_rng(1)).clean(s)
    assert a.shape == (360, 640, 3) and a.dtype == np.uint8
    assert np.array_equal(a, b) and not np.array_equal(a, c)

def test_looking_off_the_texture_shows_floor_not_black():
    t = straight()
    tex = render_texture(t, 4.0, 0)
    far_away = CarState(-200.0, -200.0, -np.pi * 3 / 4)        # beyond the texture corner, facing out
    f = Camera(SimParams(effects=False), tex, np.random.default_rng(0)).clean(far_away)
    below = f[200:, :].reshape(-1, 3)
    assert np.all(np.abs(below.astype(int) - np.array(tex.floor_bgr)).max(axis=1) <= 40)

def test_render_is_fast_enough():
    import time
    t = straight(); tex = render_texture(t, 4.0, 0)
    cam = Camera(SimParams(), tex, np.random.default_rng(0))
    s = CarState(100.0, 400.0, -np.pi / 2, speed=80.0)
    cam.render(s)
    t0 = time.perf_counter()
    for _ in range(20): cam.render(s)
    assert (time.perf_counter() - t0) / 20 < 0.015              # spec target 5 ms; lenient for CI noise
```

- [ ] **Step 2: Run them to see them fail**

Run: `python -m pytest tests/sim/test_camera.py -q`
Expected: FAIL with `ModuleNotFoundError: No module named 'sim.camera'`

- [ ] **Step 3: Cut the backdrop, implement `sim/camera.py`.**

- [ ] **Step 4: Run them to see them pass, and print the real render time**

Run: `python -m pytest tests/sim/test_camera.py -q` → Expected: 5 passed.
Then time 200 `render` calls in a one-off script and note the ms per frame in the ledger (target ≤ 5 ms).

- [ ] **Step 5: Look at it.** Save `render` frames from the dark mat and from a white-paper random track (car on the centerline, mid-straight and mid-turn) to the scratchpad next to a real frame from `2026110811243200.mp4` / `4.mp4`, and view them. Horizon height, road width at the bottom of the frame and the backdrop must look like the real frames.

- [ ] **Step 6: Commit**

```bash
git add sim/camera.py sim/assets/backdrop.jpg tests/sim/test_camera.py
git commit -m "feat(sim): FPV camera render with backdrop and realism effects

Refs #4"
```

---

### Task 8: Shared recording

**Files:**
- Create: `driver/recording.py`
- Modify: `drive.py` (use `Recorder` instead of its own writers and CSV loop)
- Test: `tests/test_recording.py` (and the existing `tests/test_drive_cli.py` must still pass unchanged)

**Interfaces:**
- Consumes: `driver.overlay.draw`, `core.controls.CSV_COLUMNS`, `csv_row`, `driver.driver.DriveResult`.
- Produces: `Recorder(out_dir: str | Path, stem: str, fps: float, frame_size: tuple[int, int], original: bool = False)` — opens `<stem>_overlay.mp4`, `<stem>.csv` and, when `original`, `<stem>_original.mp4`; `Recorder.write(frame: np.ndarray, result: DriveResult, t: float, index: int) -> np.ndarray` (writes the original frame if enabled, the overlay frame, and the CSV row; returns the overlay frame so callers can show it); `Recorder.close()`; usable as a context manager.

Module docstring: file output for runners (`drive.py`, the simulator); `Driver` itself still knows nothing about files. The debug video stays in `drive.py`.

- [ ] **Step 1: Write the failing test**

```python
import csv, cv2, numpy as np
from core.controls import Command
from driver.driver import DriveResult
from driver.lane import Confidence, LaneEstimate
from driver.recording import Recorder

def result(offset):
    lane = LaneEstimate(np.zeros((0, 2)), Confidence.DASHES, offset, (0.0, 25.0), 0.0, 30.0)
    return DriveResult(Command(55, 60), np.array([[320, 350], [330, 200]], float), offset,
                       Confidence.DASHES, np.zeros((400, 320, 3), np.uint8), lane)

def test_writes_original_overlay_and_csv(tmp_path):
    frame = np.full((360, 640, 3), 90, np.uint8)
    with Recorder(tmp_path, "race", 25.0, (640, 360), original=True) as rec:
        for i in range(10):
            shown = rec.write(frame, result(0.1 if i % 2 else None), i / 25, i)
    assert shown.shape == frame.shape and not np.array_equal(shown, frame)
    rows = list(csv.DictReader(open(tmp_path / "race.csv")))
    assert len(rows) == 10 and rows[0]["center_offset"] == "" and float(rows[1]["center_offset"]) == 0.1
    for name in ("race_original.mp4", "race_overlay.mp4"):
        assert int(cv2.VideoCapture(str(tmp_path / name)).get(cv2.CAP_PROP_FRAME_COUNT)) == 10

def test_no_original_video_unless_asked(tmp_path):
    with Recorder(tmp_path, "clip", 25.0, (640, 360)) as rec:
        rec.write(np.zeros((360, 640, 3), np.uint8), result(None), 0.0, 0)
    assert not (tmp_path / "clip_original.mp4").exists()
```

- [ ] **Step 2: Run it to see it fail**

Run: `python -m pytest tests/test_recording.py -q`
Expected: FAIL with `ModuleNotFoundError: No module named 'driver.recording'`

- [ ] **Step 3: Implement `driver/recording.py`; change `drive.py` to use it** (`original=False`; the input video already is the original).

- [ ] **Step 4: Run the new and the existing runner tests**

Run: `python -m pytest tests/test_recording.py tests/test_drive_cli.py -q`
Expected: 6 passed

- [ ] **Step 5: Commit**

```bash
git add driver/recording.py drive.py tests/test_recording.py
git commit -m "refactor: shared Recorder for overlay video, original video and CSV

Refs #4"
```

---

### Task 9: Race

**Files:**
- Create: `sim/race.py`
- Test: `tests/sim/test_race.py`

**Interfaces:**
- Consumes: everything above; `driver.driver.Driver`, `DriveResult`; `driver.params.Params`; `driver.recording.Recorder`.
- Produces:
  - `@dataclass StepInfo`: `index: int`, `t: float`, `frame: np.ndarray` (what the driver received, i.e. delayed), `result: DriveResult`, `command: Command` (applied to the car this step), `state: CarState`, `progress_cm: float`, `laps: int`, `off_track: bool`.
  - `@dataclass RaceResult`: `laps: int`, `progress_laps: float`, `lap_times: list[float]`, `best_lap: float | None`, `off_track: bool`, `off_track_time: float | None`, `off_track_count: int`, `frames: int`, `confidence_shares: dict[str, float]` (keys = `Confidence` names), `mean_abs_offset: float | None`.
  - `Race(track: Track, sim: SimParams | None = None, params: Params | None = None, seed: int = 0, mode: str = "headless", control: Callable[[DriveResult], Command] | None = None)` — `mode` `"headless"` or `"marshal"`; `control` overrides the command (part 2 uses it for manual driving; None = the driver's command). Builds texture (seed), camera, car at `track.pose_at(0)`, `Driver(params, "dark_mat")`.
  - `Race.step() -> StepInfo`; `Race.finished -> bool`; `Race.run(recorder: Recorder | None = None, stop_after_laps: int | None = None) -> RaceResult`; `Race.result() -> RaceResult`.

Rules (from the spec, with Claude's calls):
- Delays: frame rendered at step k reaches the driver at step k + `video_delay_frames` (before that, the first frame is repeated); a command produced at step k reaches the car at step k + `command_delay_frames` (before that, `Command.stop()`).
- Driver time `t = index / fps`.
- Progress: locate the rear axle with `hint` = last index (window 40 cm); add the arc-length change wrapped into (−L/2, L/2]. Laps = the largest `floor(progress / L)` reached so far (so reversing and re-crossing never adds a lap); the lap time is recorded when it increases. `progress_laps = max(progress, 0) / L` at the end (or at the off-track).
- Off-track per the Global Constraints, using `locate` with the hint for each footprint corner. Headless: finish immediately, `off_track_time = t`. Marshal: count it, put the car on the centerline at the located point, heading along the track, speed 0, steer 0; keep going.
- Finished when `t ≥ race_seconds`, or headless off-track, or `stop_after_laps` reached.

- [ ] **Step 1: Write the failing tests**

```python
import math, numpy as np, pytest
from core.controls import Command
from driver.params import Params
from sim.params import SimParams
from sim.race import Race
from sim.track import oval_track

QUIET = SimParams(effects=False, steer_offset_max_deg=0.0, speed_noise=0.0)

def test_delays_shift_commands_by_whole_frames():
    seen = []
    r = Race(oval_track(), SimParams(effects=False, command_delay_frames=2, speed_noise=0.0),
             control=lambda res: Command(50, 100 if not seen else 0))
    for _ in range(4):
        info = r.step(); seen.append(info.command.speed)
    assert seen == [0, 0, 100, 0]

def test_stopped_car_finishes_at_60_s_with_zero_laps():
    r = Race(oval_track(), QUIET, control=lambda res: Command.stop())
    res = r.run()
    assert res.frames == 1500 and res.laps == 0 and res.progress_laps == 0.0
    assert not res.off_track and math.isfinite(sum(res.confidence_shares.values()))

def test_straight_wheel_leaves_the_oval_and_headless_race_ends():
    r = Race(oval_track(), QUIET, control=lambda res: Command(50, 60))
    res = r.run()
    assert res.off_track and res.off_track_time < 10 and res.frames < 250

def test_marshal_mode_puts_the_car_back_and_counts():
    r = Race(oval_track(), QUIET, mode="marshal", control=lambda res: Command(50, 60))
    for _ in range(25 * 15): r.step()
    res = r.result()
    assert res.off_track_count >= 2 and not r.finished

def at(r, t, s, progress=None):
    x, y, h = t.pose_at(s)
    r.place(x, y, h, progress_cm=progress)
    return r.step()

def test_progress_wraps_forward_at_the_start_line():
    t = oval_track()
    r = Race(t, QUIET, control=lambda res: Command.stop())
    at(r, t, t.length - 1.0, progress=t.length - 1.0)        # just before the line, almost a lap
    info = at(r, t, 1.0)
    assert info.progress_cm == pytest.approx(t.length + 1.0, abs=0.5) and info.laps == 1

def test_reversing_over_the_line_does_not_add_laps():
    t = oval_track()
    r = Race(t, QUIET, control=lambda res: Command.stop())
    at(r, t, t.length - 1.0, progress=t.length - 1.0)
    at(r, t, 1.0)                                            # over the line: lap 1
    at(r, t, t.length - 1.0)                                 # back over it
    info = at(r, t, 1.0)                                     # and over again
    assert info.laps == 1 and len(r.result().lap_times) == 1

def test_same_seed_same_race():
    r1, r2 = Race(oval_track(), SimParams(), seed=3), Race(oval_track(), SimParams(), seed=3)
    for _ in range(50):
        i1, i2 = r1.step(), r2.step()
    assert np.array_equal(i1.frame, i2.frame) and i1.command == i2.command
```

`Race.place(x, y, heading, progress_cm: float | None = None)` (used by marshal mode and by tests) puts the car at a pose with speed 0 and steer 0, resets the locate hint, and, when `progress_cm` is given, sets the progress counter to it.

- [ ] **Step 2: Run them to see them fail**

Run: `python -m pytest tests/sim/test_race.py -q`
Expected: FAIL with `ModuleNotFoundError: No module named 'sim.race'`

- [ ] **Step 3: Implement `sim/race.py`.**

- [ ] **Step 4: Run them to see them pass**

Run: `python -m pytest tests/sim/test_race.py -q`
Expected: 7 passed

- [ ] **Step 5: Commit**

```bash
git add sim/race.py tests/sim/test_race.py
git commit -m "feat(sim): race loop with delays, laps, off-track and marshal mode

Refs #4"
```

---

### Task 10: Closed loop, CLI and docs

**Files:**
- Create: `sim/run.py`, `tests/sim/test_closed_loop.py`, `tests/sim/test_run_cli.py`, `docs/images/sim_vs_real.jpg`
- Modify: `README.md` (repository layout + a short "Simulator (engine)" section), possibly `driver/*` under the Global Constraints rules
- Test: as above

**Interfaces:**
- Consumes: `Race`, `RaceResult` (Task 9), `load_track` (Task 5), `load_sim_params` (Task 1), `driver.params.load_params`, `Recorder` (Task 8).
- Produces: `python -m sim.run --track NAME [--seed N] [--params P.json] [--sim-params S.json] [--seconds 60] [--record] [--out-dir output]`. Prints one result line: `laps 3 (3.42), best lap 15.8 s, off-track no, BOTH_EDGES 40% DASHES 35% ONE_EDGE 20% LOST 5%, 1500 frames in 41.2 s`. Errors (bad track name, bad JSON) → `error: ...` on stderr, exit 2. `--record` writes `<track>_<seed>_original.mp4`, `_overlay.mp4`, `.csv` (track name with `:` replaced by `_`). `main(argv=None) -> int`.

- [ ] **Step 1: Write the failing tests**

```python
# tests/sim/test_closed_loop.py
import pytest
from sim.params import SimParams
from sim.race import Race
from sim.track import load_track

@pytest.mark.slow
@pytest.mark.parametrize("name", ["dark_mat", "white_board", "oval"])
def test_default_driver_completes_a_lap_without_leaving_the_track(name):
    res = Race(load_track(name), SimParams(), seed=0).run(stop_after_laps=1)
    assert res.laps == 1 and not res.off_track, res
```

```python
# tests/sim/test_run_cli.py
import csv, subprocess, sys, pathlib
ROOT = pathlib.Path(__file__).parents[2]

def run(*a):
    return subprocess.run([sys.executable, "-m", "sim.run", *a], cwd=ROOT, capture_output=True, text=True)

def test_short_recorded_race(tmp_path):
    res = run("--track", "oval", "--seconds", "2", "--record", "--out-dir", str(tmp_path))
    assert res.returncode == 0, res.stderr
    assert "laps" in res.stdout and "off-track" in res.stdout
    rows = list(csv.DictReader(open(tmp_path / "oval_0.csv")))
    assert len(rows) == 50 and list(rows[0]) == ["time", "frame", "wheel", "speed", "center_offset"]
    assert (tmp_path / "oval_0_original.mp4").exists() and (tmp_path / "oval_0_overlay.mp4").exists()

def test_bad_inputs_are_clean_errors(tmp_path):
    (tmp_path / "p.json").write_text('{"stear_gain": 1}')
    for args, word in ((["--track", "moon"], "moon"), (["--track", "random:abc"], "random:abc"),
                       (["--track", "oval", "--params", str(tmp_path / "p.json")], "stear_gain")):
        res = run(*args, "--seconds", "1")
        assert res.returncode == 2 and word in res.stderr and "Traceback" not in res.stderr
```

- [ ] **Step 2: Run them to see them fail**

Run: `python -m pytest tests/sim/test_run_cli.py tests/sim/test_closed_loop.py -q`
Expected: FAIL (no `sim.run`; closed loop may fail or pass, record which)

- [ ] **Step 3: Implement `sim/run.py`.**

- [ ] **Step 4: Make the closed loop pass.** Run `python -m pytest tests/sim/test_closed_loop.py -q` and, for any failure, `python -m sim.run --track NAME --record` and watch the overlay video to find why. Allowed fixes: bugs in `sim/` (test first); driver bugs or driver default changes under the Global Constraints rules (for default changes, re-run `drive.py` on the four FPV videos and compare the confidence shares with the README table; they must not get worse). Not allowed: weakening effects or delays below the `SimParams` defaults. If still failing after that, mark the failing case `xfail(strict=True, reason=...)`, note it in the ledger, and raise it with the user (a new issue needs their approval).
Expected: 3 passed (or ledgered xfails per the rule above)

- [ ] **Step 5: Docs.** Make `docs/images/sim_vs_real.jpg`: a 2×2 grid — real dark-mat frame | simulated dark-mat frame; real `4.mp4` frame | simulated white-board frame — at similar spots, ≤ 250 kB. Run `python -m sim.run --track dark_mat` and `--track white_board` (full 60 s) and record the result lines. README: add `sim/` to the layout, and a "Simulator (engine)" section with the run command, what the result line means, the image, the two result lines, and a one-line comparison of the simulated confidence shares with the real-video table.

- [ ] **Step 6: Run the whole suite**

Run: `python -m pytest -q`
Expected: all pass (111 existing + the new ones; xfails only per Step 4)

- [ ] **Step 7: Commit**

```bash
git add sim/run.py tests/sim/test_closed_loop.py tests/sim/test_run_cli.py docs/images/sim_vs_real.jpg README.md
git commit -m "feat(sim): headless race CLI, closed-loop laps on three tracks, docs

Refs #4"
```
