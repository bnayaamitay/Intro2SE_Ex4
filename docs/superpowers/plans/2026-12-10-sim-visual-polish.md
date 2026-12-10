# Simulator Visual Polish Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** a sharp simulator window on high-DPI screens, with smooth gauges, mouse
hover on cards and buttons, one font, glass chips, card shadows, a sharp yellow line,
and a window that can be resized by dragging.

**Architecture:** a new `sim/look.py` holds the shared colours, the font list and
the pure helpers (`Hover`, `window_size`, `stage_rect`, `display_scale`, smooth
shapes, shadows, tints). `sim/broadcast.py` (race window and the app loop) and
`sim/picker_view.py` (track screen) use it. `driver/overlay.draw_center` gets a
`scale` parameter so the window can draw the line after scaling the camera up.

**Tech Stack:** Python 3, pygame 2.6 (SDL 2.28), NumPy, OpenCV, ctypes (Windows only), pytest.

**Spec:** [docs/superpowers/specs/2026-12-10-sim-visual-polish-design.md](../specs/2026-12-10-sim-visual-polish-design.md)

## Global Constraints

- Base window 1280x720. Initial size = base x display scale, fitted to 92% of the screen's width and 85% of its height, keeping 16:9.
- Minimum window = 640x360 x scale. A smaller drag snaps back to the minimum.
- The race is drawn in the largest centred 16:9 rect of the window, with ASPHALT bars. The track screen fills the window, with `u = min(h / 720, w / 1280)`.
- `HOVER_S = 0.1`. Card: lift 6u, light +15%, others -28% (times `Hover.any()`). Button: lift 2u, brightness +30% on dark and +10% on yellow.
- Gauges: version A, no ticks. Value bold 38u, `SPEED` bold 15u, `WHEEL n%` bold 15u at +45u, wheel radius 0.5r raised 12u, shapes drawn 4x and smoothscaled.
- Chips: PANEL at alpha 150, smooth corners, opaque white text.
- Font: `FONTS = "segoeui,tahoma,dejavusans,arial"` everywhere.
- Recordings (V) and the CSV do not change. `draw_center(frame, result)` with no scale behaves exactly as before.
- Tests never call the DPI code. Any explicit `size=` skips `display_scale()`.
- Commits end with `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.

## Review Focus

1. Dragging the window very small or to a strange shape (900x300, 300x900): nothing crashes, the size snaps back to the minimum, and the race stays 16:9. Test in Task 6.
2. Clicks after a resize, and clicks inside the side bars: a click on a button lands on that button, and a click on a bar does nothing. Test in Task 6.
3. Hover while a dialog (save name, delete) or the pause menu is open: nothing behind it reacts. Tests in Tasks 4 and 5.
4. The mouse outside the window (`pos=None`) or over no card: everything settles back to normal, with no dimming left over. Test in Task 4.
5. A wheel at 0% or 100% (the widest caption, `WHEEL 100%`): the caption stays inside the circle. Test in Task 3.

---

### Task 1: The shared look (`sim/look.py`)

**Files:**
- create `sim/look.py`;
- modify `sim/broadcast.py` and `sim/picker_view.py`, so they import their colours and `FONTS` from it;
- test in `tests/sim/test_look.py`.

**Interfaces (produces):**
- Colours `ASPHALT, PANEL, PANEL_2, CURB, WHITE, LANE, MUTED, INK` and `FONTS`. They are the same values as today, and both old modules re-export them by importing them.
- `HOVER_S = 0.1`. `class Hover`: `update(target: Optional[Hashable], dt: float) -> None`, `value(key) -> float` (0 when unknown), `any() -> float` (the largest value, 0 when none), and `reset()`.
- `window_size(base: Tuple[int,int], scale: float, screen: Tuple[int,int]) -> Tuple[int,int]`.
- `stage_rect(size: Tuple[int,int]) -> pygame.Rect`, the largest centred 16:9 rect.
- `display_scale() -> float`. Windows: per-monitor aware via `ctypes.windll.shcore.SetProcessDpiAwareness(2)`, falling back to `user32.SetProcessDPIAware()`, then `user32.GetDpiForSystem() / 96`. Elsewhere, or on any exception, it returns 1.0.
- `smooth_round_rect(size, radius, rgba) -> pygame.Surface` (SRCALPHA, drawn 4x then smoothscaled, `lru_cache(maxsize=256)`).
- `shadow(size, radius, blur) -> pygame.Surface` (SRCALPHA black, alpha blurred with `cv2.GaussianBlur`, the surface padded by `blur` px on every side, `lru_cache(maxsize=64)`).
- `tint(surface, rect, radius, amount: float) -> None`. With `amount > 0`, it adds `amount * 255` light inside the rounded rect (BLEND_RGB_ADD). With `amount < 0`, it multiplies by `1 + amount` (BLEND_RGB_MULT). Pixels outside the rounded corners do not change.
- `brighten(rgb, f: float) -> Tuple[int,int,int]`, which multiplies each channel by `1 + f` and clips at 255.

- [ ] Write the failing tests in `tests/sim/test_look.py`:
  - `test_window_size_scale_one_is_the_base`: `window_size((1280,720), 1.0, (1920,1080)) == (1280,720)`.
  - `test_window_size_scale_two_on_a_big_screen`: `window_size((1280,720), 2.0, (2880,1800)) == (2560,1440)`.
  - `test_window_size_shrinks_to_fit_keeping_16_9`: for `window_size((1280,720), 2.0, (1920,1080))`, `w <= 0.92*1920`, `h <= 0.85*1080`, and `abs(w/h - 16/9) < 0.01`.
  - `test_stage_rect`: `(1280,720)` gives the full window. `(1600,720)` gives `Rect(160,0,1280,720)`. `(1280,900)` gives `Rect(0,90,1280,720)`.
  - `test_hover_rises_and_falls`: `update("a", 0.05)` gives `value("a") ≈ 0.5`. Then `update("b", 0.05)` gives `value("a") ≈ 0`, `value("b") ≈ 0.5` and `any() ≈ 0.5`. A `dt` of 1.0 clamps to 1. `update(None, 1.0)` gives `any() == 0`.
  - `test_tint_keeps_the_corners`: on a grey surface, `tint(s, Rect(0,0,100,60), 20, 0.15)` brightens the centre pixel and leaves pixel (0,0) unchanged. `amount=-0.28` darkens the centre to about 72%.
  - `test_smooth_round_rect_has_soft_corners`: the corner pixel's alpha is 0, the centre's is 255, and somewhere on the corner arc there is an alpha strictly between 0 and 255.
- [ ] Run `pytest tests/sim/test_look.py -q`. Expected: FAIL, because the module is missing.
- [ ] Implement `sim/look.py`. Replace the colour constants and `FONTS` in `sim/broadcast.py` and `sim/picker_view.py` with imports from it.
- [ ] Run `pytest tests/sim -q`. Expected: all pass.
- [ ] Commit: `feat: shared look module for the simulator window`.

### Task 2: A sharp yellow line in the window

**Files:**
- modify `driver/overlay.py` and `sim/broadcast.py` (`_draw_camera`);
- test in `tests/test_overlay.py` and `tests/sim/test_broadcast.py`.

**Interfaces:**
- **Produces:** `draw_center(frame, result, scale: float = 1.0)`. It multiplies `center_image` and `target_image` by `scale` before drawing.
- **Used by:** `_draw_camera(screen, session)`. It resizes the frame to the screen size first (INTER_LINEAR), then calls `draw_center(big, result, scale=screen_w / frame_w)`.

- [ ] Write the failing tests:
  - `test_draw_center_scales_the_line` in `tests/test_overlay.py`. On a 720x1280 black frame, `draw_center(frame, result(), scale=2.0)` has yellow near (row 500..700, col 600..720), and has no yellow in rows 0..300.
  - `test_camera_line_is_drawn_at_window_size` in `tests/sim/test_broadcast.py`. After `render` at (2560,1440), the yellow pixels in any row of the bottom half form runs no wider than the line width `max(2, round(1440/120)) + 4`, not 4x a small-frame line.
- [ ] Run them. Expected: FAIL (an unexpected keyword `scale`, and a line that is too wide).
- [ ] Implement both changes.
- [ ] Run `pytest tests/test_overlay.py tests/sim/test_broadcast.py -q`. Expected: all pass.
- [ ] Commit: `feat: the window draws the lane line after scaling the camera up`.

### Task 3: Gauges, font and glass chips in the race window

**Files:**
- modify `sim/broadcast.py` (`Layout` fonts, `_draw_gauges`, `_chip`, `_draw_top`, `_draw_menu`, `_banner`);
- test in `tests/sim/test_broadcast.py`.

**Interfaces:**
- **Consumes:** `look.FONTS`, `look.smooth_round_rect`, `look.PANEL`, and the rest.
- **Produces:** `Layout.font`, `Layout.small` and `Layout.big` use `FONTS`. `Layout.caption = SysFont(FONTS, round(15*u), bold=True)` and `Layout.value = SysFont(FONTS, round(38*u), bold=True)`. `_draw_gauges(screen, session, layout) -> pygame.Rect` returns the rect of the wheel caption, for the test.

- [ ] Write the failing tests:
  - `test_wheel_caption_is_inside_the_circle`, for wheel in (0, 50, 100) and size in ((1280,720), (2560,1440)). Set `s.wanted = Command(wheel, 30)` and call `rect = _draw_gauges(...)`. All four corners of `rect` must be within `layout.wheel_gauge.w / 2` of `layout.wheel_gauge.center`.
  - `test_gauge_edges_are_smooth`: at (2560,1440), in the speed-gauge rect, the face's edge has at least 3 distinct colours along one radius line, so the edge blends into the background.
  - `test_chips_let_the_camera_show_through`: render twice, once with the camera frame black and once with it white (monkeypatch `session.last.frame`). The pixel at the inner corner of the first chip's box differs between the two.
  - `test_race_window_uses_the_shared_font`: `Layout((1280,720)).font` renders `"Lap 1"` at the same size as `pygame.font.SysFont(FONTS, 20, bold=True)`.
- [ ] Run them. Expected: FAIL (`_draw_gauges` returns None, chips are opaque, and the font is Arial).
- [ ] Implement the gauges as in the spec. Draw the faces, arc band and wheel 4x on SRCALPHA and smoothscale them. The arc band is a filled polygon. The spokes end at `rw - ring/2`. Text is drawn after the smoothscale. Draw the chips, banners, menu panel, menu items and menu button with `smooth_round_rect`, and the chips at alpha 150.
- [ ] Run `pytest tests/sim -q`. Expected: all pass.
- [ ] Commit: `feat: smooth gauges with bold labels, glass chips, one font`.

### Task 4: The track screen reacts to the mouse, with card shadows

**Files:**
- modify `sim/picker_view.py`;
- test in `tests/sim/test_picker_view.py`.

**Interfaces:**
- **Consumes:** `look.Hover`, `look.shadow`, `look.tint`, `look.brighten`, `look.smooth_round_rect`.
- **Produces:**
  - `PickerLayout.cards_hover: Hover` and `PickerLayout.buttons_hover: Hover`.
  - `PickerLayout.card_rect(i, lifted: bool = True)`. The lifted rect is moved up by `round(6*u*cards_hover.value(i))`. All the card's parts (`thumb_rect`, `kind_rects`, `new_rect`, `save_rect`, `delete_rect`) follow the lifted rect, and `hit` uses the lifted rects.
  - `PickerLayout.update_hover(picker, pos: Optional[Tuple[int,int]], dt: float) -> None`. The card target is the index whose unlifted rect, inside the grid, contains `pos`. The button target is `hit(picker, pos)` when its kind is not `"card"` or `"add"`. Both targets are None when `pos` is None or a dialog is open.
  - `PickerLayout.u = min(h/720, w/1280)`.
- **Drawing:**
  - Every card first gets `shadow`, offset down by `4u + 4u*t`.
  - A hovered card gets `tint(+0.15*t)`.
  - Every other card gets `tint(-0.28 * cards_hover.any() * (1 - t))` while any card is hovered.
  - Buttons: `_button(..., hover=t)`, drawn `2u*t` higher, with `brighten(colour, 0.3*t)` (0.1 on LANE).
  - Rounded rects use `smooth_round_rect`.

- [ ] Write the failing tests:
  - `test_hovered_card_lifts_and_brightens`. Call `layout.update_hover(p, layout.card_rect(2, lifted=False).center, 1.0)`. Then `layout.card_rect(2).top == layout.card_rect(2, lifted=False).top - round(6*layout.u)`. After rendering, the mean brightness of card 2's thumb area is higher than the same area with no hover, and card 0's is lower.
  - `test_mouse_away_settles_back`: hover card 2, then `update_hover(p, None, 1.0)`. All values are 0, and `card_rect(2) == card_rect(2, lifted=False)`.
  - `test_no_hover_behind_a_dialog`: with `p.begin_save()`, `update_hover(p, card centre, 1.0)` leaves `cards_hover.any() == 0`.
  - `test_hovered_button_is_brighter`: hover `layout.race_button.center`. Then `buttons_hover.value(("race", -1)) == 1`, and the race button's pixels are brighter than without hover.
  - `test_cards_have_a_shadow`: the pixel 3u below the centre of the bottom edge of card 0 is darker than ASPHALT.
  - `test_narrow_window_keeps_text_in_proportion`: `PickerLayout((900,720)).u == 900/1280`.
- [ ] Run them. Expected: FAIL.
- [ ] Implement.
- [ ] Run `pytest tests/sim -q`. Expected: all pass.
- [ ] Commit: `feat: track cards and buttons react to the mouse, cards cast shadows`.

### Task 5: Hover in the race window

**Files:**
- modify `sim/broadcast.py` (`Layout`, `_draw_top`, `_draw_menu`);
- test in `tests/sim/test_broadcast.py`.

**Interfaces:**
- **Produces:**
  - `Layout.hover: Hover`.
  - `Layout.hover_target(session, pos) -> Optional[Hashable]`. It returns `"menu"`, `"mode"` or `("item", i)`. When the menu is open, only the items and the menu button count. It has no side effect: unlike `click`, it does not touch `menu_index`.
  - `Layout.update_hover(session, pos, dt)`.
- **Drawing:** the hovered menu button, mode switch or menu item is drawn `2u*t` higher and brighter (+30%, or +10% on LANE).

- [ ] Write the failing tests:
  - `test_hover_target_has_no_side_effect`: with the menu open and `menu_index == 0`, `hover_target(s, layout.menu_items[2].center) == ("item", 2)`, and `s.menu_index == 0` afterwards.
  - `test_mode_switch_is_not_hovered_behind_the_menu`: with the menu open, `hover_target(s, mode_switch.center) is None`.
  - `test_hovered_menu_button_is_brighter`: after `update_hover(s, menu_button.center, 1.0)`, the button's mean pixel is brighter than without hover.
- [ ] Run them. Expected: FAIL.
- [ ] Implement.
- [ ] Run `pytest tests/sim -q`. Expected: all pass.
- [ ] Commit: `feat: buttons in the race window react to the mouse`.

### Task 6: Real pixels, resizing and the 16:9 stage

**Files:**
- modify `sim/broadcast.py` (`run_window`, `run_app`, `_race_frame`);
- tests in `tests/sim/test_broadcast.py` and `tests/sim/test_picker_view.py`.

**Interfaces:**
- **Consumes:** `look.display_scale`, `look.window_size`, `look.stage_rect`.
- **Produces:**
  - `run_window(session, size=None, max_frames=None)` and `run_app(..., size=None, ...)`. When `size` is None: `scale = display_scale()` before `pygame.init()`, then `window_size((1280,720), scale, pygame.display.get_desktop_sizes()[0])`. The minimum size is `(640*scale, 360*scale)`. With an explicit `size`, the scale is 1 and `display_scale` is never called.
  - `set_mode(size, pygame.RESIZABLE)`.
  - On `VIDEORESIZE` (or `WINDOWSIZECHANGED`): clamp to the minimum. If the size was clamped, call `set_mode` again. Then rebuild `Layout(stage.size)` and `PickerLayout(screen size)`, keeping `picker_layout.scroll`, clamped through `scroll_by(0, n)`. Then set `picker_input.layout` to the new layout.
  - `_race_frame(screen, session, layout, events, stage: pygame.Rect)`:
    - fills the bars with ASPHALT;
    - renders into `screen.subsurface(stage)`;
    - moves mouse event positions by `-stage.topleft`, and ignores clicks outside `stage`;
    - calls `layout.update_hover(session, pos-in-stage or None, dt)`.
  - The picker gets `picker_layout.update_hover(picker, pygame.mouse.get_pos() if pygame.mouse.get_focused() else None, dt)` each frame. Here `dt = clock.get_time() / 1000`.

- [ ] Write the failing tests:
  - `test_explicit_size_never_asks_for_the_display_scale`: monkeypatch `broadcast.display_scale` to raise. `run_window(Session(sim=FAST), size=(1280,720), max_frames=3)` runs.
  - `test_resize_rebuilds_the_layout_and_clicks_still_land`: script the events `[VIDEORESIZE (1600,720)]`, then a click at `(160 + menu_button.centerx, menu_button.centery)` for the menu button of `Layout((1280,720))` (the stage is offset by 160). Then `session.menu_open` is True.
  - `test_click_in_the_side_bar_does_nothing`: after the same resize, a click at `(20, 360)` leaves the menu closed and the mode unchanged.
  - `test_too_small_snaps_to_the_minimum`: a resize to (300,900) leaves `pygame.display.get_surface().get_size() == (640,360)` or larger in both dimensions, and the frame renders without an exception.
  - `test_picker_survives_a_resize`: in `run_app` with the picker showing, a resize to (900,720) followed by a click on the new `PickerLayout((900,720)).card_rect(1).center` selects card 1.
- [ ] Run them. Expected: FAIL.
- [ ] Implement. Under the dummy driver `get_desktop_sizes` exists, but it is never reached because the tests pass a size.
- [ ] Run `pytest -q`. Expected: all pass (≥ 410 + new).
- [ ] Commit: `feat: the window draws at real pixels and can be resized`.

### Task 7: Docs and the check by hand

**Files:**
- modify `README.md`: the simulator section gets one line saying the window can be resized and is drawn sharp on scaled screens. Check that the README text about the window still matches.

- [ ] Measure the drawing time at (2560,1440) as in the spike (60 renders of a reused `Layout`). Expected: under 25 ms per frame. Write the number in the ledger.
- [ ] Ask the user to run `python simulate.py` and check: sharp, same size on the screen, hover, resize, 20 fps.
- [ ] Commit: `docs: README notes the sharp, resizable window`.
