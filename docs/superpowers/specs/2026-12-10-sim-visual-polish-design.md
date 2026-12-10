# Simulator visual polish: design

Issue #35. Branch `35-sim-visual-polish`.

## Intent

The simulator window looks blurry and pixelated on a laptop with Windows display
scaling at 200%. The window is drawn at 1280x720, and Windows stretches every pixel
to 2x2. The user wants the whole window to look sharp, with a few touches that make
it feel finished: bold gauge text, a wheel label that stays inside its circle, and
track cards and buttons that react to the mouse.

The user picked each change on a page of real before/after screenshots
(2026-12-10). The picks are listed under **Changes** below.

## Goals

- The window is drawn at real screen pixels, and keeps its size on the screen.
- Gauges: bold labels, the wheel label inside its circle, smooth edges.
- Track cards and buttons react to the mouse.
- One font, a semi-transparent background on the top chips, soft shadows under
  the cards, and a sharp yellow line in the window.

## Non-goals

- The camera image keeps its 640x360 resolution, the same as the car's camera.
  Making it sharper would make the simulator less like the real video.
- Recordings (V) and the CSV do not change. Only the window changes.
- No new screens, no new controls, no layout changes beyond what is listed here.

## Anti-goals

- The race must not slow down. The budget is 50 ms per frame at 20 fps. Measured
  in the spike: sim tick 25 ms, drawing 17 ms at 2560x1440 (6 ms at 1280x720).
- Tests must not depend on the display scale of the machine that runs them.
- Nothing may change on a screen without scaling (scale 1): the same
  1280x720 window, only with the polish.

## Approaches (sharpness)

1. **Tell Windows the program handles scaling, and draw at real pixels** (picked).
   The window is 1280x720 times the display scale. Every position in `Layout`
   and `PickerLayout` is already scaled by `u = h / 720`, so the drawing code
   needs no rework.
2. Keep 1280x720 and only smooth the edges. Windows still stretches the window,
   so it stays blurry. Dropped.
3. Real pixels at 1280x720. The window would be half its size on the screen.
   Dropped.

## Changes (picked by the user)

| # | Change | Pick |
|---|--------|------|
| 1 | Real pixels (DPI aware) | yes |
| 2 | Gauges: bold, wheel label inside, smooth edges | A, without tick marks |
| 3 | Card under the mouse lifts | A: it gets brighter (the user first picked C, then dropped the dimming of the other cards) |
| 4 | Buttons react to the mouse | yes |
| 5 | One font (Segoe UI) | yes |
| 6 | Semi-transparent top chips | yes |
| 7 | Soft shadow under cards | yes |
| 8 | Yellow line and steering dot drawn after scaling | yes |
| 9 | The window can be resized by dragging | yes (asked for after the page) |
| 10 | The selected card: a thin smooth yellow ring 3u outside the card, 2.5u wide (was a 4u border on the card's edge) | yes (asked for after the page) |

## Design

### Shared look (new `sim/look.py`)

`sim/broadcast.py` and `sim/picker_view.py` each define the same colours. They move
to one module, with the font list (`FONTS`, Segoe UI first) and the new drawing
helpers:

- `smooth_round_rect(size, radius, rgba)` gives a rounded rectangle with smooth
  corners. It is drawn 4x larger and scaled down, and cached by its arguments.
  It is used for cards, buttons, chips, panels and dialogs.
- `shadow(size, radius, blur)` gives a soft shadow: a blurred rounded rectangle
  (cv2.GaussianBlur on its alpha), cached.
- `Hover` holds an animation value from 0 to 1 per key (a card index or a button
  name). `update(target_key, dt)` moves the hovered key toward 1 and the others
  toward 0, at full speed in `HOVER_S = 0.1` s. `value(key)` returns that key's
  value, and `any()` returns the largest value. It is pure logic, and tested.

### Display scale (new, in `sim/look.py` or `sim/display.py`)

- `display_scale()`: on Windows, make the process per-monitor DPI aware
  (`SetProcessDpiAwareness(2)`, falling back to `SetProcessDPIAware`) and return
  `GetDpiForSystem() / 96`. Elsewhere, or when the call fails, return 1.0.
  It must run before `pygame.display.set_mode`.
- `window_size(base, scale, screen)` (pure, tested) returns `base * scale`,
  shrunk keeping 16:9 to fit inside 92% of the screen's width and 85% of its height
  (room for the title bar and taskbar), and never smaller than `base`
  when the screen allows it.
- `run_app` and `run_window` take `size=None`, which means "work it out". An
  explicit size, as in the tests, is used as given and skips the DPI call.

### Gauges (`sim/broadcast.py`, `_draw_gauges`)

As in the spike's version A (no ticks):

- The faces, the arc and the wheel are drawn 4x on a transparent surface and
  scaled down (smoothscale). Text is drawn afterwards at window size.
- The arc is a filled polygon band, not `pygame.draw.arc`, which leaves gaps.
- Speed: the value is bold, 38u. The caption `SPEED` is bold, 15u, MUTED.
- Wheel: the wheel rises 12u and its radius is half the face's (was 0.6). The
  caption `WHEEL 64%` is bold, 15u, at 45u under the centre, fully inside the
  face. The spokes end at the ring and do not poke out of it.

### Track cards (`sim/picker_view.py`)

- Every frame the window passes the mouse position and the frame time. The card
  under the mouse is found with the existing `PickerLayout.hit`, and the
  picker's `Hover` is updated. There is no hover while a dialog is open.
- A card with hover value `t` is drawn `6u * t` higher, with a light added over
  it (brightness +15% at t = 1), and a shadow that grows with `t`. The other cards do not change.
- Every card has a soft resting shadow (change 7).
- The selected card has a thin yellow ring (2.5u wide, 3u outside the card, smooth), also while lifted.

### Buttons

The same `Hover` keyed by name: race, kind k, new, save, delete, yes, no on the
track screen, and menu, mode switch and menu items in the race window. A hovered
button is drawn 2u higher and brighter (+30% on dark buttons, +10% on yellow
ones). The window already knows what is under the mouse from `hit` and `click`.
Hover needs a function with no side effect, because `Layout.click` sets
`menu_index`.

### Top chips

`_chip` draws its box as PANEL at alpha 150 with smooth corners. The text stays
white and fully opaque.

### Yellow line after scaling (`driver/overlay.py`, `sim/broadcast.py`)

`draw_center(frame, result, scale=1.0)` multiplies `center_image` and
`target_image` by `scale`. `_draw_camera` first scales the frame up to the window,
then calls `draw_center(big, result, scale=w / frame_w)`. The line width and dot
size already follow the frame height. Recordings call it with the default 1.0
and do not change.

### Fonts

`Layout` uses `FONTS` (Segoe UI first) in place of `"arial"`.

### Resizing the window (change 9)

- The window opens with `pygame.RESIZABLE`, at the size from `window_size`.
- On `VIDEORESIZE` / `WINDOWSIZECHANGED` the window builds a new `Layout` and a
  new `PickerLayout` for the new size. Hover state resets, and the picker's scroll
  is kept and clamped.
- **The race keeps 16:9.** The camera image must not be stretched out of shape,
  so the race is drawn in the largest 16:9 rectangle that fits the window, centred,
  with ASPHALT bars on the sides (`stage_rect(size)`, pure and tested). The race
  draws into `screen.subsurface(stage)`, and mouse positions are moved by the
  stage's corner before `Layout.click` or hover sees them.
- **The track screen fills the whole window.** `PickerLayout` uses
  `u = min(h / 720, w / 1280)`, so text and buttons stay in proportion when the
  window is narrow or tall. The grid already scrolls.
- A minimum size of 640x360 times the scale, so the layouts never get too
  small to use. It is set on the window if pygame allows it. Otherwise the
  layouts are built for at least that size, and anything beyond the window is
  clipped.
- Caches keyed by size (smooth shapes, shadows, thumbnails) are bounded (LRU),
  because dragging makes many sizes.

## Tests

- `window_size`: scale 1 gives the base. Scale 2 on 2880x1800 gives 2560x1440.
  Scale 2 on a small screen shrinks and keeps 16:9.
- `run_window` and `run_app` with an explicit size do not call the DPI code.
- `Hover`: it goes up toward 1 in `HOVER_S`, others fall back, `any()` is the
  largest value, and a `dt` larger than `HOVER_S` clamps to 1.
- The picker: after a mouse move onto card 2, its hover value rises and the card
  is drawn higher (its top pixels show the card colour 6u above the rest).
- Gauges: the `WHEEL` caption's rect is fully inside the wheel face's circle
  (all four corners within the radius), for wheel 0, 50 and 100.
- `draw_center` with `scale=2` puts the yellow line at twice the coordinates.
- `stage_rect`: a 16:9 window gives the whole window, a wide window gives side
  bars, and a tall window gives bars above and below.
- A resize event during `run_app` rebuilds the layouts. Afterwards a click on
  the menu button, given in window coordinates, still opens the menu.
- The existing tests pass. Some read pixels at fixed spots for 1280x720 and pass
  an explicit size, so they keep working.

## Left to the builder

- Exact shadow blur and alpha values, within the look approved on the page.
- Where `display_scale` lives (`sim/look.py` or its own module).
- Whether the SDL hint `SDL_WINDOWS_DPI_AWARENESS` is used as well as the ctypes
  call, if one alone does not make SDL draw at real pixels.
- Cache sizes: by (size, radius, colour), with few distinct sizes per window.
- Check by hand, at the end: `python simulate.py`. The window should look sharp,
  stay the same size on the screen, react to the mouse and still run at 20 fps.
