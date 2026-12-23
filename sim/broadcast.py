"""
The race broadcast window: the simulated camera fills the window, like a TV race
broadcast, with the lap chips, a mini map, a speed gauge and a steering wheel on top.

    python simulate.py                # opens on the track screen (sim/picker_view.py)
    python simulate.py --car          # the real car (sim/car_session.py)

All state and logic live in sim/session.py (or sim/car_session.py); this module only
turns keys and clicks into session actions and draws the session. A session without
a track (the real car) has no map and no lap chips.
"""

from __future__ import annotations

import math
import os
from typing import Callable, Dict, List, Optional, Tuple

os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import pygame  # noqa: E402

from driver.overlay import draw_center, state_text  # noqa: E402
from sim.picker import TrackPicker  # noqa: E402
from sim.look import (ASPHALT, BASE_SIZE, BUTTON_LIFT, BUTTON_LIGHT, BUTTON_LIGHT_DARK, BUTTON_LIGHT_ON,  # noqa: E402
                      CURB, FONTS, INK, LANE, MIN_SIZE, MUTED, PANEL, PANEL_2, SUPERSAMPLE, WHITE, Hover,
                      brighten, display_scale, round_rect, stage_rect, window_size)
from sim.picker_view import PickerInput, PickerLayout, ask_json_file, render_picker  # noqa: E402
from sim.session import MENU_ITEMS, Action, Held, Session  # noqa: E402

PICKER_FPS = 30
CHIP_ALPHA = 150          # the top chips are see-through

KEYS: Dict[int, Action] = {
    pygame.K_m: Action.TOGGLE_MODE,
    pygame.K_r: Action.RESTART,
    pygame.K_t: Action.TRACKS,
    pygame.K_v: Action.TOGGLE_RECORD,
    pygame.K_p: Action.TOGGLE_PAUSE,
    pygame.K_ESCAPE: Action.TOGGLE_MENU,
    pygame.K_UP: Action.MENU_UP,
    pygame.K_DOWN: Action.MENU_DOWN,
    pygame.K_RETURN: Action.MENU_SELECT,
    pygame.K_KP_ENTER: Action.MENU_SELECT,
    pygame.K_SPACE: Action.EMERGENCY_STOP,
    pygame.K_b: Action.PUSH,
    pygame.K_c: Action.CALIBRATE,
}

# the car: lock Auto's speed (CarSession.lock_speed), 1 = 10 % ... 9 = 90 %, 0 = 100 %, and
# "." = 5 % (since 0xFF the car already moves at 10 %, ~15 cm/s on 2026-12-16)
SPEED_KEYS: Dict[int, float] = {getattr(pygame, f"K_{d}"): (d or 10) * 10.0 for d in range(10)}
SPEED_KEYS.update({pygame.K_PERIOD: 5.0, pygame.K_KP_PERIOD: 5.0})
DIGIT_KEYS: Dict[int, int] = {getattr(pygame, f"K_{d}"): d for d in range(10)}
TYPE_GAP_S = 1.0    # a second digit this soon after the first makes a two-digit speed


class SpeedTyping:
    """Digit keys as a speed field: one digit locks 10-90 % (0 = 100 %) at once, as before, and
    a second digit within TYPE_GAP_S makes it a two-digit speed: 1 5 = 15 %, 0 7 = 7 % (to
    measure the speeds between the tens, 2026-12-20)."""

    def __init__(self) -> None:
        self._first: Optional[Tuple[int, float]] = None     # (digit, time) waiting for a second

    def key(self, digit: int, t: float) -> Optional[float]:
        """The speed to lock, or None when the second digit keeps the first's speed (1 0 = 10 %:
        locking 10 again would unlock it)."""
        if self._first is not None and t - self._first[1] <= TYPE_GAP_S:
            first = self._first[0]
            self._first = None
            pct = float(first * 10 + digit)
            return None if pct == (first or 10) * 10.0 else pct
        self._first = (digit, t)
        return (digit or 10) * 10.0
# the car: move the steering byte for straight one byte left / right (CarSession.trim_straight)
TRIM_KEYS: Dict[int, int] = {pygame.K_LEFTBRACKET: -1, pygame.K_RIGHTBRACKET: +1}

KEY_HELP = (
    ("SPACE", "stop now"),
    ("M", "auto / manual"),
    ("W / S", "faster / slower, reverse below 0"),
    ("A / D", "steer"),
    ("R", "restart"),
    ("T", "track screen"),
    ("V", "record"),
    ("P", "pause"),
    ("B", "bump the car"),
    ("C", "calibrate the camera (car)"),
    ("., 1 - 9, 0", "lock the speed at 5, 10 - 90, 100 % (car)"),
    ("[ / ]", "straight: one steering byte left / right (car)"),
    ("ESC", "this menu"),
)


def held_keys(pressed) -> Held:
    """The driving keys held down, from pygame.key.get_pressed()."""
    return Held(faster=bool(pressed[pygame.K_w]), slower=bool(pressed[pygame.K_s]),
                left=bool(pressed[pygame.K_a]), right=bool(pressed[pygame.K_d]))


class Layout:
    """Where everything goes in a window of the given size, and what a click hits."""

    def __init__(self, size: Tuple[int, int]):
        pygame.font.init()
        self.size = w, h = size
        u = h / 720
        self.u = u
        m = round(12 * u)
        self.menu_button = pygame.Rect(m, m, round(44 * u), round(36 * u))
        self.mode_switch = pygame.Rect(self.menu_button.right + m, m, round(170 * u), round(36 * u))
        self.map_box = pygame.Rect(w - m - round(0.28 * w), m, round(0.28 * w), round(0.28 * w * 0.62))
        g = round(150 * u)
        self.speed_gauge = pygame.Rect(round(16 * u), h - round(16 * u) - g, g, g)
        self.wheel_gauge = self.speed_gauge.move(g + round(16 * u), 0)
        pw, ph = round(560 * u), round(560 * u)
        self.menu_panel = pygame.Rect((w - pw) // 2, (h - ph) // 2, pw, ph)
        bh, gap = round(44 * u), round(10 * u)
        top = self.menu_panel.top + round(70 * u)
        self.menu_items: List[pygame.Rect] = [
            pygame.Rect(self.menu_panel.left + round(40 * u), top + i * (bh + gap), pw - round(80 * u), bh)
            for i in range(len(MENU_ITEMS))]
        self.font = pygame.font.SysFont(FONTS, round(20 * u), bold=True)
        self.small = pygame.font.SysFont(FONTS, round(16 * u))
        self.big = pygame.font.SysFont(FONTS, round(40 * u), bold=True)
        self.value = pygame.font.SysFont(FONTS, round(38 * u), bold=True)     # the gauge numbers
        self.caption = pygame.font.SysFont(FONTS, round(15 * u), bold=True)   # SPEED, WHEEL n%
        self._map: Optional[Tuple[object, pygame.Surface, float, np.ndarray]] = None
        self.hover = Hover()

    def hover_target(self, session: Session, pos: Tuple[int, int]):
        """What the mouse at pos is over: "menu", "mode", ("item", i) or None. Like
        click(), but changes nothing."""
        if session.menu_open:
            for i, rect in enumerate(self.menu_items[:len(session.menu_items)]):
                if rect.collidepoint(pos):
                    return ("item", i)
            return "menu" if self.menu_button.collidepoint(pos) else None
        if self.menu_button.collidepoint(pos):
            return "menu"
        return "mode" if self.mode_switch.collidepoint(pos) else None

    def update_hover(self, session: Session, pos: Optional[Tuple[int, int]], dt: float) -> None:
        """Move the hover animations dt seconds toward what is under the mouse (None:
        the mouse is outside the race)."""
        self.hover.update(self.hover_target(session, pos) if pos is not None else None, dt)

    def lifted(self, rect: pygame.Rect, key) -> Tuple[pygame.Rect, float]:
        """The rect raised by its hover, and the hover value."""
        t = self.hover.value(key)
        return rect.move(0, -round(BUTTON_LIFT * self.u * t)), t

    def click(self, session: Session, pos: Tuple[int, int]) -> Optional[Action]:
        """The action of a left click at pos, or None."""
        if session.menu_open:
            for i, rect in enumerate(self.menu_items[:len(session.menu_items)]):
                if rect.collidepoint(pos):
                    session.menu_index = i
                    return Action.MENU_SELECT
            return Action.TOGGLE_MENU if self.menu_button.collidepoint(pos) else None
        if self.menu_button.collidepoint(pos):
            return Action.TOGGLE_MENU
        if self.mode_switch.collidepoint(pos):
            return Action.TOGGLE_MODE
        return None

    def track_map(self, session: Session) -> Tuple[pygame.Surface, float, np.ndarray]:
        """The sheet of the current track from above, scaled into the map box (built
        once per race), its pixels per texture pixel, and the texture pixel at its corner."""
        if self._map is None or self._map[0] is not session.race:
            tex = session.race.camera.tex
            w_cm, h_cm = session.race.track.sheet_cm
            (x0, y0), (x1, y1) = np.round(tex.world_to_px(np.array([[0.0, 0.0], [w_cm, h_cm]]))).astype(int)
            sheet = tex.image[max(0, y0):y1, max(0, x0):x1]
            th, tw = sheet.shape[:2]
            scale = min(self.map_box.w / tw, self.map_box.h / th)
            small = cv2.resize(sheet, (max(1, round(tw * scale)), max(1, round(th * scale))),
                               interpolation=cv2.INTER_AREA)
            self._map = (session.race, _to_surface(small), scale, np.array([max(0, x0), max(0, y0)], float))
        return self._map[1], self._map[2], self._map[3]


def _to_surface(bgr: np.ndarray) -> pygame.Surface:
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    return pygame.image.frombuffer(rgb.tobytes(), (rgb.shape[1], rgb.shape[0]), "RGB")


def _chip(screen, font, text, center_x, top, u, fg=WHITE, bg=PANEL) -> pygame.Rect:
    label = font.render(text, True, fg)
    rect = label.get_rect()
    box = pygame.Rect(0, 0, rect.w + round(20 * u), rect.h + round(12 * u))
    box.midtop = (center_x, top)
    round_rect(screen, bg + (CHIP_ALPHA,), box, round(8 * u))        # the camera shows through
    screen.blit(label, label.get_rect(center=box.center))
    return box


def _clock_text(t: float, total: float) -> str:
    return f"{int(t // 60)}:{t % 60:04.1f} / {int(total // 60)}:{int(round(total)) % 60:02d}"


def _draw_camera(screen: pygame.Surface, session: Session) -> None:
    if session.last is None:
        screen.fill(ASPHALT)
        return
    frame = session.last.frame
    big = cv2.resize(frame, screen.get_size(), interpolation=cv2.INTER_LINEAR)
    w, h = screen.get_size()
    big = draw_center(big, session.last.result, scale=(w / frame.shape[1], h / frame.shape[0]))
    rgb = cv2.cvtColor(big, cv2.COLOR_BGR2RGB)
    screen.blit(pygame.image.frombuffer(rgb, screen.get_size(), "RGB"), (0, 0))   # no copy: drawn now


def _top_texts(session) -> List[str]:
    """The chips along the top: lap, best lap, exits, race clock and the driver's state (the
    real car: clock, video age and state)."""
    if session.has_track:
        best = session.best_lap
        texts = [f"Lap {session.race.laps + 1}", f"Best {best:.1f} s" if best is not None else "Best -",
                 f"Exits {session.exits}", _clock_text(session.clock, session.sim.race_seconds)]
    else:
        age = session.video_age
        texts = [f"{int(session.clock // 60)}:{session.clock % 60:04.1f}",
                 f"VIDEO {age:.2f} s" if age is not None else "VIDEO -"]
    if session.last is not None:
        texts.append(state_text(session.last.result))
    return texts


def _draw_top(screen: pygame.Surface, session: Session, layout: Layout) -> List[pygame.Rect]:
    """Draw the menu button, the mode switch and the chips; returns the chips' boxes."""
    u = layout.u
    # menu button: three lines
    b, t = layout.lifted(layout.menu_button, "menu")
    round_rect(screen, brighten(PANEL, BUTTON_LIGHT_DARK * t), b, round(8 * u))
    for i in (-1, 0, 1):
        y = b.centery + i * round(8 * u)
        pygame.draw.line(screen, WHITE, (b.left + round(12 * u), y), (b.right - round(12 * u), y), max(2, round(3 * u)))
    # Auto / Manual switch
    s, t = layout.lifted(layout.mode_switch, "mode")
    round_rect(screen, brighten(PANEL_2, BUTTON_LIGHT * t), s, s.h // 2)
    halves = (pygame.Rect(s.left, s.top, s.w // 2, s.h), pygame.Rect(s.centerx, s.top, s.w - s.w // 2, s.h))
    for rect, name, mode in ((halves[0], "Auto", "auto"), (halves[1], "Manual", "manual")):
        on = session.mode == mode
        if on:
            on_rect = rect.inflate(-round(6 * u), -round(6 * u))
            round_rect(screen, LANE, on_rect, on_rect.h // 2)
        label = layout.font.render(name, True, INK if on else MUTED)
        screen.blit(label, label.get_rect(center=rect.center))
    texts = _top_texts(session)
    widths = [layout.font.size(t)[0] + round(20 * u) for t in texts]
    gap = round(8 * u)
    x = screen.get_width() / 2 - (sum(widths) + gap * (len(widths) - 1)) / 2
    boxes = []
    for text, width in zip(texts, widths):
        boxes.append(_chip(screen, layout.font, text, round(x + width / 2), round(12 * u), u))
        x += width + gap
    if session.recording:
        pos = (layout.mode_switch.right + round(30 * u), layout.mode_switch.centery)
        pygame.draw.circle(screen, CURB, pos, round(9 * u))
        screen.blit(layout.font.render("REC", True, WHITE), (pos[0] + round(14 * u), pos[1] - round(11 * u)))
    return boxes


def _draw_map(screen: pygame.Surface, session: Session, layout: Layout) -> None:
    surf, scale, corner = layout.track_map(session)
    box = surf.get_rect(topright=layout.map_box.topright)
    screen.blit(surf, box)
    pygame.draw.rect(screen, WHITE, box, max(2, round(2 * layout.u)), border_radius=round(6 * layout.u))
    if not session.trail:
        return
    tex = session.race.camera.tex
    pts = (tex.world_to_px(np.array(session.trail)) - corner) * scale + np.array(box.topleft)
    if len(pts) >= 2:
        pygame.draw.lines(screen, LANE, False, [tuple(p) for p in pts], max(2, round(3 * layout.u)))
    pygame.draw.circle(screen, CURB, tuple(pts[-1]), round(6 * layout.u))
    pygame.draw.circle(screen, WHITE, tuple(pts[-1]), round(6 * layout.u), max(1, round(2 * layout.u)))


def _band(surf: pygame.Surface, center, r_out: float, r_in: float, a0: float, a1: float, color) -> None:
    """A thick arc as one filled polygon (degrees, 0 = right, counter-clockwise)."""
    ts = np.radians(np.linspace(a0, a1, max(8, int(abs(a1 - a0) / 2))))
    cx, cy = center
    outer = [(cx + r_out * math.cos(t), cy - r_out * math.sin(t)) for t in ts]
    inner = [(cx + r_in * math.cos(t), cy - r_in * math.sin(t)) for t in ts[::-1]]
    pygame.draw.polygon(surf, color, outer + inner)


def _smooth(rect: pygame.Rect, draw: Callable[[pygame.Surface, float], None], u: float = 1.0) -> pygame.Surface:
    """draw(surface, k) on a surface k times the rect's size, scaled down: smooth edges.
    A big window (u = 2 on a 200% screen) needs less of it: k = 4 at u = 1, 2 at u = 2."""
    k = max(2, round(SUPERSAMPLE / u))
    big = pygame.Surface((rect.w * k, rect.h * k), pygame.SRCALPHA)
    draw(big, k)
    return pygame.transform.smoothscale(big, rect.size)


def _draw_gauges(screen: pygame.Surface, session: Session, layout: Layout) -> pygame.Rect:
    """The speed gauge and the steering wheel; returns the rect of the wheel's caption."""
    u = layout.u
    speed, wheel = float(session.wanted.speed), float(session.wanted.wheel)
    r = layout.speed_gauge.w / 2

    # speed: an arc over 270 degrees, filled from the lower left, red when reversing
    g = layout.speed_gauge

    def speed_face(surf: pygame.Surface, k: float) -> None:
        c = (g.w * k / 2, g.h * k / 2)
        pygame.draw.circle(surf, PANEL, c, r * k)
        ro, ri = (r - 15 * u) * k, (r - 25 * u) * k
        _band(surf, c, ro, ri, 225, -45, PANEL_2)
        frac = min(1.0, abs(speed) / 100)
        if frac > 0:
            _band(surf, c, ro, ri, 225, 225 - 270 * frac, CURB if speed < 0 else LANE)

    screen.blit(_smooth(g, speed_face, u), g)
    value = f"R {round(-speed)}%" if speed < 0 else f"{round(speed)}%"
    label = layout.value.render(value, True, WHITE)
    screen.blit(label, label.get_rect(center=(g.centerx, g.centery - round(4 * u))))
    cap = layout.caption.render("SPEED", True, MUTED)
    screen.blit(cap, cap.get_rect(center=(g.centerx, g.centery + round(32 * u))))

    # steering wheel, turned like the front wheels, raised so the caption fits under it
    g = layout.wheel_gauge
    angle = math.radians((wheel - 50) / 50 * 90)
    rw, ring, lift = r * 0.5, 7 * u, 12 * u

    def wheel_face(surf: pygame.Surface, k: float) -> None:
        cx, cy = g.w * k / 2, g.h * k / 2
        pygame.draw.circle(surf, PANEL, (cx, cy), r * k)
        wy = cy - lift * k
        pygame.draw.circle(surf, WHITE, (cx, wy), rw * k, max(1, round(ring * k)))

        def rot(dx: float, dy: float) -> Tuple[float, float]:
            return (cx + (dx * math.cos(angle) - dy * math.sin(angle)) * k,
                    wy + (dx * math.sin(angle) + dy * math.cos(angle)) * k)

        spoke = rw - ring / 2                       # the spokes end inside the ring
        for end in ((-spoke, 0), (spoke, 0), (0, spoke)):
            pygame.draw.line(surf, WHITE, rot(0, 0), rot(*end), max(1, round(ring * k)))
        pygame.draw.circle(surf, WHITE, rot(0, 0), ring * k)
        pygame.draw.circle(surf, CURB, rot(0, -rw), 5.5 * u * k)

    screen.blit(_smooth(g, wheel_face, u), g)
    cap = layout.caption.render(f"WHEEL {round(wheel)}%", True, MUTED)
    rect = cap.get_rect(center=(g.centerx, g.centery + round(45 * u)))
    screen.blit(cap, rect)
    return rect


def _banner(screen: pygame.Surface, layout: Layout, text: str, color, y: int) -> None:
    label = layout.big.render(text, True, WHITE)
    box = label.get_rect(center=(screen.get_width() // 2, y)).inflate(round(40 * layout.u), round(16 * layout.u))
    round_rect(screen, color, box, round(10 * layout.u))
    screen.blit(label, label.get_rect(center=box.center))


def _draw_menu(screen: pygame.Surface, session: Session, layout: Layout) -> None:
    u = layout.u
    dim = pygame.Surface(screen.get_size(), pygame.SRCALPHA)
    dim.fill((0, 0, 0, 150))
    screen.blit(dim, (0, 0))
    p = layout.menu_panel
    round_rect(screen, PANEL, p, round(16 * u))
    title = layout.big.render("Paused", True, WHITE)
    screen.blit(title, title.get_rect(midtop=(p.centerx, p.top + round(14 * u))))
    for i, (rect, name) in enumerate(zip(layout.menu_items, session.menu_items)):
        on = i == session.menu_index
        rect, t = layout.lifted(rect, ("item", i))
        round_rect(screen, brighten(LANE, BUTTON_LIGHT_ON * t) if on else brighten(PANEL_2, BUTTON_LIGHT * t),
                   rect, round(10 * u))
        label = layout.font.render(name, True, INK if on else WHITE)
        screen.blit(label, label.get_rect(center=rect.center))
    y = layout.menu_items[len(session.menu_items) - 1].bottom + round(24 * u)
    for key, what in KEY_HELP:
        screen.blit(layout.font.render(key, True, LANE), (p.left + round(40 * u), y))
        screen.blit(layout.small.render(what, True, MUTED), (p.left + round(150 * u), y + round(2 * u)))
        y += round(26 * u)


def render(screen: pygame.Surface, session: Session, layout: Layout) -> None:
    """Draw the whole window for the session's current state."""
    _draw_camera(screen, session)
    _draw_top(screen, session, layout)
    if session.has_track:
        _draw_map(screen, session, layout)
    _draw_gauges(screen, session, layout)
    h = screen.get_height()
    left = session.seconds_to_put_back if session.has_track else None
    if left is not None:
        _banner(screen, layout, f"OFF TRACK  -{session.sim.off_track_penalty_laps:.2f}", CURB, h // 3)
        _banner(screen, layout, f"back on the road in {math.ceil(left - 1e-9):.0f} s", PANEL,
                h // 3 + round(68 * layout.u))
    if not session.has_track and session.no_video:
        _banner(screen, layout, "NO VIDEO", CURB, h // 3)
    if session.paused:
        _banner(screen, layout, "PAUSED", PANEL, h // 2)
    notice = getattr(session, "notice", None)          # the car session's calibration lines
    if notice:
        _banner(screen, layout, notice, PANEL, 2 * h // 3)
    if session.has_track and session.race_over:
        best = session.best_lap
        text = f"Race over: {session.race.laps} laps, best {best:.1f} s" if best is not None \
            else f"Race over: {session.race.laps} laps"
        text += f", score {session.score:.2f}"
        _banner(screen, layout, text, PANEL, h // 2)
    if session.menu_open:
        _draw_menu(screen, session, layout)


_speed_typing = SpeedTyping()


def _race_frame(screen: pygame.Surface, session, layout: Layout, events, stage: pygame.Rect, dt: float) -> None:
    """One frame of the race: the events become session actions, then a tick and a draw.
    The race fills stage (16:9) and the rest of the window is plain bars; clicks and
    the mouse are moved into the stage's own coordinates."""
    for event in events:
        action = None
        if event.type == pygame.QUIT:
            action = Action.QUIT
        elif event.type == pygame.KEYDOWN:
            action = KEYS.get(event.key)
            if event.key in DIGIT_KEYS and hasattr(session, "lock_speed"):
                pct = _speed_typing.key(DIGIT_KEYS[event.key], pygame.time.get_ticks() / 1000)
                if pct is not None:
                    session.lock_speed(pct)
            elif event.key in SPEED_KEYS and hasattr(session, "lock_speed"):
                session.lock_speed(SPEED_KEYS[event.key])
            if event.key in TRIM_KEYS and hasattr(session, "trim_straight"):
                session.trim_straight(TRIM_KEYS[event.key])
        elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1 and stage.collidepoint(event.pos):
            action = layout.click(session, (event.pos[0] - stage.left, event.pos[1] - stage.top))
        if action is not None:
            session.handle(action)
    session.tick(held_keys(pygame.key.get_pressed()))
    mouse = pygame.mouse.get_pos() if pygame.mouse.get_focused() else None
    inside = mouse is not None and stage.collidepoint(mouse)
    layout.update_hover(session, (mouse[0] - stage.left, mouse[1] - stage.top) if inside else None, dt)
    if stage.size != screen.get_size():
        screen.fill(ASPHALT)
    render(screen.subsurface(stage), session, layout)


def _open_window(size: Optional[Tuple[int, int]]) -> Tuple[pygame.Surface, Tuple[int, int]]:
    """Open the resizable window; returns it and its minimum size. With no size, the
    window is drawn at real pixels on a scaled screen (the size is worked out from
    the scale); an explicit size is used as given."""
    scale = display_scale() if size is None else 1.0          # before pygame.init
    pygame.init()
    if size is None:
        size = window_size(BASE_SIZE, scale, pygame.display.get_desktop_sizes()[0])
    minimum = (round(MIN_SIZE[0] * scale), round(MIN_SIZE[1] * scale))
    screen = pygame.display.set_mode(size, pygame.RESIZABLE)
    pygame.display.set_caption("FPV Race Sim")
    return screen, minimum


def _resized(event, minimum: Tuple[int, int]) -> Optional[pygame.Surface]:
    """The window after a resize event (at least the minimum size), or None if the
    event is not a resize."""
    if event.type == pygame.VIDEORESIZE:
        size = event.size
    elif event.type == pygame.WINDOWSIZECHANGED:
        size = (event.x, event.y)
    else:
        return None
    want = (max(size[0], minimum[0]), max(size[1], minimum[1]))
    screen = pygame.display.get_surface()
    if screen.get_size() != want:
        screen = pygame.display.set_mode(want, pygame.RESIZABLE)
    return screen


def run_window(session: Session, size: Optional[Tuple[int, int]] = None, max_frames: Optional[int] = None) -> None:
    """Open the window and run the session in real time until Quit (or max_frames).
    No track screen: this is the window of the real car (--car). A session with wait_frame
    (the car's) is driven on as soon as a frame arrives: a loop on a clock left each frame
    waiting for its next tick."""
    try:
        screen, minimum = _open_window(size)
        stage = stage_rect(screen.get_size())
        layout = Layout(stage.size)
        clock = pygame.time.Clock()
        frames = 0
        while not session.quit and (max_frames is None or frames < max_frames):
            events = pygame.event.get()
            for event in events:
                new = _resized(event, minimum)
                if new is not None and stage_rect(new.get_size()) != stage:
                    screen, stage = new, stage_rect(new.get_size())
                    layout = Layout(stage.size)
            _race_frame(screen, session, layout, events, stage, clock.get_time() / 1000)
            pygame.display.flip()
            if hasattr(session, "wait_frame"):
                session.wait_frame(1.0 / session.fps)
                clock.tick()                         # only measures the time
            else:
                clock.tick(session.fps)
            frames += 1
    finally:
        session.close()
        pygame.quit()


def run_app(make_session: Callable[[str], Session], picker: TrackPicker, session: Optional[Session] = None,
            size: Optional[Tuple[int, int]] = None, max_frames: Optional[int] = None,
            ask_file: Callable[[], Optional[str]] = ask_json_file) -> Optional[Session]:
    """The simulator window: the track screen while there is no race (or the race asked
    for it with T / Tracks), and the race otherwise. Choosing a track closes the old race
    and starts make_session(name). Runs until Quit (or max_frames); returns the last race."""
    try:
        screen, minimum = _open_window(size)
        stage = stage_rect(screen.get_size())
        layout, picker_layout = Layout(stage.size), PickerLayout(screen.get_size())
        picker_input = PickerInput(picker, picker_layout, ask_file)
        pygame.key.start_text_input()
        clock = pygame.time.Clock()
        frames, done = 0, False
        while not done and (max_frames is None or frames < max_frames):
            if session is not None and session.quit:
                break
            events = pygame.event.get()
            for event in events:
                new = _resized(event, minimum)
                if new is not None and new.get_size() != picker_layout.size:
                    screen, stage = new, stage_rect(new.get_size())
                    layout = Layout(stage.size)
                    scroll, picker_layout = picker_layout.scroll, PickerLayout(screen.get_size())
                    picker_layout.scroll = scroll
                    picker_layout.scroll_by(0, len(picker.cards))
                    picker_input.layout = picker_layout
            dt = clock.get_time() / 1000
            if session is None or session.want_tracks:
                for event in events:
                    if event.type == pygame.QUIT:
                        done = True
                    elif picker_input.handle(event) == "back":
                        if session is None:
                            done = True
                        else:
                            session.want_tracks = False
                if picker.chosen is not None:
                    name, picker.chosen = picker.chosen, None
                    if session is not None:
                        session.close()
                    session = None
                    try:
                        session = make_session(name)
                    except (ValueError, OSError) as exc:  # e.g. a saved file changed on disk
                        picker.message = f"Could not start this track: {exc}"
                else:
                    mouse = pygame.mouse.get_pos() if pygame.mouse.get_focused() else None
                    picker_layout.update_hover(picker, mouse, dt)
                    render_picker(screen, picker, picker_layout)
                fps = PICKER_FPS
            else:
                _race_frame(screen, session, layout, events, stage, dt)
                fps = session.fps
            pygame.display.flip()
            clock.tick(fps)
            frames += 1
    finally:
        if session is not None:
            session.close()
        pygame.quit()
    return session
