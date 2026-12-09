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

from driver.overlay import draw_center  # noqa: E402
from sim.picker import TrackPicker  # noqa: E402
from sim.picker_view import PickerInput, PickerLayout, ask_json_file, render_picker  # noqa: E402
from sim.session import MENU_ITEMS, Action, Held, Session  # noqa: E402

ASPHALT = (43, 49, 64)
PANEL = (35, 41, 55)
PANEL_2 = (58, 66, 84)
CURB = (216, 54, 58)
WHITE = (255, 255, 255)
LANE = (255, 210, 63)
MUTED = (201, 208, 221)
INK = (29, 34, 48)
PICKER_FPS = 30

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
}

KEY_HELP = (
    ("SPACE", "stop now"),
    ("M", "auto / manual"),
    ("W / S", "faster / slower, reverse below 0"),
    ("A / D", "steer"),
    ("R", "restart"),
    ("T", "track screen"),
    ("V", "record"),
    ("P", "pause"),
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
        self.font = pygame.font.SysFont("arial", round(20 * u), bold=True)
        self.small = pygame.font.SysFont("arial", round(16 * u))
        self.big = pygame.font.SysFont("arial", round(40 * u), bold=True)
        self._map: Optional[Tuple[object, pygame.Surface, float, np.ndarray]] = None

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
    rgb = np.ascontiguousarray(bgr[:, :, ::-1])
    return pygame.image.frombuffer(rgb.tobytes(), (rgb.shape[1], rgb.shape[0]), "RGB")


def _chip(screen, font, text, center_x, top, u, fg=WHITE, bg=PANEL) -> pygame.Rect:
    label = font.render(text, True, fg)
    rect = label.get_rect()
    box = pygame.Rect(0, 0, rect.w + round(20 * u), rect.h + round(12 * u))
    box.midtop = (center_x, top)
    pygame.draw.rect(screen, bg, box, border_radius=round(8 * u))
    screen.blit(label, label.get_rect(center=box.center))
    return box


def _clock_text(t: float, total: float) -> str:
    return f"{int(t // 60)}:{t % 60:04.1f} / {int(total // 60)}:{int(round(total)) % 60:02d}"


def _draw_camera(screen: pygame.Surface, session: Session) -> None:
    if session.last is None:
        screen.fill(ASPHALT)
        return
    frame = draw_center(session.last.frame, session.last.result)
    frame = cv2.resize(frame, screen.get_size(), interpolation=cv2.INTER_LINEAR)
    screen.blit(_to_surface(frame), (0, 0))


def _top_texts(session) -> List[str]:
    """The chips along the top: lap, best lap, exits, race clock and confidence (the real
    car: clock, video age and confidence)."""
    if session.has_track:
        best = session.best_lap
        texts = [f"Lap {session.race.laps + 1}", f"Best {best:.1f} s" if best is not None else "Best -",
                 f"Exits {session.exits}", _clock_text(session.clock, session.sim.race_seconds)]
    else:
        age = session.video_age
        texts = [f"{int(session.clock // 60)}:{session.clock % 60:04.1f}",
                 f"VIDEO {age:.2f} s" if age is not None else "VIDEO -"]
    if session.last is not None:
        texts.append(session.last.result.confidence.name)
    return texts


def _draw_top(screen: pygame.Surface, session: Session, layout: Layout) -> None:
    u = layout.u
    # menu button: three lines
    b = layout.menu_button
    pygame.draw.rect(screen, PANEL, b, border_radius=round(8 * u))
    for i in (-1, 0, 1):
        y = b.centery + i * round(8 * u)
        pygame.draw.line(screen, WHITE, (b.left + round(12 * u), y), (b.right - round(12 * u), y), max(2, round(3 * u)))
    # Auto / Manual switch
    s = layout.mode_switch
    pygame.draw.rect(screen, PANEL_2, s, border_radius=s.h // 2)
    halves = (pygame.Rect(s.left, s.top, s.w // 2, s.h), pygame.Rect(s.centerx, s.top, s.w - s.w // 2, s.h))
    for rect, name, mode in ((halves[0], "Auto", "auto"), (halves[1], "Manual", "manual")):
        on = session.mode == mode
        if on:
            pygame.draw.rect(screen, LANE, rect.inflate(-round(6 * u), -round(6 * u)), border_radius=s.h // 2)
        label = layout.font.render(name, True, INK if on else MUTED)
        screen.blit(label, label.get_rect(center=rect.center))
    texts = _top_texts(session)
    widths = [layout.font.size(t)[0] + round(20 * u) for t in texts]
    gap = round(8 * u)
    x = screen.get_width() / 2 - (sum(widths) + gap * (len(widths) - 1)) / 2
    for text, width in zip(texts, widths):
        _chip(screen, layout.font, text, round(x + width / 2), round(12 * u), u)
        x += width + gap
    if session.recording:
        pos = (layout.mode_switch.right + round(30 * u), layout.mode_switch.centery)
        pygame.draw.circle(screen, CURB, pos, round(9 * u))
        screen.blit(layout.font.render("REC", True, WHITE), (pos[0] + round(14 * u), pos[1] - round(11 * u)))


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


def _draw_gauges(screen: pygame.Surface, session: Session, layout: Layout) -> None:
    u = layout.u
    speed, wheel = float(session.wanted.speed), float(session.wanted.wheel)
    # speed: an arc over 270 degrees, red when reversing
    g = layout.speed_gauge
    r = g.w // 2
    pygame.draw.circle(screen, PANEL, g.center, r)
    arc = g.inflate(-round(30 * u), -round(30 * u))
    start, span = math.radians(-45), math.radians(270)
    pygame.draw.arc(screen, PANEL_2, arc, start, start + span, round(10 * u))
    frac = min(1.0, abs(speed) / 100)
    if frac > 0:
        pygame.draw.arc(screen, CURB if speed < 0 else LANE, arc, start + span * (1 - frac), start + span, round(10 * u))
    value = f"R {round(-speed)}%" if speed < 0 else f"{round(speed)}%"
    label = layout.big.render(value, True, WHITE)
    screen.blit(label, label.get_rect(center=(g.centerx, g.centery - round(4 * u))))
    cap = layout.small.render("speed", True, MUTED)
    screen.blit(cap, cap.get_rect(center=(g.centerx, g.centery + round(30 * u))))
    # steering wheel, turned like the front wheels
    g = layout.wheel_gauge
    pygame.draw.circle(screen, PANEL, g.center, r)
    angle = math.radians((wheel - 50) / 50 * 90)
    cx, cy = g.center
    rw = round(r * 0.6)
    pygame.draw.circle(screen, WHITE, (cx, cy - round(8 * u)), rw, max(3, round(7 * u)))

    def rot(dx, dy):
        return (cx + dx * math.cos(angle) - dy * math.sin(angle), cy - round(8 * u) + dx * math.sin(angle) + dy * math.cos(angle))

    for end in ((-rw, 0), (rw, 0), (0, rw)):
        pygame.draw.line(screen, WHITE, rot(0, 0), rot(*end), max(3, round(7 * u)))
    pygame.draw.circle(screen, CURB, rot(0, -rw), round(5 * u))
    cap = layout.small.render(f"wheel {round(wheel)}%", True, MUTED)
    screen.blit(cap, cap.get_rect(center=(cx, g.bottom - round(12 * u))))


def _banner(screen: pygame.Surface, layout: Layout, text: str, color, y: int) -> None:
    label = layout.big.render(text, True, WHITE)
    box = label.get_rect(center=(screen.get_width() // 2, y)).inflate(round(40 * layout.u), round(16 * layout.u))
    pygame.draw.rect(screen, color, box, border_radius=round(10 * layout.u))
    screen.blit(label, label.get_rect(center=box.center))


def _draw_menu(screen: pygame.Surface, session: Session, layout: Layout) -> None:
    u = layout.u
    dim = pygame.Surface(screen.get_size(), pygame.SRCALPHA)
    dim.fill((0, 0, 0, 150))
    screen.blit(dim, (0, 0))
    p = layout.menu_panel
    pygame.draw.rect(screen, PANEL, p, border_radius=round(16 * u))
    title = layout.big.render("Paused", True, WHITE)
    screen.blit(title, title.get_rect(midtop=(p.centerx, p.top + round(14 * u))))
    for i, (rect, name) in enumerate(zip(layout.menu_items, session.menu_items)):
        on = i == session.menu_index
        pygame.draw.rect(screen, LANE if on else PANEL_2, rect, border_radius=round(10 * u))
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
    if session.has_track and session.race_over:
        best = session.best_lap
        text = f"Race over: {session.race.laps} laps, best {best:.1f} s" if best is not None \
            else f"Race over: {session.race.laps} laps"
        text += f", score {session.score:.2f}"
        _banner(screen, layout, text, PANEL, h // 2)
    if session.menu_open:
        _draw_menu(screen, session, layout)


def _race_frame(screen: pygame.Surface, session, layout: Layout, events) -> None:
    """One frame of the race: the events become session actions, then a tick and a draw."""
    for event in events:
        action = None
        if event.type == pygame.QUIT:
            action = Action.QUIT
        elif event.type == pygame.KEYDOWN:
            action = KEYS.get(event.key)
        elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            action = layout.click(session, event.pos)
        if action is not None:
            session.handle(action)
    session.tick(held_keys(pygame.key.get_pressed()))
    render(screen, session, layout)


def run_window(session: Session, size: Tuple[int, int] = (1280, 720), max_frames: Optional[int] = None) -> None:
    """Open the window and run the session in real time until Quit (or max_frames).
    No track screen: this is the window of the real car (--car)."""
    pygame.init()
    try:
        screen = pygame.display.set_mode(size)
        pygame.display.set_caption("FPV Race Sim")
        layout = Layout(size)
        clock = pygame.time.Clock()
        frames = 0
        while not session.quit and (max_frames is None or frames < max_frames):
            _race_frame(screen, session, layout, pygame.event.get())
            pygame.display.flip()
            clock.tick(session.fps)
            frames += 1
    finally:
        session.close()
        pygame.quit()


def run_app(make_session: Callable[[str], Session], picker: TrackPicker, session: Optional[Session] = None,
            size: Tuple[int, int] = (1280, 720), max_frames: Optional[int] = None,
            ask_file: Callable[[], Optional[str]] = ask_json_file) -> Optional[Session]:
    """The simulator window: the track screen while there is no race (or the race asked
    for it with T / Tracks), and the race otherwise. Choosing a track closes the old race
    and starts make_session(name). Runs until Quit (or max_frames); returns the last race."""
    pygame.init()
    try:
        screen = pygame.display.set_mode(size)
        pygame.display.set_caption("FPV Race Sim")
        layout, picker_layout = Layout(size), PickerLayout(size)
        picker_input = PickerInput(picker, picker_layout, ask_file)
        pygame.key.start_text_input()
        clock = pygame.time.Clock()
        frames, done = 0, False
        while not done and (max_frames is None or frames < max_frames):
            if session is not None and session.quit:
                break
            if session is None or session.want_tracks:
                for event in pygame.event.get():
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
                    render_picker(screen, picker, picker_layout)
                fps = PICKER_FPS
            else:
                _race_frame(screen, session, layout, pygame.event.get())
                fps = session.fps
            pygame.display.flip()
            clock.tick(fps)
            frames += 1
    finally:
        if session is not None:
            session.close()
        pygame.quit()
    return session
