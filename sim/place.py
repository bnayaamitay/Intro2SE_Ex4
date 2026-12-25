"""
Where the real car is on its board, from the lines its camera sees (issue #55).

The boards the car drives on are traced (sim/library.py), so the thin dark lines of a bird's-eye picture fit on the
map in one place only. A `Follower` keeps one guess of the car's place and moves it from frame to frame to where the
lines lie on the map's (Gauss-Newton on the map's distance field); `Placer` finds the first guesses anywhere on any
of the boards, follows them side by side, and keeps the one whose lines fit. Checked on five filmed drives of
2026-12-24/25: 0-0.3 cm across the road and 0.8-0.9 cm in all from the place the phone saw from above, every frame
placed, 1 ms a frame for one guess.

Nothing here steers the car: it counts the laps (sim/laps.py).
"""

from __future__ import annotations

import copy
import math
from typing import List, NamedTuple, Optional, Sequence, Tuple

import cv2
import numpy as np

from driver.birdseye import BirdsEye
from sim.track import Track, load_track

# --- the map ---
RES_CM, PAD_CM = 0.2, 45.0      # the distance field's pixel, and the empty floor around the sheet
FAR_CM = 5.0                    # farther than this from every line is far alike
CARRIED_CM = 30.0               # a car told to stop rolls on by less than this
# --- the lines in the picture ---
LINE_PX = 21                    # what is darker than all around it within so many pixels (2.6 cm) is a line...
LINE_DARK = ((8.0, 0.28), (20.0, 0.20), (45.0, 0.12))   # ...by this share of the floor's brightness, so far ahead (cm)
PINK = 0.06                     # red over green, as a share of the color: the pink mats' paper; the floor has 0.01
WHITE = 0.80                    # a white board is brighter than this share of its brightest part near the car
SEEN_CM = 46.0                  # looks this far ahead,
NEAR_CM = 15.0                  # ...and what is farther than this weighs less
POINTS, LEAST = 300, 25         # so many of the lines' pixels are used, and with fewer than these the frame says nothing
# --- the fit ---
SCALE = 1.03                    # the boards' traced cm over the driver's (five drives, 2026-12-25)
LINE_SD_CM, LINES_WORTH = 0.45, 22.0    # a point lies this near its line; all of a frame's are worth so many single ones
SOFT_CM = 0.9                   # a point much farther than this belongs to no line of the map
FRAME_S = 0.05                  # from one picture to the next; a longer time leaves the place as much more open
ON_CM, ON_LEAST = 0.8, 0.45     # on a line: this near; a frame with a smaller share of its points on lines is a bad one


class Place(NamedTuple):
    x: float            # the camera's ground point on the board (cm)
    y: float
    heading: float      # rad, as the track's
    s: float            # along the road's center from the start line (cm)
    fit: float          # the share of the lines' points that lie on the map's lines, lately


class Board:
    """One traced board: how far every place is from its nearest line, and which way that is."""

    def __init__(self, name: str, track: Optional[Track] = None):
        self.name, self.track = name, track if track is not None else load_track(name)
        t = self.track
        w, h = t.sheet_cm
        img = np.full((int((h + 2 * PAD_CM) / RES_CM), int((w + 2 * PAD_CM) / RES_CM)), 255, np.uint8)

        def draw(points, closed: bool) -> None:
            px = np.round((np.asarray(points, float) + PAD_CM) / RES_CM * 16).astype(np.int32).reshape(-1, 1, 2)
            cv2.polylines(img, [px], closed, 0, 1, cv2.LINE_8, 4)

        for line in (t.left_line, t.right_line):
            draw(line, True)
        for dash in t.dashes or []:
            draw(_middle(dash), False)
        for _, outline in t.marks or []:
            draw(outline, True)
        far = np.minimum(cv2.distanceTransform(img, cv2.DIST_L2, 5) * RES_CM, FAR_CM).astype(np.float32)
        far = cv2.GaussianBlur(far, (3, 3), 0)
        dy, dx = np.gradient(far, RES_CM)
        self._field = np.stack([far, dx.astype(np.float32), dy.astype(np.float32)], -1)
        self.pink = t.style == "pink_paper"
        self.length = t.length
        self.points, self.s = t.points, t.s[:len(t.points)]
        way = np.roll(self.points, -2, 0) - np.roll(self.points, 2, 0)
        self.headings = np.arctan2(way[:, 1], way[:, 0])

    def lines(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """(how far the nearest line is, and how that grows with x and y) at each place."""
        rows, cols = self._field.shape[:2]
        i = np.clip(((y + PAD_CM) / RES_CM + 0.5).astype(np.int32), 0, rows - 1)
        j = np.clip(((x + PAD_CM) / RES_CM + 0.5).astype(np.int32), 0, cols - 1)
        return self._field[i, j]

    def along(self, x: float, y: float, heading: float, near_s: Optional[float] = None) -> float:
        """The place along the road (cm): of the center line that goes the car's way (two roads lie side by side at a
        U-turn), and within 40 cm of near_s, where the car was."""
        d = np.hypot(self.points[:, 0] - x, self.points[:, 1] - y)
        d = d + 1e3 * (np.cos(self.headings - heading) < -0.2)
        if near_s is not None:
            away = np.abs((self.s - near_s + self.length / 2) % self.length - self.length / 2)
            d = d + 1e4 * (away > 40.0)
        return float(self.s[int(np.argmin(d))])


def _middle(dash) -> np.ndarray:
    """A dash's long middle line (a dash is drawn as a small polygon)."""
    dash = np.asarray(dash, float)
    if len(dash) <= 2:
        return dash
    (cx, cy), (a, b), turn = cv2.minAreaRect(np.float32(dash))
    turn = math.radians(turn if a >= b else turn + 90.0)
    half = max(max(a, b) / 2 - min(a, b) / 2, 0.3)
    way = np.array([math.cos(turn), math.sin(turn)]) * half
    return np.array([[cx, cy] - way, [cx, cy] + way])


class LineView:
    """The thin dark lines of a bird's-eye picture, as points in cm from the camera's ground point: (right, ahead,
    weight). Only those on the board: the floor has lines of its own, and they are on no map."""

    def __init__(self, eye: BirdsEye):
        self.eye = eye
        rows = eye.valid.shape[0]
        self.ahead = eye.near_cm + (rows - np.arange(rows)) / eye.px_per_cm
        self.inner = cv2.erode(eye.valid.astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool)
        self.inner &= (self.ahead < SEEN_CM)[:, None]
        self.dark = np.interp(self.ahead, *zip(*LINE_DARK))[:, None]
        self._around = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (LINE_PX, LINE_PX))
        self._rng = np.random.default_rng(1)
        self._light: Optional[float] = None         # how bright the white board is

    def _on_board(self, around: np.ndarray, near: np.ndarray) -> np.ndarray:
        color = around.astype(np.float32)
        total = np.maximum(color.sum(1), 1.0)
        pink = (color[:, 2] - color[:, 1]) / total > PINK
        if pink[near].mean() > 0.5 if near.any() else pink.mean() > 0.5:
            return pink
        if near.sum() >= 15:
            light = float(np.percentile(total[near], 70))
            slow = 0.997 if self._light is not None and light > 0.8 * self._light else 0.999
            self._light = light if self._light is None else max(light if slow == 0.997 else 0.0, self._light * slow)
        return total > WHITE * (self._light or float(total.max()))

    def points(self, bev: np.ndarray) -> Tuple[Optional[np.ndarray], bool]:
        """(the points or None, whether the board is a pink one)."""
        around = cv2.morphologyEx(bev, cv2.MORPH_CLOSE, self._around)
        grey = cv2.cvtColor(bev, cv2.COLOR_BGR2GRAY)
        deep = cv2.subtract(cv2.cvtColor(around, cv2.COLOR_BGR2GRAY), grey)
        floor = float(np.median(grey[::6, ::6][self.inner[::6, ::6]]))
        y, x = np.nonzero(self.inner & (deep > self.dark * floor))
        if len(x) < LEAST:
            return None, False
        color, ahead = around[y, x], self.ahead[y]
        on = self._on_board(color, ahead < 20.0)
        x, ahead, color = x[on], ahead[on], color[on].astype(np.float32)
        if len(x) < LEAST:
            return None, False
        pink = bool(np.median((color[:, 2] - color[:, 1]) / np.maximum(color.sum(1), 1.0)) > PINK)
        weight = 1.0 / (1.0 + (ahead / NEAR_CM) ** 2)
        if len(x) > POINTS:
            pick = self._rng.choice(len(x), POINTS, replace=True, p=weight / weight.sum())
            x, ahead, weight = x[pick], ahead[pick], np.ones(POINTS)
        right = (x - self.inner.shape[1] / 2) / self.eye.px_per_cm
        return np.c_[right, ahead, weight].astype(np.float32), pink


def _fit(board: Board, pts: np.ndarray, start: np.ndarray, expected: np.ndarray, spread, scale: float,
         steps: int = 7, soft: float = SOFT_CM) -> Tuple[np.ndarray, float, float]:
    """The place (x, y, heading, and how the view is tilted) near start that lays the points on the board's lines and
    stays near the expected one: (the place, its cost, the share of the points on a line). The tilt is there because
    the mats do not lie flat: what is z ahead shows at z / (1 + tilt z), up to 0.007 per cm."""
    p, worth = np.array(start, float), 1.0 / np.asarray(spread) ** 2
    weight, every = pts[:, 2], LINES_WORTH / (float(pts[:, 2].sum()) * LINE_SD_CM ** 2)

    def laid(p):
        g = 1.0 + p[3] * pts[:, 1]
        right, ahead = scale * pts[:, 0] / g, scale * pts[:, 1] / g
        c, s = math.cos(p[2]), math.sin(p[2])
        return board.lines(p[0] + ahead * c - right * s, p[1] + ahead * s + right * c), right, ahead, g, c, s

    for i in range(steps):
        field, right, ahead, g, c, s = laid(p)
        d, dx, dy = field[:, 0], field[:, 1], field[:, 2]
        w = every * weight / (1.0 + (d / (soft * (2.2 if i < 2 else 1.0))) ** 2) ** 2
        r_tilt, a_tilt = -right * pts[:, 1] / g, -ahead * pts[:, 1] / g
        jac = np.stack([dx, dy, dx * (-ahead * s - right * c) + dy * (ahead * c - right * s),
                        dx * (a_tilt * c - r_tilt * s) + dy * (a_tilt * s + r_tilt * c)], 1)
        a = (jac * w[:, None]).T @ jac + np.diag(worth) + np.eye(4) * 1e-9
        step = np.linalg.solve(a, -(jac * w[:, None]).T @ d - worth * (p - expected))
        p = p + np.clip(step, (-1.5, -1.5, -0.15, -0.004), (1.5, 1.5, 0.15, 0.004))
        if abs(step[0]) + abs(step[1]) < 0.01 and abs(step[2]) < 0.001:
            break
    d = laid(p)[0][:, 0]
    total = float(weight.sum())
    off = (p - expected) * np.sqrt(worth)
    cost = LINES_WORTH * float((weight * (d * d / (1.0 + (d / soft) ** 2))).sum()) / total / LINE_SD_CM ** 2 + float(off @ off)
    return p, cost, float((weight * (d < ON_CM)).sum()) / total


def find(board: Board, pts: np.ndarray, scale: float = SCALE, near: Optional[Tuple[float, float]] = None,
         most: int = 6) -> List[Tuple[np.ndarray, float]]:
    """The places on the board that one picture may be from, the likeliest first (near: within 70 cm of there), each
    with the share of the picture's points that lie on lines there."""
    guesses = []
    for i in range(0, len(board.points), 2):
        (x, y), h = board.points[i], board.headings[i]
        if near is not None and math.hypot(x - near[0], y - near[1]) > 70.0:
            continue
        for side in (-4.5, -2.2, 0.0, 2.2, 4.5):
            for turn in range(-24, 25, 8):
                guesses.append((x - side * math.sin(h), y + side * math.cos(h), h + math.radians(turn)))
    if not guesses:
        return []
    g, few = np.array(guesses), pts[::3]
    right, ahead, weight = scale * few[:, 0], scale * few[:, 1], few[:, 2] / few[:, 2].sum()
    cost = np.empty(len(g))
    for a in range(0, len(g), 1500):
        q = g[a:a + 1500]
        c, s = np.cos(q[:, 2])[:, None], np.sin(q[:, 2])[:, None]
        d = np.minimum(board.lines(q[:, :1] + ahead * c - right * s, q[:, 1:2] + ahead * s + right * c)[..., 0], 2.0)
        cost[a:a + 1500] = (d * d) @ weight
    kept: List[np.ndarray] = []
    for i in np.argsort(cost):
        if all(math.hypot(*(g[i, :2] - q[:2])) > 4.0 or abs(g[i, 2] - q[2]) > 0.4 for q in kept):
            kept.append(g[i])
        if len(kept) >= 2 * most:
            break
    fitted = []
    for q in kept:
        start = np.r_[q, 0.0]
        p, c, on = _fit(board, pts, start, start, (4.0, 4.0, 0.4, 0.005), scale, 12, 1.4)
        fitted.append((c, p, on))
    out: List[Tuple[np.ndarray, float]] = []
    for _, p, on in sorted(fitted, key=lambda f: f[0]):
        if all(math.hypot(*(p[:2] - q[:2])) > 1.5 or abs(p[2] - q[2]) > 0.15 for q, _ in out):
            out.append((p, on))
    return out[:most]


class LapTimes:
    """When a car that began at one place of a closed road came by there again. A lap counts `early` cm before that
    place: a car is stopped at the end of its last lap, and often a little short of it."""

    def __init__(self, way: float, t: float, length: float, early: float = 10.0):
        self.length, self.early, self.begun = length, early, way
        self.times = [t]                    # when it began, and at every lap's end
        self._last = (t, way)

    def copy(self) -> "LapTimes":
        out = copy.copy(self)
        out.times = list(self.times)
        return out

    def drive(self, t: float, way: float) -> None:
        """At t the car has come so far along the road (cm)."""
        (t0, way0), self._last = self._last, (t, way)
        while way >= self._end():
            share = (self._end() - way0) / max(way - way0, 1e-9)
            self.times.append(t0 + min(max(share, 0.0), 1.0) * (t - t0))

    def _end(self) -> float:
        return self.begun + len(self.times) * self.length - self.early

    def took(self) -> List[float]:
        """Every lap's time. The first one was `early` cm shorter: that much is added at its own speed."""
        out = [b - a for a, b in zip(self.times, self.times[1:])]
        if out:
            out[0] *= self.length / (self.length - self.early)
        return out


class Follower:
    """One guess of the car's place on one board, moved from frame to frame."""

    LOST_FRAMES = 20        # so many bad frames in a row and it is not there any more

    def __init__(self, board: Board, place: np.ndarray, t: float = 0.0, fit: float = 0.8, scale: float = SCALE):
        self.board, self.scale = board, scale
        self.p = np.array(place, float)
        self.v = np.zeros(3)                # forward, to the right (cm/s), turning (rad/s)
        self.bad, self.fit = 0, fit
        self.t, self.frames = t, 0
        self.s = board.along(self.p[0], self.p[1], self.p[2])
        self.way = 0.0                      # driven along the road since this guess was made (cm: goes on over the laps)
        self.laps = LapTimes(self.way, t, board.length)

    @property
    def lost(self) -> bool:
        return self.bad > self.LOST_FRAMES

    def copy(self) -> "Follower":
        out = copy.copy(self)
        out.p, out.laps = self.p.copy(), self.laps.copy()
        return out

    def goes_on_from(self, was: "Follower", pace_cm_s: float) -> None:
        """This is the same car as `was`, found again after it was lost. Meanwhile it came as many whole laps more
        as fit the pace it had. A car without a pace that is found elsewhere was carried there: it drove nothing."""
        length = self.board.length
        if pace_cm_s == 0 and abs((self.s - was.s + length / 2) % length - length / 2) > CARRIED_CM:
            self.way, self.laps = was.way, was.laps.copy()
            return
        gone = (self.s - was.s) % length
        gone += length * round((pace_cm_s * (self.t - was.t) - gone) / length)
        self.way, self.laps = was.way + gone, was.laps.copy()
        self.laps.drive(self.t, self.way)

    def step(self, pts: Optional[np.ndarray], t: float, turned: Optional[float], gone: Optional[float] = None) -> None:
        """The next frame, taken at t; turned: rad to the right since the last one, and gone: cm ahead, as the driver
        measured them (None: not measured). Without gone a car that drives off along a straight seems to stand: one
        dash looks like the next."""
        dt, self.t = min(max(t - self.t, 0.005), 0.4), t
        self.frames += 1
        p, v = self.p, self.v
        turn = v[2] * dt if turned is None else turned
        c, s = math.cos(p[2] + turn / 2), math.sin(p[2] + turn / 2)
        on, aside = v[0] * dt if gone is None else gone, v[1] * dt
        ahead = np.array([p[0] + on * c - aside * s, p[1] + on * s + aside * c, p[2] + turn, p[3] * (1 - dt)])
        if pts is None:
            self.p, on = ahead, 0.0
            self.bad += 1
        else:
            wide = (1.0 + 0.25 * min(self.bad, 8)) * max(1.0, dt / FRAME_S)
            spread = (0.45 * wide, 0.45 * wide, math.radians(2.2 if turned is None else 1.2) * wide, 0.0025)
            q, cost, on = _fit(self.board, pts, ahead, ahead, spread, self.scale)
            if on < 0.6:                    # not convincing: also from a little to each side
                for f, r in ((1.2, 0.0), (-1.2, 0.0), (0.0, 1.0), (0.0, -1.0)):
                    q2, cost2, on2 = _fit(self.board, pts, ahead + np.array([f * c - r * s, f * s + r * c, 0.0, 0.0]),
                                          ahead, spread, self.scale)
                    if cost2 < cost - 1.0:
                        q, cost, on = q2, cost2, on2
            d, mid = q - p, (q[2] + p[2]) / 2
            c, s = math.cos(mid), math.sin(mid)
            seen = np.array([d[0] * c + d[1] * s, -d[0] * s + d[1] * c, d[2]]) / dt
            self.v = np.clip(v + min(1.0, dt / 0.09) * (seen - v), (-6.0, -6.0, -2.4), (40.0, 6.0, 2.4))
            self.p, self.bad = q, self.bad + 1 if on < ON_LEAST else 0
        self.fit += min(1.0, dt / 0.5) * (on - self.fit)
        s_now = self.board.along(self.p[0], self.p[1], self.p[2], self.s)
        self.way += (s_now - self.s + self.board.length / 2) % self.board.length - self.board.length / 2
        self.s = s_now
        self.laps.drive(t, self.way)

    @property
    def place(self) -> Place:
        return Place(float(self.p[0]), float(self.p[1]), float(self.p[2]), self.s, self.fit)


class Placer:
    """Finds the car on one of the boards and follows it. Several guesses are followed side by side until one fits
    clearly better: two boards look alike from one place, not after a few cm of driving."""

    SURE_FIT = 0.70         # the lines of a found place fit at least so well (0.89-0.93 on the filmed drives)...
    SURE_FRAMES = 10        # ...and have done so for so many frames
    CLEAR = 0.12            # a guess this much worse than the best is dropped
    SAME_CM, SAME_RAD = 3.0, 0.3    # two guesses this near each other are one
    AGAIN_S = 1.0           # not sure of its place it searches again this often
    PACE_CM_S = 15.0        # a car it lost sight of drove on so fast (the laps of 2026-12-25: 12-17 cm/s)

    def __init__(self, boards: Sequence[Board], eye: BirdsEye, scale: float = SCALE):
        self.boards, self.scale = list(boards), scale
        self.set_view(eye)
        self.reset()

    def set_view(self, eye: BirdsEye) -> None:
        self.view = LineView(eye)

    def reset(self) -> None:
        self.guesses: List[Follower] = []
        self.was: Optional[Follower] = None         # as it was when it was last sure of its place
        self._searched, self._searches = -math.inf, 0

    @property
    def best(self) -> Optional[Follower]:
        return max(self.guesses, key=lambda g: g.fit, default=None)

    @property
    def sure(self) -> bool:
        """The best guess fits, and no other one fits nearly as well."""
        best = self.best
        return (best is not None and best.fit >= self.SURE_FIT and best.frames >= self.SURE_FRAMES
                and all(g is best or g.fit < best.fit - self.CLEAR / 2 for g in self.guesses))

    def feed(self, t: float, bev: np.ndarray, turned: Optional[float], gone: Optional[float] = None,
             driving: bool = True) -> Optional[Follower]:
        """The next frame, taken at t; turned, gone: rad to the right and cm ahead since the last one fed (None: not
        measured); driving: the car was told to drive. Returns the best guess, None with none."""
        pts, pink = self.view.points(bev)
        for g in self.guesses:
            g.step(pts, t, turned, gone)
        self._choose()
        if self.sure:
            self.was, self._searched, self._searches = self.best.copy(), t, 0
        elif pts is not None and not self._fits and (t - self._searched >= self.AGAIN_S or not self._searches):
            self._searched = t
            self._search(t, pts, pink, driving)
            self._choose()
        return self.best

    @property
    def _fits(self) -> bool:
        return self.best is not None and self.best.fit >= self.SURE_FIT

    def _choose(self) -> None:
        """Keep the guesses that fit about as well as the best one, each place once."""
        kept: List[Follower] = []
        for g in sorted(self.guesses, key=lambda g: -g.fit):
            if not g.lost and (not kept or g.fit >= kept[0].fit - self.CLEAR) and not any(self._same(g, h) for h in kept):
                kept.append(g)
        self.guesses = kept

    def _same(self, a: Follower, b: Follower) -> bool:
        turn = (a.p[2] - b.p[2] + math.pi) % (2 * math.pi) - math.pi
        return (a.board is b.board and math.hypot(*(a.p[:2] - b.p[:2])) < self.SAME_CM and abs(turn) < self.SAME_RAD)

    def _search(self, t: float, pts: np.ndarray, pink: bool, driving: bool) -> None:
        """New guesses from this frame, beside those there are: twice near the place it was last sure of, then
        everywhere. A car that does not drive was carried away, and may be anywhere."""
        was, self._searches = self.was, self._searches + 1
        if was is not None and driving and self._searches % 3:
            found = [(was.board, *f) for f in find(was.board, pts, self.scale, (was.p[0], was.p[1]), most=3)]
        else:
            found = [(b, *f) for b in self.boards if b.pink == pink for f in find(b, pts, self.scale)]
        for board, p, on in found:
            g = Follower(board, p, t, on, self.scale)
            if was is not None and board is was.board:
                g.goes_on_from(was, self.PACE_CM_S if driving else 0.0)
            self.guesses.append(g)
