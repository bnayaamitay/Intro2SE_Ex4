"""
A race track as data: a smooth closed center line, the road width along it,
and how it is drawn (style).

Coordinates are cm on the floor, x to the right and y DOWN (like an image), so
the drawn track can be used as a picture directly. Heading is the direction
(cos h, sin h); the car's right side is (-sin h, cos h).

The track also answers the questions the race needs: where along the lap is
a point (arc length s), and how far is it to the side of the center line.
"""

from __future__ import annotations

import copy
import dataclasses
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Tuple, Union

import numpy as np

from core import car_specs

SAMPLES_PER_SEGMENT = 50


def _catmull_rom(ctrl: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Dense points of the closed Catmull-Rom curve through ctrl, and the index of
    each control point in that dense list."""
    n = len(ctrl)
    t = np.linspace(0, 1, SAMPLES_PER_SEGMENT, endpoint=False)[:, None]
    parts = []
    for i in range(n):
        p0, p1, p2, p3 = ctrl[i - 1], ctrl[i], ctrl[(i + 1) % n], ctrl[(i + 2) % n]
        parts.append(0.5 * (2 * p1 + (p2 - p0) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t ** 2
                            + (3 * p1 - p0 - 3 * p2 + p3) * t ** 3))
    return np.vstack(parts), np.arange(n) * SAMPLES_PER_SEGMENT


def _arc_lengths(pts: np.ndarray) -> Tuple[np.ndarray, float]:
    """Arc length at each point of a closed polyline, and the total length."""
    seg = np.linalg.norm(np.diff(np.vstack([pts, pts[:1]]), axis=0), axis=1)
    return np.concatenate([[0.0], np.cumsum(seg[:-1])]), float(seg.sum())


def _resample(dense: np.ndarray, values: np.ndarray, step_cm: float):
    """Points (and values) every step_cm along a closed dense polyline."""
    s, total = _arc_lengths(dense)
    n = max(3, int(round(total / step_cm)))
    target = np.arange(n) * (total / n)
    s_closed = np.append(s, total)
    out = np.column_stack([np.interp(target, s_closed, np.append(dense[:, k], dense[0, k]))
                           for k in range(2)])
    vals = np.interp(target, s_closed, np.append(values, values[0]))
    return out, vals


@dataclass
class Track:
    name: str
    points: np.ndarray          # (M, 2) center line, about 1 cm apart, closed (no repeated point)
    widths: np.ndarray          # (M,) road width in cm at each point
    style: str                  # "white_paper", "pink_paper" or "dark_mat"
    sheet_cm: Tuple[float, float]   # paper / mat size; the track lies inside [0, w] x [0, h]
    floor: str                  # what is around the sheet: a key of sim.draw.FLOORS
    line_cm: float = 1.0        # edge line width
    control_points: Optional[np.ndarray] = field(default=None, repr=False, compare=False)
    control_widths: Optional[np.ndarray] = field(default=None, repr=False, compare=False)
    center_line: bool = True    # a dashed line in the middle of the road
    start_cm: float = 0.0       # where a race starts, along the center line (a straight: the car
                                # must see the road ahead from its first frame)
    paper_floor: Optional[str] = None   # set when put on another floor ("<name>@<floor>"): the
                                        # floor it was made with, so its paper is drawn the same
    # A real track's lines as they are drawn (closed, in cm, in the driving direction), traced from a
    # picture; None: a line runs at half the road's width from the center line. A hand-drawn road's
    # corners are not that regular: the real mat's outer line turns nearly square corners.
    left_line: Optional[np.ndarray] = field(default=None, repr=False, compare=False)
    right_line: Optional[np.ndarray] = field(default=None, repr=False, compare=False)
    dashes: Optional[List[np.ndarray]] = field(default=None, repr=False, compare=False)   # its center line's
    marks: list = field(default_factory=list, repr=False, compare=False)   # [(BGR, polygon)]: a drawn sign
    surface: str = "tiles"      # what the car drives on (core.car_specs.SURFACES): its speeds differ

    def __post_init__(self):
        self.points = np.asarray(self.points, float)
        self.widths = np.asarray(self.widths, float)
        self.sheet_cm = tuple(float(v) for v in self.sheet_cm)
        self.s, self.length = _arc_lengths(self.points)
        self.left_line, self.right_line = (None if line is None else np.asarray(line, float).reshape(-1, 2)
                                           for line in (self.left_line, self.right_line))
        self._edges = [self.widths / 2 if line is None else self._line_distance(line, side)
                       for line, side in ((self.left_line, -1), (self.right_line, 1))]

    def _line_distance(self, line: np.ndarray, side: int) -> np.ndarray:
        """(M,) cm from every center-line point to a drawn line, straight to that side of the road."""
        d = np.roll(self.points, -1, axis=0) - np.roll(self.points, 1, axis=0)
        d /= np.linalg.norm(d, axis=1, keepdims=True)
        out = side * np.stack([-d[:, 1], d[:, 0]], axis=1)          # to the right of the road, or to its left
        a, ab = line, np.roll(line, -1, axis=0) - line
        cross = lambda p, q: p[..., 0] * q[..., 1] - p[..., 1] * q[..., 0]
        pa = a[None] - self.points[:, None]                         # where point + u * out meets a + v * ab
        den = cross(out[:, None], ab[None])
        with np.errstate(divide="ignore", invalid="ignore"):
            u, v = cross(pa, ab[None]) / den, cross(pa, out[:, None]) / den
        u = np.where((v >= 0) & (v <= 1) & (u > 0), u, np.inf).min(axis=1)
        nearest = np.linalg.norm(pa, axis=2).min(axis=1)
        return np.where(np.isfinite(u), u, nearest)

    # --- building and saving --------------------------------------------------

    @classmethod
    def from_control_points(cls, name, control_pts, width_cm, style, sheet_cm, floor,
                            line_cm: float = 1.0, step_cm: float = 1.0) -> "Track":
        """A smooth track through control points. width_cm is one number or one per control point."""
        ctrl = np.asarray(control_pts, float)
        cw = np.broadcast_to(np.asarray(width_cm, float), (len(ctrl),)).copy()
        dense, ctrl_idx = _catmull_rom(ctrl)
        # width along the dense curve: linear between control points (closed)
        dense_w = np.interp(np.arange(len(dense)), np.append(ctrl_idx, len(dense)), np.append(cw, cw[0]))
        pts, widths = _resample(dense, dense_w, step_cm)
        return cls(name, pts, widths, style, sheet_cm, floor, line_cm, ctrl, cw)

    def to_json(self, path: Union[str, Path]) -> None:
        ctrl = self.points if self.control_points is None else self.control_points
        cw = self.widths if self.control_widths is None else self.control_widths
        width = float(cw[0]) if np.all(cw == cw[0]) else [float(w) for w in cw]
        data = {"name": self.name, "style": self.style, "floor": self.floor,
                "sheet_cm": list(self.sheet_cm), "line_cm": self.line_cm, "width_cm": width,
                "center_line": self.center_line,
                **({"start_cm": self.start_cm} if self.start_cm else {}),
                "control_points": [[float(x), float(y)] for x, y in ctrl]}
        points = lambda a: [[float(x), float(y)] for x, y in np.asarray(a, float)]
        if self.surface != "tiles":
            data["surface"] = self.surface
        for key in ("left_line", "right_line"):
            if getattr(self, key) is not None:
                data[key] = points(getattr(self, key))
        if self.dashes is not None:
            data["dashes"] = [points(d) for d in self.dashes]
        if self.marks:
            data["marks"] = [{"bgr": [int(c) for c in bgr], "points": points(p)} for bgr, p in self.marks]
        Path(path).write_text(json.dumps(data, indent=1), encoding="utf-8")

    @classmethod
    def from_json(cls, path: Union[str, Path]) -> "Track":
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        track = cls.from_control_points(d["name"], d["control_points"], d["width_cm"], d["style"],
                                        d["sheet_cm"], d["floor"], d.get("line_cm", 1.0))
        drawn = {key: np.array(d[key], float) for key in ("left_line", "right_line") if key in d}
        if "dashes" in d:
            drawn["dashes"] = [np.array(dash, float) for dash in d["dashes"]]
        if "marks" in d:
            drawn["marks"] = [(tuple(m["bgr"]), np.array(m["points"], float)) for m in d["marks"]]
        if drawn or "surface" in d:
            track = dataclasses.replace(track, surface=d.get("surface", "tiles"), **drawn)
        track.center_line = bool(d.get("center_line", True))
        track.start_cm = float(d.get("start_cm", 0.0))
        return track

    def scaled(self, k: float) -> "Track":
        """The same track k times bigger (sheet, road, edge lines and center line)."""
        if k == 1.0:
            return self
        ctrl = None if self.control_points is None else self.control_points * k
        cw = None if self.control_widths is None else self.control_widths * k
        return Track(self.name, self.points * k, self.widths * k, self.style,
                     (self.sheet_cm[0] * k, self.sheet_cm[1] * k), self.floor, self.line_cm * k, ctrl, cw,
                     self.center_line, self.start_cm * k,
                     left_line=None if self.left_line is None else self.left_line * k,
                     right_line=None if self.right_line is None else self.right_line * k,
                     dashes=None if self.dashes is None else [d * k for d in self.dashes],
                     marks=[(bgr, p * k) for bgr, p in self.marks], surface=self.surface)

    # --- questions about the track --------------------------------------------

    def _segment(self, i: int):
        a, b = self.points[i], self.points[(i + 1) % len(self.points)]
        return a, b

    def pose_at(self, s: float) -> Tuple[float, float, float]:
        """(x, y, heading) of the center line at arc length s (wraps around the lap)."""
        s = s % self.length
        i = int(np.searchsorted(self.s, s, side="right") - 1)
        a, b = self._segment(i)
        seg = float(np.linalg.norm(b - a)) or 1.0
        f = (s - self.s[i]) / seg
        x, y = a + f * (b - a)
        return float(x), float(y), math.atan2(b[1] - a[1], b[0] - a[0])

    def half_width_at(self, index: int) -> float:
        return float(self.widths[index % len(self.widths)] / 2)

    def edge_cm(self, index: int, lateral: float) -> float:
        """How far the road reaches from center-line point index, to the side of lateral (+ = right):
        to the line drawn there, or half the road's width."""
        edge = self._edges[1 if lateral > 0 else 0]
        return float(edge[index % len(edge)])

    def locate(self, p, hint: Optional[int] = None, window_cm: float = 40.0) -> Tuple[int, float, float]:
        """Nearest center-line spot to point p: (index, arc length s, lateral cm, + = right).

        With a hint (an index from the last call) only the part of the track within
        window_cm of it is searched, so a nearby section of track is never picked."""
        p = np.asarray(p, float)
        n = len(self.points)
        if hint is None:
            cand = np.arange(n)
        else:
            ds = np.abs(self.s - self.s[hint % n])
            ds = np.minimum(ds, self.length - ds)
            cand = np.flatnonzero(ds <= window_cm)
        j = int(cand[np.argmin(np.linalg.norm(self.points[cand] - p, axis=1))])

        best = None
        for i in ((j - 1) % n, j):
            if hint is not None and i not in set(cand.tolist()):
                continue
            a, b = self._segment(i)
            d = b - a
            seg2 = float(d @ d) or 1e-12
            f = min(1.0, max(0.0, float((p - a) @ d) / seg2))
            foot = a + f * d
            dist = float(np.linalg.norm(p - foot))
            if best is None or dist < best[0]:
                best = (dist, i, f, foot, d)
        _, i, f, foot, d = best
        tangent = d / (np.linalg.norm(d) or 1.0)
        right = np.array([-tangent[1], tangent[0]])
        s = (self.s[i] + f * math.sqrt(float(d @ d))) % self.length
        return j, float(s), float((p - foot) @ right)


def oval_track(sheet_cm=(84.1, 118.9), width_cm: float = 20.0, margin_cm: float = 6.0) -> Track:
    """A simple oval filling the sheet (minus half the road and a margin), on white paper."""
    w, h = sheet_cm
    inset = width_cm / 2 + margin_cm
    a = np.linspace(0, 2 * math.pi, 48, endpoint=False)
    ctrl = np.c_[w / 2 + (w / 2 - inset) * np.cos(a), h / 2 + (h / 2 - inset) * np.sin(a)]
    return Track.from_control_points("oval", ctrl, width_cm, "white_paper", sheet_cm, "tiles")


TRACKS_DIR = Path(__file__).parent / "tracks"
REAL_BOARDS = ("real_mat", "real_mat2", "real_board", "real_board2")      # the boards the real car drives on, at their real size
TRACK_NAMES = ("dark_mat, white_board, real_mat, real_mat2, real_board, real_board2, oval, wide_oval, "
               "random:<number>, long:<number>, board:<number>, narrow:<number>; "
               "<name>@<floor> puts any of them on another floor")


def tightest_turn_cm(track: Track) -> float:
    """Radius (cm) of the track's tightest turn, center line."""
    from sim.generate import _curvature
    return float(1.0 / _curvature(track.points).max())


def fit_to_car(track: Track) -> Track:
    """The track scaled so its tightest turn is car_specs.TIGHTEST_TURN_CM (the shape is kept)."""
    return track.scaled(car_specs.TIGHTEST_TURN_CM / tightest_turn_cm(track))


def load_track(name: str) -> Track:
    """A track by name: "dark_mat", "white_board", "real_mat" (the real pink mat, at its real
    size), "real_mat2", "real_board" and "real_board2" (the second pink mat and the two white boards,
    the same way), "oval", "wide_oval", "random:<seed>"
    (a random A0 track), "long:<seed>" (a long random track on a 3 x 4 m mat) or
    "board:<seed>" (a hand-drawn 70 x 100 cm board, light pink or white), "narrow:<seed>"
    (the same with 12-15 cm roads and very tight turns, at real size), the title of a
    saved track (tracks/, see sim/library.py) or the path of a track .json file.

    wide_oval is a bigger oval (120 x 160 cm sheet, turns of about 31 cm radius); the
    others have tighter turns.

    "<name>@<floor>" is the same track on another floor (a key of sim.draw.FLOORS)."""
    if "@" in name:
        base, floor = name.rsplit("@", 1)
        from sim.draw import FLOORS
        if floor in FLOORS:
            inner = load_track(base)
            track = copy.copy(inner)
            plain = inner.name if inner.paper_floor is None else inner.name.rsplit("@", 1)[0]
            track.paper_floor = inner.paper_floor or inner.floor
            track.name, track.floor = f"{plain}@{floor}", floor
            return track
        try:
            return _load_plain(name)
        except ValueError:
            raise ValueError(f"unknown floor {floor!r} in {name!r}; floors: {', '.join(FLOORS)}") from None
    return _load_plain(name)


def _load_plain(name: str) -> Track:
    if name in ("dark_mat", "white_board"):
        return fit_to_car(Track.from_json(TRACKS_DIR / f"{name}.json"))
    if name in REAL_BOARDS:                 # not scaled: some of their turns are tighter than the car's
        return Track.from_json(TRACKS_DIR / f"{name}.json")
    if name == "oval":
        return oval_track()
    if name == "wide_oval":
        track = oval_track(sheet_cm=(120.0, 160.0), width_cm=18.0)
        track.name = "wide_oval"
        return track
    for prefix, kind in (("random:", "a0"), ("long:", "long"), ("board:", "board"), ("narrow:", "narrow")):
        if name.startswith(prefix) and name[len(prefix):].isdigit():
            from sim.generate import generate_track
            return generate_track(int(name[len(prefix):]), kind)
    from sim import library
    if name.lower().endswith(".json") and Path(name).is_file():
        return library.load(name)[0]
    saved = library.find(name, library.TRACKS_HOME)
    if saved is not None:
        return library.load(saved)[0]
    raise ValueError(f"unknown track {name!r}; use one of: {TRACK_NAMES}, a saved track's title or a .json file")
