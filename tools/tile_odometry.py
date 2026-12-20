"""
Where the car went and how fast, from a recording on a tiled floor: the grout lines between
the tiles are a square grid (TILE_CM apart). In the bird's-eye view (in cm) the nearest line
of each family gives the car's place across that family, modulo one tile, and the lines'
angle gives its heading. Followed from frame to frame (the car moves far less than half a
tile between frames, even at full speed), they give the car's place on the floor relative to
where it started, and its speed per speed command.

Unlike tools/speed_from_video.py (road dashes a few cm apart, which a fast car passes in one
frame and so reads as slow), a tile is long enough that no speed is mistaken for another.

    python -m tools.tile_odometry --video output/car_X_original.mp4 --csv output/car_X.csv

The camera (lens and mount) is read from the recording's car_X_camera.json. The heading must
stay within 40 degrees of the line the car started along (a quarter turn swaps the families).

Checked 2026-12-18 against a phone video from above (car_20261218_140102, 6 %): the car
crossed three tiles (1.35 m, measured with the phone's ruler) in about 19 s.
"""

from __future__ import annotations

import argparse
import csv
import math
import sys
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from core.controls import FRAME_HEIGHT, FRAME_WIDTH

TILE_CM = 45.0              # measured 2026-12-18 with the phone's ruler: 3 tiles = 1.35 m (one 46 cm)
MAX_FORWARD_CM = 35.0       # farther, the grout is a pixel thin at the camera's 3 cm and fades out
LINE_HIGHPASS_CM = 1.0      # the floor's slow shading is taken out over this distance...
LINE_DARKER = 6.0           # ...and a grout pixel is at least this much darker than around it
MIN_LINE_CM = 8.0           # a grout line is at least this long in view
MAX_SPEED_CM_S = 200.0      # faster than the car goes at 100 %: a reading that says more is a wrong line
SPEED_FROM = 5              # the speed that carries a place over a gap: the median of this many steps
MAX_GAP_S = 0.5             # the speed counts only steps between readings this close: over a longer gap
                            # the place can land a tile off (2026-12-18, car_20261218_155112: one
                            # start at 8 % from a stop read 102 cm in 2.8 s, a tile too many)
SETTLE_S = 1.0              # the car reaches a new command's speed about this late (0.9 s, 2026-12-16)


@dataclass
class Grid:
    """The grid seen in one frame, in the car's frame (cm, lateral + right, forward)."""
    heading: float                  # rad, + = the car turned right of the grid's forward axis
    along: Optional[float]          # signed distance to the nearest line along the car's way...
    across: Optional[float]         # ...and to the nearest line across it (None: not seen)


def _px_to_cm(x: np.ndarray, y: np.ndarray, shape: Tuple[int, int], ppc: float, near_cm: float):
    h, w = shape
    return (x - w / 2) / ppc, near_cm + (h - y) / ppc


def grout_mask(bev: np.ndarray, valid: np.ndarray, ppc: float, near_cm: float) -> np.ndarray:
    """Pixels darker than the floor around them, near enough to be seen sharply."""
    g = cv2.cvtColor(bev, cv2.COLOR_BGR2GRAY).astype(np.float32) if bev.ndim == 3 else bev.astype(np.float32)
    hp = g - cv2.GaussianBlur(g, (0, 0), LINE_HIGHPASS_CM * ppc)
    inner = cv2.erode(valid.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    rows = np.arange(g.shape[0])[:, None]
    near = near_cm + (g.shape[0] - rows) / ppc <= MAX_FORWARD_CM
    return (hp < -LINE_DARKER) & inner & near


def find_grid(bev: np.ndarray, valid: np.ndarray, ppc: float, near_cm: float) -> Optional[Grid]:
    """The strongest grout line of each family; None when no line is seen."""
    mask = grout_mask(bev, valid, ppc, near_cm).astype(np.uint8) * 255
    lines = cv2.HoughLines(mask, 1, np.pi / 180, int(MIN_LINE_CM * ppc))
    if lines is None:
        return None
    found: Dict[str, Tuple[float, np.ndarray]] = {}     # family -> (heading, a point on it, cm)
    for rho, theta in lines[:, 0]:
        x0, y0 = rho * math.cos(theta), rho * math.sin(theta)
        xs = np.array([x0 - 100 * math.sin(theta), x0 + 100 * math.sin(theta)])
        ys = np.array([y0 + 100 * math.cos(theta), y0 - 100 * math.cos(theta)])
        lat, fwd = _px_to_cm(xs, ys, mask.shape, ppc, near_cm)
        d_lat, d_fwd = lat[1] - lat[0], fwd[1] - fwd[0]
        if abs(d_fwd) >= abs(d_lat):                    # along the car's way
            family, heading = "along", -math.atan(d_lat / d_fwd)
        else:
            family, heading = "across", math.atan(d_fwd / d_lat)
        if family not in found:                          # HoughLines gives the strongest first
            found[family] = (heading, np.array([lat[0], fwd[0]]))
        if len(found) == 2:
            break
    heading = float(np.mean([h for h, _ in found.values()]))
    s, c = math.sin(heading), math.cos(heading)
    along = across = None
    if "along" in found:
        along = float(np.dot([c, s], found["along"][1]))
    if "across" in found:
        across = float(np.dot([-s, c], found["across"][1]))
    return Grid(heading, along, across)


class Unwrap:
    """A place known only modulo one tile, followed over time: each reading is put on the
    tile nearest to where the last speed says the car is now."""

    def __init__(self, tile: float = TILE_CM):
        self.tile = tile
        self.value: Optional[float] = None
        self.t: Optional[float] = None
        self.speed = 0.0
        self._steps: List[float] = []

    def update(self, t: float, reading: float) -> float:
        if self.value is None:
            self.value, self.t = reading, t
            return reading
        predicted = self.value + self.speed * (t - self.t)
        value = reading + self.tile * round((predicted - reading) / self.tile)
        if t > self.t:
            step = float(np.clip((value - self.value) / (t - self.t), -MAX_SPEED_CM_S, MAX_SPEED_CM_S))
            self._steps = (self._steps + [step])[-SPEED_FROM:]
            self.speed = float(np.median(self._steps))       # one wrong line does not run away
        self.value, self.t = value, t
        return value


@dataclass
class Pose:
    t: float
    x: Optional[float]      # cm across the start line (+ right), None: not seen this frame
    y: Optional[float]      # cm along the start line (+ forward)
    heading_deg: Optional[float]


def follow(times: Sequence[float], grids: Sequence[Optional[Grid]], tile: float = TILE_CM,
           commands: Optional[Sequence[float]] = None, settle_s: float = SETTLE_S) -> List[Pose]:
    """The car's place on the floor in every frame, relative to where it was first seen.
    The car's place across a family is minus the distance to its line. With commands, a car
    told to stop settle_s ago stands still, so a gap in the readings carries no speed over
    (2026-12-18, car_20261218_140102: lines across the way were seen in 14 % of the frames,
    and the last speed carried through the stop put the car two tiles on)."""
    ux, uy = Unwrap(tile), Unwrap(tile)
    x0 = y0 = None
    out = []
    since = times[0] if len(times) else 0.0
    for i, (t, g) in enumerate(zip(times, grids)):
        if commands is not None:
            if i and commands[i] != commands[i - 1]:
                since = t
            if commands[i] == 0 and t - since >= settle_s:
                for u in (ux, uy):
                    u.speed, u._steps = 0.0, []
        x = y = h = None
        if g is not None:
            h = math.degrees(g.heading)
            if g.along is not None:
                x = ux.update(t, -g.along)
                x0 = x if x0 is None else x0
                x -= x0
            if g.across is not None:
                y = uy.update(t, -g.across)
                y0 = y if y0 is None else y0
                y -= y0
        out.append(Pose(t, x, y, h))
    return out


def speed_table(poses: Sequence[Pose], commands: Sequence[float], settle_s: float = SETTLE_S
                ) -> Dict[int, Tuple[float, float]]:
    """(cm/s, seconds) per speed command: the forward distance between frames where it was
    seen (at most MAX_GAP_S apart), over their time, leaving out settle_s after each change
    of command."""
    dist: Dict[int, float] = {}
    time: Dict[int, float] = {}
    since, last = poses[0].t if poses else 0.0, None
    for i, p in enumerate(poses):
        if i and commands[i] != commands[i - 1]:
            since, last = p.t, None
        if p.y is None:
            continue
        if last is not None and p.t - since >= settle_s and p.t - last.t <= MAX_GAP_S:
            c = int(round(commands[i]))
            dist[c] = dist.get(c, 0.0) + (p.y - last.y)
            time[c] = time.get(c, 0.0) + (p.t - last.t)
        last = p
    return {c: (dist[c] / time[c], time[c]) for c in dist if time[c] > 0}


NEW_LINE_CM = 3.0           # a line read this much farther than the last reading is the next line; a
                            # line read a little nearer, then farther, then nearer again around
                            # CROSS_AT_CM is one passing, not two (2026-12-18: 6 % read 10.5 cm/s,
                            # the phone video about 7). A new line first seen already past the mark
                            # (at 20 %, often first seen at 13-15 cm) is a passing not timed: the
                            # two tiles around it would read as one (31 cm/s, not about 42)
CROSS_AT_CM = 20.0          # a line across the way is timed when it passes this far ahead: the middle
                            # of where the lines are seen sharply (10-35 cm)


MAX_UNSEEN_TILES = 3        # a span of more tiles than this between two timed passings is not counted
UNSEEN_TOLERANCE = 0.4      # tiles: how far a span's time may be from its count of tiles, measured in
                            # the command's one-tile time; under 0.5, so 2 and 3 tiles never mix up
                            # (2026-12-20, car_20261220_100253 at 30 %: 0.81 and 0.78 s for one tile
                            # in one run, 1.80 s for two with one unseen between in another: 2.3)


def crossings(times: Sequence[float], grids: Sequence[Optional[Grid]], at_cm: float = CROSS_AT_CM
              ) -> List[float]:
    """The times lines across the way pass at_cm ahead of the camera, between two readings
    at most MAX_GAP_S apart. Each passing is one tile driven. The distance a line is seen at
    is off as much as the camera's angle is (no C on a bare floor), but it is off the same
    way for every line, so the time between two passings is not: 2026-12-18, car_20261218_155112
    at 8 % read 25-27 cm/s from the lines' movement in view, the phone video about 20."""
    out: List[float] = []
    last, armed = None, False
    for t, g in zip(times, grids):
        if g is None or g.across is None:
            continue
        d = g.across
        gap = last is None or t - last[0] > MAX_GAP_S
        if last is None or d > last[1] + (1.0 if gap else NEW_LINE_CM):    # a new line came into view
            # (after a gap the same line can only be nearer: a farther one is the next)
            if armed or d <= at_cm:
                out.append(math.nan)          # a passing went unseen: the tiles around it are not timed
            armed = d > at_cm
        elif armed and d <= at_cm:
            out.append(math.nan if gap else last[0] + (t - last[0]) * (last[1] - at_cm) / (last[1] - d))
            armed = False
        last = (t, d)
    return out


def speed_by_crossings(cross: Sequence[float], times: Sequence[float], commands: Sequence[float],
                       tile: float = TILE_CM, settle_s: float = SETTLE_S) -> Dict[int, Tuple[float, int]]:
    """(cm/s, tiles timed) per speed command: one tile between two passings in a row, both
    under the same command and settle_s or more after it was given. A span with passings
    unseen between counts as that many tiles more, when its time agrees."""
    times = np.asarray(times, float)
    starts = [times[0]] + [times[i] for i in range(1, len(times)) if commands[i] != commands[i - 1]]

    def command_at(t: float) -> Tuple[float, float]:
        i = max(0, int(np.searchsorted(times, t, side="right")) - 1)
        start = max(s for s in starts if s <= times[i])
        return commands[i], start

    timed = [(i, x) for i, x in enumerate(cross) if not math.isnan(x)]
    spans = []                                  # (command, seconds, passings unseen between)
    for (i, a), (j, b) in zip(timed, timed[1:]):
        (ca, sa), (cb, sb) = command_at(a), command_at(b)
        if ca != cb or sa != sb or a - sa < settle_s or ca == 0:
            continue
        spans.append((int(round(ca)), b - a, j - i - 1))
    one = {c: float(np.median([s for cc, s, k in spans if cc == c and k == 0]))
           for c in {c for c, _, k in spans if k == 0}}
    secs: Dict[int, float] = {}
    count: Dict[int, int] = {}
    for c, s, k in spans:
        n = 1
        if k:
            # passings unseen between two timed ones (at 30 %, about 60 % of them): the tiles
            # are counted when the unseen markers and the time agree on how many
            if c not in one or k + 1 > MAX_UNSEEN_TILES:
                continue
            n = k + 1
            if abs(s / one[c] - n) > UNSEEN_TOLERANCE:
                continue
        secs[c] = secs.get(c, 0.0) + s
        count[c] = count.get(c, 0) + n
    return {c: (count[c] * tile / secs[c], count[c]) for c in secs}


def read_grids(video: str, n: int, birdseye) -> List[Optional[Grid]]:
    cap = cv2.VideoCapture(video)
    out = []
    for _ in range(n):
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.resize(frame, (FRAME_WIDTH, FRAME_HEIGHT), interpolation=cv2.INTER_AREA)
        bev, valid = birdseye.warp(frame)
        out.append(find_grid(bev, valid, birdseye.px_per_cm, birdseye.near_cm))
    return out


def main(argv=None) -> int:
    from driver.birdseye import BirdsEye
    from driver.params import Params
    from tools.speed_from_video import calibration_for

    ap = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    ap.add_argument("--video", required=True)
    ap.add_argument("--csv", required=True)
    ap.add_argument("--tile", type=float, default=TILE_CM, help="the tile's side (cm)")
    ap.add_argument("--settle", type=float, default=SETTLE_S)
    ap.add_argument("--camera-file", default=None)
    ap.add_argument("--out", help="write t, command, x, y, heading per frame to this CSV")
    a = ap.parse_args(argv)
    params = Params()
    calibration, note = calibration_for(a.video, a.camera_file, params, "car")
    print(note)
    with open(a.csv, newline="") as f:
        rows = list(csv.DictReader(f))
    grids = read_grids(a.video, len(rows), BirdsEye(params, calibration))
    rows = rows[:len(grids)]
    times = [float(r["time"]) for r in rows]
    commands = [float(r["speed"]) for r in rows]
    poses = follow(times, grids, a.tile, commands, a.settle)
    seen = sum(p.y is not None for p in poses)
    print(f"{len(poses)} frames: a line across the way in {seen}, along it in "
          f"{sum(p.x is not None for p in poses)}")
    print(f"speed per command, from the time between lines passing ({a.settle:g} s after each "
          f"change left out):")
    cross = crossings(times, grids)
    for c, (v, n) in sorted(speed_by_crossings(cross, times, commands, a.tile, a.settle).items()):
        print(f"{c:4d} %  {v:6.1f} cm/s   over {n} tiles")
    print("from the lines' movement in view (off as much as the camera's angle is):")
    for c, (v, secs) in sorted(speed_table(poses, commands, a.settle).items()):
        print(f"{c:4d} %  {v:6.1f} cm/s   over {secs:5.1f} s")
    last = {}
    for p in poses:
        for k in ("x", "y", "heading_deg"):
            if getattr(p, k) is not None:
                last[k] = getattr(p, k)
    print("at the end, from the start: " + ", ".join(f"{k} {v:+.1f}" for k, v in last.items()))
    if a.out:
        with open(a.out, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["time", "speed", "x_cm", "y_cm", "heading_deg"])
            for p, c in zip(poses, commands):
                w.writerow([f"{p.t:.3f}", c] + ["" if v is None else f"{v:.2f}" for v in (p.x, p.y, p.heading_deg)])
    return 0


if __name__ == "__main__":
    sys.exit(main())
