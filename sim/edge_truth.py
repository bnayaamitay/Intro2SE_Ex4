"""
Which of the lane finder's edge points lie on a real road edge line?

The simulator knows where the track's edge lines are. For every edge point the lane
finder picks, this maps the point to the floor (through the driver's bird's-eye view
and the car's pose when the frame was taken) and labels it true when it lies within
TOLERANCE_CM of an edge line. It also measures, for each point, what the candidate edge
checks of driver/edge_check.py would look at, and scores the checks:

    python -m sim.edge_truth [--workers 4] [--out output/edge_truth.md]

normal laps on 16 tracks (20 s each) and the 72 pushes of sim/pushes.py (8 s after each).
"""

from __future__ import annotations

import argparse
import math
import sys
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from driver.edge_check import far_side_fraction, line_thickness_cm
from driver.lane import Confidence
from driver.lines import line_mask, surface_color
from driver.params import Params
from sim.params import SimParams
from sim.pushes import AFTER_S, MAX_WORKERS, push_scenarios
from sim.race import Race, StepInfo
from sim.track import Track, load_track

TOLERANCE_CM = 2.0
RASTER_PX_PER_CM = 4.0
FAR_CMS = (3.0, 4.0, 5.0)
LAP_TRACKS = ("oval", "wide_oval", "dark_mat", "white_board", "random:1", "random:2", "random:3",
              "random:4", "random:5", "random:6", "board:1", "board:2", "board:3", "board:4",
              "long:1", "long:2")
LAP_S = 20.0
THICKNESS_GRID = (2.5, 3.0, 4.0, 5.0, 6.0)
RATIO_GRID = (1.5, 2.0, 2.5, 3.0, 4.0)      # thickness / the learned line thickness
LEARN_RATE = 0.2                             # like the road width's smoothing
MIN_FAR_FRAC = 0.5


@dataclass
class EdgePoint:
    track: str
    y: int
    side: str
    pos: float
    true: bool
    thickness_cm: float
    far_frac: Tuple[Optional[float], ...]     # one per FAR_CMS
    ratio: Optional[float] = None             # thickness / the line thickness learned so far


class _EdgeDistance:
    """Distance (cm) from any floor point to the nearest edge line of a track."""

    def __init__(self, track: Track):
        pts = np.asarray(track.points, float)
        n = len(pts)
        normals = []
        for i in range(n):
            h = track.heading_at_index(i)
            normals.append((-math.sin(h), math.cos(h)))        # to the right (y down)
        normals = np.asarray(normals)
        half = np.array([track.half_width_at(i) for i in range(n)])[:, None]
        edges = [pts + normals * half, pts - normals * half]
        allp = np.vstack(edges)
        self.origin = allp.min(axis=0) - 60.0
        size = np.ceil((allp.max(axis=0) + 60.0 - self.origin) * RASTER_PX_PER_CM).astype(int)
        img = np.full((size[1], size[0]), 255, np.uint8)
        for e in edges:
            poly = np.round((e - self.origin) * RASTER_PX_PER_CM).astype(np.int32)
            cv2.polylines(img, [poly], True, 0, 1)
        self.dist = cv2.distanceTransform(img, cv2.DIST_L2, 5) / RASTER_PX_PER_CM

    def __call__(self, p: np.ndarray) -> float:
        c = np.round((p - self.origin) * RASTER_PX_PER_CM).astype(int)
        if not (0 <= c[0] < self.dist.shape[1] and 0 <= c[1] < self.dist.shape[0]):
            return float("inf")
        return float(self.dist[c[1], c[0]])


def _slopes(xs: Sequence[float], ys: Sequence[int]) -> List[float]:
    """dx/drow at each point of one side, from its neighbours."""
    out = []
    for k in range(len(xs)):
        a, b = max(0, k - 1), min(len(xs) - 1, k + 1)
        out.append(0.0 if ys[b] == ys[a] else (xs[b] - xs[a]) / (ys[b] - ys[a]))
    return out


class EdgeProbe:
    """Steps a race and labels the edge points the driver picked in each frame."""

    def __init__(self, race: Race):
        self.race = race
        self.track_name = race.track.name
        self._dist = _EdgeDistance(race.track)
        self._states: deque = deque(maxlen=race.sim.video_delay_frames + 1)
        self.learned: Optional[float] = None   # typical edge line thickness (cm), from both-edge frames

    def step(self) -> Tuple[StepInfo, List[EdgePoint]]:
        self._states.append(replace(self.race.car.state))
        info = self.race.step()
        points = self.label_points(info, self._states[0])
        for pt in points:
            pt.ratio = None if self.learned is None else pt.thickness_cm / self.learned
        if info.result.confidence == Confidence.BOTH_EDGES and points:
            frame = float(np.median([pt.thickness_cm for pt in points]))
            self.learned = frame if self.learned is None else self.learned + LEARN_RATE * (frame - self.learned)
        return info, points

    def label_points(self, info: StepInfo, pose) -> List[EdgePoint]:
        drv = self.race.driver
        be, p = drv.birdseye, drv.params
        bev, valid = info.result.bev, be.valid
        mask = line_mask(bev, valid, p)
        surface = surface_color(bev, valid, p)
        fwd = np.array([math.cos(pose.heading), math.sin(pose.heading)])
        right = np.array([-fwd[1], fwd[0]])
        cam = np.array([pose.x, pose.y]) + fwd * self.race.sim.camera_to_rear_axle_cm
        out = []
        for side in ("left", "right"):
            picks = [(y, x) for y, s, x in drv.lane_finder.edge_points if s == side]
            if not picks:
                continue
            ys, xs = [y for y, _ in picks], [x for _, x in picks]
            for (y, x), slope in zip(picks, _slopes(xs, ys)):
                forward = be.row_to_forward_cm(y)
                lateral = (x - be.width_px / 2) / be.px_per_cm
                world = cam + fwd * forward + right * lateral
                fars = tuple(far_side_fraction(bev, valid, mask, surface, y, x, side, be.px_per_cm, f,
                                               p.line_diff_threshold / 2) for f in FAR_CMS)
                out.append(EdgePoint(self.track_name, y, side, x, self._dist(world) <= TOLERANCE_CM,
                                     line_thickness_cm(mask, y, x, side, slope, be.px_per_cm), fars))
        return out


# --- the runs ---------------------------------------------------------------------------

_PUSH, _RATIO = 2 + len(FAR_CMS), 3 + len(FAR_CMS)      # columns after the far fractions


def _rows(points: List[EdgePoint], push: bool) -> np.ndarray:
    """Compact rows for pickling: true, thickness, far fractions (NaN = not in view),
    from a push (1) or a lap (0), ratio to the learned thickness (NaN = none yet)."""
    return np.array([[pt.true, pt.thickness_cm] + [np.nan if f is None else f for f in pt.far_frac]
                     + [push, np.nan if pt.ratio is None else pt.ratio]
                     for pt in points], float).reshape(-1, 4 + len(FAR_CMS))


def _lap_job(name: str):
    r = Race(load_track(name), SimParams(), Params(), seed=0)
    probe, pts = EdgeProbe(r), []
    while not r.finished and r.index < round(LAP_S * r.sim.fps):
        pts += probe.step()[1]
    return name, _rows(pts, False)


def _push_job(sc):
    r = Race(load_track(sc.track), SimParams(), Params(), seed=0)
    probe, pts = EdgeProbe(r), []
    fps = r.sim.fps
    while not r.finished and r.index < round(sc.time_s * fps):
        probe.step()
    r.push(sc.angle_deg)
    while not r.finished and r.index < round((sc.time_s + AFTER_S) * fps):
        pts += probe.step()[1]
    return sc.track, _rows(pts, True)


def _job(task):
    kind, arg = task
    return _lap_job(arg) if kind == "lap" else _push_job(arg)


def collect(workers: int) -> Dict[str, np.ndarray]:
    tasks = [("lap", n) for n in LAP_TRACKS] + [("push", sc) for sc in push_scenarios()]
    if workers > 1:
        with ProcessPoolExecutor(workers) as pool:
            results = list(pool.map(_job, tasks))
    else:
        results = [_job(t) for t in tasks]
    by: Dict[str, List[np.ndarray]] = {}
    for name, rows in results:
        by.setdefault(name, []).append(rows)
    return {k: np.vstack(v) for k, v in by.items()}


def _rules():
    """(name, function rows -> kept bool array)."""
    out = [("none", lambda r: np.ones(len(r), bool))]
    for t in THICKNESS_GRID:
        out.append((f"thickness <= {t} cm", lambda r, t=t: r[:, 1] <= t))
    for i, f in enumerate(FAR_CMS):
        col = 2 + i
        out.append((f"far side {f:.0f} cm", lambda r, c=col: np.isnan(r[:, c]) | (r[:, c] >= MIN_FAR_FRAC)))
    for t in THICKNESS_GRID:
        for i, f in enumerate(FAR_CMS):
            col = 2 + i
            out.append((f"both: {t} cm, {f:.0f} cm",
                        lambda r, t=t, c=col: (r[:, 1] <= t) & (np.isnan(r[:, c]) | (r[:, c] >= MIN_FAR_FRAC))))
    ratio_ok = lambda r, k: np.isnan(r[:, _RATIO]) | (r[:, _RATIO] <= k)
    for k in RATIO_GRID:
        out.append((f"learned x{k}", lambda r, k=k: ratio_ok(r, k)))
        for i, f in enumerate(FAR_CMS):
            col = 2 + i
            out.append((f"learned x{k} and far side {f:.0f} cm",
                        lambda r, k=k, c=col: ratio_ok(r, k) & (np.isnan(r[:, c]) | (r[:, c] >= MIN_FAR_FRAC))))
    return out


def score(data: Dict[str, np.ndarray]):
    """Per rule: (name, false dropped, true dropped, worst track's true dropped, track,
    false dropped in pushes, true dropped in laps)."""
    allr = np.vstack(list(data.values()))
    true, false = allr[:, 0] == 1, allr[:, 0] == 0
    push = allr[:, _PUSH] == 1
    out = []
    for name, keep in _rules():
        k = keep(allr)
        fd = float((~k & false).sum() / max(false.sum(), 1))
        td = float((~k & true).sum() / max(true.sum(), 1))
        fd_push = float((~k & false & push).sum() / max((false & push).sum(), 1))
        td_lap = float((~k & true & ~push).sum() / max((true & ~push).sum(), 1))
        worst, worst_track = 0.0, "-"
        for t, rows in data.items():
            tt = rows[:, 0] == 1
            if tt.sum():
                v = float((~keep(rows) & tt).sum() / tt.sum())
                if v > worst:
                    worst, worst_track = v, t
        out.append((name, fd, td, worst, worst_track, fd_push, td_lap))
    return out


def markdown(data: Dict[str, np.ndarray]) -> str:
    allr = np.vstack(list(data.values()))
    n_true, n_false = int((allr[:, 0] == 1).sum()), int((allr[:, 0] == 0).sum())
    lines = [f"Edge points: {n_true} true, {n_false} false (within {TOLERANCE_CM:.0f} cm of an edge line).", "",
             "| Track | Points | False in laps | False after pushes |", "|---|---|---|---|"]
    for t, rows in data.items():
        lap, pu = rows[rows[:, _PUSH] == 0], rows[rows[:, _PUSH] == 1]
        pct = lambda r: f"{100 * (r[:, 0] == 0).mean():.0f} %" if len(r) else "-"
        lines.append(f"| {t} | {len(rows)} | {pct(lap)} | {pct(pu)} |")
    lines += ["", "| Rule | False dropped | True dropped | Worst track (true dropped) | False dropped, pushes "
              "| True dropped, laps | OK |", "|---|---|---|---|---|---|---|"]
    for name, fd, td, worst, wt, fdp, tdl in sorted(score(data), key=lambda r: -r[1]):
        ok = "yes" if td <= 0.02 and worst <= 0.05 else ""
        lines.append(f"| {name} | {100 * fd:.1f} % | {100 * td:.1f} % | {wt} {100 * worst:.1f} % "
                     f"| {100 * fdp:.1f} % | {100 * tdl:.1f} % | {ok} |")
    return "\n".join(lines) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Label the lane finder's edge points with the track's truth.")
    ap.add_argument("--workers", type=int, default=MAX_WORKERS, help=f"parallel races (1-{MAX_WORKERS})")
    ap.add_argument("--out", help="also write the table to this file")
    ap.add_argument("--save", help="also save the raw points (.npz), for more analysis")
    args = ap.parse_args(argv)
    if not 1 <= args.workers <= MAX_WORKERS:
        print(f"--workers must be 1-{MAX_WORKERS}", file=sys.stderr)
        return 2
    data = collect(args.workers)
    if args.save:
        np.savez_compressed(args.save, **{k.replace(":", "_"): v for k, v in data.items()})
    text = markdown(data)
    print(text)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            f.write(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
