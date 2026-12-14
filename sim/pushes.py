"""
The push benchmark: how often the driver gets back on the road after the car is
turned off its line (a bump or a hand) at a moment it is not told about.

    python -m sim.pushes                       # 72 pushes, 4 workers
    python -m sim.pushes --params params/tuned.json --out output/pushes.md
    python -m sim.pushes --no-reverse          # as the real car without --allow-reverse

Each push is a headless race (5 s off the road ends it as stuck): drive to the push
time, turn the car, and watch for 8 s. Recovered = not stuck.
"""

from __future__ import annotations

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

from driver.params import Params, load_params
from sim.params import SimParams
from sim.race import Race
from sim.track import load_track

TRACKS = ("oval", "dark_mat", "white_board")
TIMES_S = (2.0, 4.0, 6.0)
ANGLES_DEG = (-120.0, -90.0, -60.0, -40.0, 40.0, 60.0, 90.0, 120.0)
AFTER_S = 8.0
MAX_WORKERS = 4


@dataclass(frozen=True)
class PushScenario:
    track: str
    time_s: float
    angle_deg: float


@dataclass
class PushResult:
    track: str
    time_s: float
    angle_deg: float
    exits: int
    stuck: bool
    back_s: Optional[float]      # from the first exit until it ended, None if it did not


def push_scenarios() -> List[PushScenario]:
    return [PushScenario(t, s, a) for t in TRACKS for s in TIMES_S for a in ANGLES_DEG]


def run_push(params: Params, sc: PushScenario, after_s: float = AFTER_S, can_reverse: bool = True,
             sim: Optional[SimParams] = None) -> PushResult:
    """One push: race to sc.time_s, turn the car by sc.angle_deg, and run on for after_s."""
    r = Race(load_track(sc.track), sim or SimParams(), params, seed=0, can_reverse=can_reverse)
    fps = r.sim.fps
    while not r.finished and r.index < round(sc.time_s * fps):
        r.step()
    r.push(sc.angle_deg)
    end = r.index + round(after_s * fps)
    left_at = back_s = None
    while not r.finished and r.index < end:
        r.step()
        if r.exits and left_at is None:
            left_at = r.index
        if left_at is not None and back_s is None and r.off_since is None:
            back_s = (r.index - left_at) / fps
    return PushResult(sc.track, sc.time_s, sc.angle_deg, r.exits, r.stuck, back_s)


def _one(task) -> PushResult:
    params, sc, can_reverse = task
    return run_push(params, sc, can_reverse=can_reverse)


def run_pushes(params: Params, scenarios: List[PushScenario], workers: int,
               can_reverse: bool = True) -> List[PushResult]:
    tasks = [(params, sc, can_reverse) for sc in scenarios]
    if workers > 1:
        with ProcessPoolExecutor(workers) as pool:
            return list(pool.map(_one, tasks))
    return [_one(t) for t in tasks]


def markdown(results: List[PushResult]) -> str:
    """A row per track, a column per angle (recovered / pushes), and a total line."""
    angles = sorted({r.angle_deg for r in results})
    tracks = list(dict.fromkeys(r.track for r in results))
    lines = ["| Track | " + " | ".join(f"{a:+.0f}" for a in angles) + " |",
             "|---|" + "---|" * len(angles)]
    for t in tracks:
        cells = []
        for a in angles:
            rs = [r for r in results if r.track == t and r.angle_deg == a]
            cells.append(f"{sum(not r.stuck for r in rs)}/{len(rs)}" if rs else "-")
        lines.append(f"| {t} | " + " | ".join(cells) + " |")
    n, ok = len(results), sum(not r.stuck for r in results)
    exits = sum(r.exits for r in results) / max(n, 1)
    lines += ["", f"recovered {ok}/{n} ({100 * ok / max(n, 1):.0f} %), mean exits {exits:.2f}"]
    return "\n".join(lines) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="How often the driver gets back on the road after a push.")
    ap.add_argument("--params", help="driver parameters (JSON); default: the built-in ones")
    ap.add_argument("--workers", type=int, default=MAX_WORKERS, help=f"parallel races (1-{MAX_WORKERS})")
    ap.add_argument("--out", help="also save the table here (Markdown)")
    ap.add_argument("--no-reverse", action="store_true", help="the driver may not back up (the real car's default)")
    args = ap.parse_args(argv)
    if not 1 <= args.workers <= MAX_WORKERS:
        print(f"error: --workers must be 1-{MAX_WORKERS}", file=sys.stderr)
        return 2
    params = load_params(args.params) if args.params else Params()
    text = markdown(run_pushes(params, push_scenarios(), args.workers, can_reverse=not args.no_reverse))
    print(text)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(text, encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
