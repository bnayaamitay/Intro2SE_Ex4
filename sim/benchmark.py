"""
The benchmark: parameter sets compared on scenarios the tuner never sees, in the
simulator and (optionally) on the reference videos.

Simulator groups: random A0 tracks random:2000..2019 (seed 0), the traced dark mat
and white board with seeds 0..9, hand-drawn boards board:2000..2019 and narrow boards
narrow:2000..2019 (seed 0), and the real pink mat (real_mat) with seeds 0..9; realism
effects on, camera as calibrated. Every group on every floor: python -m sim.floors.

The groups that count are the ones like the real tracks (REAL_GROUPS: narrow 12 cm roads
and the real mat); the wide loops stay as a check that nothing basic broke.
"""

from __future__ import annotations

from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Union

import numpy as np

from driver.params import Params
from sim.scenarios import Scenario, Summary, run_scenario

FIRST_BENCHMARK_TRACK = 2000
REFERENCE_VIDEOS = (("2026110811243200.mp4", "dark_mat"), ("2026110811251900.mp4", "dark_mat"),
                    ("2026110811270800.mp4", "dark_mat"), ("4.mp4", "white_board"))
REAL_GROUPS = ("real_mat", "narrow")


def benchmark_scenarios(groups: Union[str, Sequence[str]] = "real") -> Dict[str, List[Scenario]]:
    """The scenarios by group: "real" (REAL_GROUPS), "all", or the named groups in that order."""
    every = _all_scenarios()
    names = REAL_GROUPS if groups == "real" else list(every) if groups == "all" else list(groups)
    unknown = [g for g in names if g not in every]
    if unknown:
        raise ValueError(f"unknown benchmark group(s): {', '.join(unknown)} (known: {', '.join(every)})")
    return {g: every[g] for g in names}


def _all_scenarios() -> Dict[str, List[Scenario]]:
    return {
        "random": [Scenario(f"random:{FIRST_BENCHMARK_TRACK + i}", 0, {}) for i in range(20)],
        "dark_mat": [Scenario("dark_mat", s, {}) for s in range(10)],
        "white_board": [Scenario("white_board", s, {}) for s in range(10)],
        "board": [Scenario(f"board:{FIRST_BENCHMARK_TRACK + i}", 0, {}) for i in range(20)],
        "narrow": [Scenario(f"narrow:{FIRST_BENCHMARK_TRACK + i}", 0, {}) for i in range(20)],
        "real_mat": [Scenario("real_mat", s, {}) for s in range(10)],
    }


def _race(task) -> Summary:
    params, scenario, seconds, mode, driver = task
    try:
        return run_scenario(params, scenario, seconds, mode, driver)
    except Exception:                                 # a broken race counts as no progress
        return Summary(0.0, 0, None, 0.0, 1.0, None, 0, True, 0.0)


def run_benchmark(param_sets: Dict[str, Params], groups: Dict[str, List[Scenario]], workers: int,
                  race_seconds: Optional[float] = None,
                  mode: str = "headless", driver: str = "classic") -> Dict[str, Dict[str, List[Summary]]]:
    """results[set name][group] = the race summaries, in scenario order."""
    tasks = [(name, g, (p, s, race_seconds, mode, driver)) for name, p in param_sets.items()
             for g, scen in groups.items() for s in scen]
    if workers > 1:
        with ProcessPoolExecutor(workers) as pool:
            summaries = list(pool.map(_race, [t for *_, t in tasks]))
    else:
        summaries = [_race(t) for *_, t in tasks]
    out: Dict[str, Dict[str, List[Summary]]] = {n: {g: [] for g in groups} for n in param_sets}
    for (name, g, _), summary in zip(tasks, summaries):
        out[name][g].append(summary)
    return out


def video_shares(params: Params, folder: Path, driver: str = "classic") -> Dict[str, Dict[str, float]]:
    """Share of frames per confidence level on each reference video in folder."""
    import cv2
    from driver.choose import make_driver
    missing = [name for name, _ in REFERENCE_VIDEOS if not (folder / name).exists()]
    if missing:
        raise FileNotFoundError(f"reference videos not found in {folder}: {', '.join(missing)}")
    out = {}
    for name, camera in REFERENCE_VIDEOS:
        cap = cv2.VideoCapture(str(folder / name))
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        drv, counts, n = make_driver(driver, params, camera), Counter(), 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            counts[drv.step(frame, n / fps).confidence.name] += 1
            n += 1
        out[name] = {k: counts[k] / max(n, 1) for k in ("BOTH_EDGES", "DASHES", "ONE_EDGE", "LOST")}
    return out


def exits_per_lap(summaries: List[Summary]) -> Optional[float]:
    """All the exits over all the laps driven (None when no lap was driven): how often
    the car would have to be lifted back per lap."""
    laps = sum(x.progress for x in summaries)
    return sum(x.exits for x in summaries) / laps if laps > 0 else None


_INTRO = {
    "headless": "A race goes on after leaving the road: each exit costs 0.25 laps, and 5 s off the road "
                "ends it.",
    "marshal": "When the car leaves the road it is put back on the road and the race goes on (as the "
               "user does with the real car); each exit costs 0.25 laps.",
}


def _fmt(values, fmt="{:.2f}") -> str:
    values = [v for v in values if v is not None]
    return fmt.format(float(np.mean(values))) if values else "-"


def markdown(results: Dict[str, Dict[str, List[Summary]]],
             videos: Optional[Dict[str, Dict[str, Dict[str, float]]]] = None,
             mode: str = "headless") -> str:
    """The benchmark tables as Markdown (one per simulator group, one for the videos)."""
    lines = ["# Benchmark", "",
             f"Scenarios the tuner never sees; effects on, camera as calibrated. {_INTRO[mode]} *Score*: "
             "laps minus the penalties. *Lapped*: share of races that complete at least one lap. "
             "*Exits per lap*: all the exits over all the laps driven. *Stuck*: share of races that "
             "ended off the road.", ""]
    groups = list(next(iter(results.values())))
    for g in groups:
        n = len(next(iter(results.values()))[g])
        lines += [f"## {g} ({n} races)", "",
                  "| Parameters | Lapped | Score | Mean laps | Exits | Exits per lap | Stuck | Best lap (s) | LOST "
                  "| Mean abs offset |",
                  "|---|---|---|---|---|---|---|---|---|---|"]
        for name, by_group in results.items():
            s = by_group[g]
            lines.append(f"| {name} | {np.mean([x.laps >= 1 for x in s]) * 100:.0f}% | {_fmt([x.score for x in s])} | "
                         f"{_fmt([x.progress for x in s])} | {_fmt([x.exits for x in s])} | {_fmt([exits_per_lap(s)])} | "
                         f"{np.mean([x.stuck for x in s]) * 100:.0f}% | "
                         f"{_fmt([x.best_lap for x in s], '{:.1f}')} | {_fmt([x.lost_share * 100 for x in s], '{:.0f}%')} | "
                         f"{_fmt([x.mean_offset for x in s])} |")
        lines.append("")
    if videos:
        lines += ["## Reference videos (share of frames)", "",
                  "| Video | Parameters | BOTH_EDGES + DASHES | LOST |", "|---|---|---|---|"]
        names = list(videos)
        for video in next(iter(videos.values())):
            for name in names:
                v = videos[name][video]
                lines.append(f"| `{video}` | {name} | {(v['BOTH_EDGES'] + v['DASHES']) * 100:.0f}% | {v['LOST'] * 100:.0f}% |")
        lines.append("")
    return "\n".join(lines)
