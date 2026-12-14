"""
The floor sweep: the same tracks on every floor, to see whether the floor around the sheet
changes how the driver does (a floor close to the paper's colour, or a seam that looks
like a road edge).

    python -m sim.floors                       # narrow boards, the real mat and boards, all floors
    python -m sim.floors --floors light_wood tiles --groups real_mat --out output/floors.md
    python -m sim.floors --mode marshal        # the car is put back after an exit: later laps count
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

from driver.params import Params, load_params
from sim.benchmark import benchmark_scenarios, run_benchmark
from sim.draw import FLOORS
from sim.pushes import MAX_WORKERS
from sim.scenarios import Scenario, Summary

DEFAULT_GROUPS = ("narrow", "real_mat", "board")


def _on_floor(track: str, floor: str) -> str:
    base, sep, old = track.rpartition("@")
    return f"{base if sep and old in FLOORS else track}@{floor}"


def sweep_scenarios(groups: Dict[str, List[Scenario]], floors: List[str]) -> Dict[str, Dict[str, List[Scenario]]]:
    """sweep[floor][group] = the group's scenarios with their tracks on that floor."""
    return {f: {g: [Scenario(_on_floor(s.track, f), s.seed, s.sim) for s in scen] for g, scen in groups.items()}
            for f in floors}


def run_sweep(params: Params, groups: Dict[str, List[Scenario]], floors: List[str], workers: int,
              race_seconds: Optional[float] = None, mode: str = "headless") -> Dict[str, Dict[str, List[Summary]]]:
    """results[floor][group] = the race summaries, in scenario order."""
    sweep = sweep_scenarios(groups, floors)
    flat = {(f, g): scen for f, by_group in sweep.items() for g, scen in by_group.items()}
    done = run_benchmark({"params": params}, flat, workers, race_seconds, mode)["params"]
    return {f: {g: done[(f, g)] for g in groups} for f in floors}


def _best_lap(summaries: List[Summary]) -> str:
    laps = [x.best_lap for x in summaries if x.best_lap is not None]
    return f"{np.mean(laps):.1f}" if laps else "-"


def table(results: Dict[str, Dict[str, List[Summary]]]) -> str:
    """One Markdown table: a row per floor and group."""
    lines = ["# Floor sweep", "",
             "The same races on each floor. *Laps*: mean laps driven (with the fraction of the last). "
             "*Exits*: mean times the car left the road. *Stuck*: share of races that ended off the road. "
             "*Best lap*: mean of the races' best lap times, over the races that finished a lap.", "",
             "| Floor | Group | Races | Laps | Exits | Stuck | Best lap (s) |", "|---|---|---|---|---|---|---|"]
    for floor, by_group in results.items():
        for g, s in by_group.items():
            lines.append(f"| {floor} | {g} | {len(s)} | {np.mean([x.progress for x in s]):.2f} | "
                         f"{np.mean([x.exits for x in s]):.2f} | {np.mean([x.stuck for x in s]) * 100:.0f}% | "
                         f"{_best_lap(s)} |")
    return "\n".join(lines) + "\n"


def main(argv=None) -> int:
    groups_all = benchmark_scenarios("all")
    ap = argparse.ArgumentParser(description="The same tracks on every floor.")
    ap.add_argument("--params", help="driver parameters (JSON); default: the built-in ones")
    ap.add_argument("--workers", type=int, default=MAX_WORKERS, help=f"parallel races (1-{MAX_WORKERS})")
    ap.add_argument("--floors", nargs="+", default=list(FLOORS), help=f"default: all ({', '.join(FLOORS)})")
    ap.add_argument("--groups", nargs="+", default=list(DEFAULT_GROUPS),
                    help=f"benchmark groups ({', '.join(groups_all)}); default: {' '.join(DEFAULT_GROUPS)}")
    ap.add_argument("--seconds", type=float, help="race length (default: the simulator's)")
    ap.add_argument("--mode", choices=("headless", "marshal"), default="headless",
                    help="headless: 5 s off the road ends a race; marshal: the car is put back (default: headless)")
    ap.add_argument("--out", help="also save the table here (Markdown)")
    args = ap.parse_args(argv)
    if not 1 <= args.workers <= MAX_WORKERS:
        print(f"error: --workers must be 1-{MAX_WORKERS}", file=sys.stderr)
        return 2
    bad = [f for f in args.floors if f not in FLOORS] + [g for g in args.groups if g not in groups_all]
    if bad:
        print(f"error: unknown {', '.join(bad)}; floors: {', '.join(FLOORS)}; groups: {', '.join(groups_all)}",
              file=sys.stderr)
        return 2
    params = load_params(args.params) if args.params else Params()
    text = table(run_sweep(params, {g: groups_all[g] for g in args.groups}, args.floors, args.workers,
                           args.seconds, args.mode))
    print(text)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(text, encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
