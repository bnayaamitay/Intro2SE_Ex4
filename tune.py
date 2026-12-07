"""
Tune the driver's parameters in the simulator.

    python tune.py                          # 200 candidates on 16 scenarios, ~2 hours
    python tune.py --budget 40 --seconds 20 # a quick look

Writes params/tuned.json (load it with --params in drive.py, simulate.py, benchmark.py)
and params/tuned_report.md. The defaults in driver/params.py are not changed.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

from driver.params import load_params, save_params
from sim.scenarios import training_scenarios
from sim.search import SearchSpace, parallel_evaluator, search, write_report


def _fail(message: str) -> int:
    print(f"error: {message}", file=sys.stderr)
    return 2


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Tune the driver's parameters in the simulator.")
    ap.add_argument("--budget", type=int, default=200, help="candidates to try (default 200)")
    ap.add_argument("--scenarios", type=int, default=16, help="training scenarios (default 16)")
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 1, help="parallel races (default: all cores)")
    ap.add_argument("--space", default="params/search_space.json", help="search space JSON")
    ap.add_argument("--params", default=None, help="starting parameters JSON (default: built-in)")
    ap.add_argument("--out", default="params/tuned.json", help="where the best parameters go")
    ap.add_argument("--seconds", type=float, default=None, help="race length (default 60)")
    ap.add_argument("--seed", type=int, default=0, help="seed for the random candidates")
    args = ap.parse_args(argv)
    if args.budget < 1 or args.scenarios < 1 or args.workers < 1:
        return _fail("--budget, --scenarios and --workers must be at least 1")
    try:
        space = SearchSpace.load(args.space)
        base = load_params(args.params)
    except (OSError, ValueError, KeyError, json.JSONDecodeError) as exc:
        return _fail(str(exc))

    scenarios = training_scenarios(args.scenarios)
    evaluate = parallel_evaluator(scenarios, base, space, args.workers, args.seconds)
    started = time.perf_counter()

    def progress(done: int, best: float) -> None:
        print(f"{done}/{args.budget} candidates, best {best:.2f} laps, {time.perf_counter() - started:.0f} s",
              flush=True)

    try:
        results = search(space, evaluate, args.budget, np.random.default_rng(args.seed),
                         space.values_of(base), progress)
    finally:
        evaluate.close()
    best_score, best = max(results, key=lambda r: r[0])
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    save_params(space.apply(base, best), out)
    write_report(out.with_name(out.stem + "_report.md"), results, space, len(scenarios))
    print(f"defaults {results[0][0]:.2f} laps, best {best_score:.2f} laps -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
