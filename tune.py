"""
Tune the driver's parameters in the simulator.

    python tune.py                          # 200 candidates on 16 scenarios, ~2 hours
    python tune.py --budget 40 --seconds 20 # a quick look
    python tune.py --resume                 # go on after an interruption

Writes params/tuned.json (load it with --params in drive.py, simulate.py, benchmark.py)
and params/tuned_report.md. The defaults in driver/params.py are not changed. While it
runs, every scored candidate is saved to params/tuned_checkpoint.json; --resume takes
the scores from there instead of racing again, so the search goes on where it stopped.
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


def _checkpointed(evaluate, path: Path, settings: dict, done: list):
    """evaluate, but candidates already in `done` (in the same order) take their saved
    score, and every new score is saved to `path` right away."""
    def run(batch):
        start = len(run.seen)
        cached = []
        for i, values in enumerate(batch):
            j = start + i
            if j < len(done) and done[j][1] == values:
                cached.append(done[j][0])
            else:
                break
        scores = cached + (list(evaluate(batch[len(cached):])) if len(cached) < len(batch) else [])
        run.seen.extend([float(sc), v] for sc, v in zip(scores, batch))
        if len(run.seen) > len(done):
            tmp = path.with_name(path.name + ".tmp")
            tmp.write_text(json.dumps({"settings": settings, "results": run.seen}), encoding="utf-8")
            os.replace(tmp, path)
        return scores
    run.seen = []
    run.close = evaluate.close
    return run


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
    ap.add_argument("--resume", action="store_true", help="go on from the checkpoint of an interrupted run")
    args = ap.parse_args(argv)
    if args.budget < 1 or args.scenarios < 1 or args.workers < 1:
        return _fail("--budget, --scenarios and --workers must be at least 1")
    try:
        space = SearchSpace.load(args.space)
        base = load_params(args.params)
    except (OSError, ValueError, KeyError, json.JSONDecodeError) as exc:
        return _fail(str(exc))

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    checkpoint = out.with_name(out.stem + "_checkpoint.json")
    settings = {"scenarios": args.scenarios, "seconds": args.seconds, "seed": args.seed,
                "ranges": space.ranges, "base": space.values_of(base)}
    settings = json.loads(json.dumps(settings))
    done = []
    if args.resume:
        try:
            saved = json.loads(checkpoint.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            return _fail(f"cannot resume from {checkpoint}: {exc}")
        if saved.get("settings") != settings:
            return _fail(f"{checkpoint} is from a run with other settings (scenarios, seconds, seed, "
                         "search space or starting parameters)")
        done = saved["results"]
        print(f"resuming: {len(done)} candidates already scored", flush=True)

    scenarios = training_scenarios(args.scenarios)
    evaluate = _checkpointed(parallel_evaluator(scenarios, base, space, args.workers, args.seconds),
                             checkpoint, settings, done)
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
    save_params(space.apply(base, best), out)
    write_report(out.with_name(out.stem + "_report.md"), results, space, len(scenarios))
    checkpoint.unlink(missing_ok=True)
    print(f"defaults {results[0][0]:.2f} laps, best {best_score:.2f} laps -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
