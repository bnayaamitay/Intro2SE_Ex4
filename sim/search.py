"""
The tuner's search: which driver parameters may change and within which ranges, and
the search itself (random candidates first, then a refinement around the best).

A search-space file is a JSON object {name: [low, high]}. A name is a driver parameter
(driver/params.py), or speed_table.<i> for the speed (%) of row i of the speed table.
"""

from __future__ import annotations

import copy
import dataclasses
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple, Union

import numpy as np

from driver.params import Params
from sim.scenarios import Scenario, run_scenario

STEP_FRAC = 0.10        # a refinement move: this share of the range


class SearchSpace:
    def __init__(self, ranges: Dict[str, Tuple[float, float]]):
        self.ranges = ranges
        self.names: List[str] = list(ranges)
        defaults = Params()
        self._ints = {n for n in self.names if "." not in n and isinstance(getattr(defaults, n), int)}

    @classmethod
    def load(cls, path: Union[str, Path]) -> "SearchSpace":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if not isinstance(data, dict) or not data:
            raise ValueError("the search space must be a JSON object {name: [low, high]}")
        known = {f.name for f in dataclasses.fields(Params)}
        rows = len(Params().speed_table)
        ranges = {}
        for name, r in data.items():
            if name.startswith("speed_table."):
                index = name[len("speed_table."):]
                if not index.isdigit() or int(index) >= rows:
                    raise ValueError(f"{name}: the speed table has rows 0..{rows - 1}")
            elif name not in known:
                raise ValueError(f"unknown driver parameter {name!r}")
            if not (isinstance(r, list) and len(r) == 2 and all(isinstance(v, (int, float)) for v in r)):
                raise ValueError(f"{name} must have a range [low, high], got {r!r}")
            if r[0] >= r[1]:
                raise ValueError(f"{name}: low must be below high, got {r!r}")
            ranges[name] = (float(r[0]), float(r[1]))
        return cls(ranges)

    def sample(self, rng: np.random.Generator) -> Dict[str, float]:
        return {n: float(rng.uniform(*self.ranges[n])) for n in self.names}

    def clip(self, values: Dict[str, float]) -> Dict[str, float]:
        return {n: float(min(max(v, self.ranges[n][0]), self.ranges[n][1])) for n, v in values.items()}

    def step(self, name: str) -> float:
        low, high = self.ranges[name]
        return STEP_FRAC * (high - low)

    def values_of(self, params: Params) -> Dict[str, float]:
        """The current values of the searched parameters (clipped into the ranges)."""
        out = {}
        for n in self.names:
            if n.startswith("speed_table."):
                out[n] = float(params.speed_table[int(n.split(".")[1])][1])
            else:
                out[n] = float(getattr(params, n))
        return self.clip(out)

    def apply(self, base: Params, values: Dict[str, float]) -> Params:
        """A copy of base with the values set (ints rounded)."""
        p = copy.deepcopy(base)
        for n, v in values.items():
            if n.startswith("speed_table."):
                p.speed_table[int(n.split(".")[1])][1] = float(v)
            elif n in self._ints:
                setattr(p, n, int(round(v)))
            else:
                setattr(p, n, float(v))
        return p


# --- the search ----------------------------------------------------------------------

Evaluate = Callable[[List[Dict[str, float]]], List[float]]
BATCH = 4               # random candidates scored together (their races run in parallel)


def search(space: SearchSpace, evaluate: Evaluate, budget: int, rng: np.random.Generator,
           base_values: Dict[str, float], progress: Optional[Callable[[int, float], None]] = None
           ) -> List[Tuple[float, Dict[str, float]]]:
    """All candidates tried, with their scores, in order: the defaults first, random ones
    until 3/4 of the budget, then a refinement around the best (each parameter moved up
    and down by a step; a move is kept when it helps; the steps halve after a round that
    brought nothing)."""
    results: List[Tuple[float, Dict[str, float]]] = []

    def run(batch):
        batch = batch[:budget - len(results)]
        for score, values in zip(evaluate(batch), batch):
            results.append((float(score), values))
        if progress is not None and batch:
            progress(len(results), max(r[0] for r in results))

    run([dict(base_values)])
    random_until = max(1, (3 * budget) // 4)
    while len(results) < random_until:
        run([space.sample(rng) for _ in range(min(BATCH, random_until - len(results)))])

    best_score, best = max(results, key=lambda r: r[0])
    steps = {n: space.step(n) for n in space.names}
    while len(results) < budget:
        improved, tried = False, len(results)
        for name in space.names:
            if len(results) >= budget:
                break
            moves = [space.clip({**best, name: best[name] + sign * steps[name]}) for sign in (1, -1)]
            moves = [m for m in moves if m != best]
            start = len(results)
            run(moves)
            for score, values in results[start:]:
                if score > best_score:
                    best_score, best, improved = score, values, True
        if len(results) == tried:
            break                                   # no move left to try
        if not improved:
            steps = {n: s / 2 for n, s in steps.items()}
    return results


CRASH_SCORE = -10.0      # a candidate that breaks the driver: below any real race


def _race(task) -> float:
    params, scenario, seconds = task
    try:
        return run_scenario(params, scenario, seconds).score
    except Exception as exc:                      # a candidate that breaks the driver
        print(f"warning: {scenario.track} seed {scenario.seed}: {exc!r}", file=sys.stderr)
        return CRASH_SCORE


def parallel_evaluator(scenarios: List[Scenario], base: Params, space: SearchSpace, workers: int,
                       race_seconds: Optional[float] = None) -> Evaluate:
    """Scores a batch of candidates: the mean score over the scenarios, one race per
    (candidate, scenario), in `workers` processes (1 = in this process)."""
    pool = ProcessPoolExecutor(workers) if workers > 1 else None

    def evaluate(batch: List[Dict[str, float]]) -> List[float]:
        tasks = [(space.apply(base, values), s, race_seconds) for values in batch for s in scenarios]
        scores = list(pool.map(_race, tasks)) if pool is not None else [_race(t) for t in tasks]
        n = len(scenarios)
        return [float(np.mean(scores[i * n:(i + 1) * n])) for i in range(len(batch))]

    evaluate.close = (lambda: pool.shutdown()) if pool is not None else (lambda: None)
    return evaluate


def write_report(path: Union[str, Path], results: List[Tuple[float, Dict[str, float]]],
                 space: SearchSpace, scenarios: int) -> None:
    """A short Markdown report: defaults vs best, the best values, the ten best candidates."""
    base_score, base_values = results[0]
    ranked = sorted(results, key=lambda r: r[0], reverse=True)
    best_score, best = ranked[0]
    lines = ["# Tuning report", "",
             f"{len(results)} candidates, each raced on {scenarios} training scenarios "
             "(random A0 tracks, camera a little off on purpose). Score: mean score per race "
             "(laps minus 0.25 per exit; 5 s off the road ends a race).", "",
             f"- defaults: **{base_score:.2f}**", f"- best: **{best_score:.2f}**", "",
             "| Parameter | Range | Defaults | Best |", "|---|---|---|---|"]
    for n in space.names:
        lo, hi = space.ranges[n]
        lines.append(f"| `{n}` | {lo:g}-{hi:g} | {base_values[n]:.3g} | {best[n]:.3g} |")
    lines += ["", "Ten best candidates:", "", "| Rank | Score | " + " | ".join(f"`{n}`" for n in space.names) + " |",
              "|---|---|" + "---|" * len(space.names)]
    for i, (score, values) in enumerate(ranked[:10], 1):
        lines.append(f"| {i} | {score:.2f} | " + " | ".join(f"{values[n]:.3g}" for n in space.names) + " |")
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")
