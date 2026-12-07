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
from pathlib import Path
from typing import Dict, List, Tuple, Union

import numpy as np

from driver.params import Params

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
