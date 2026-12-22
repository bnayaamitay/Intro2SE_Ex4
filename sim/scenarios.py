"""
Scenarios for tuning and benchmarking: a track, a race seed and simulator settings,
and one headless race run down to a few numbers.

The training scenarios are random A0 tracks only (the race track is unknown), with the
camera a little different from the driver's calibration on purpose: the real
calibration will never be exact, so tuned parameters must survive that.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Dict, List, Optional

import numpy as np

from driver.params import Params
from sim.params import SimParams
from sim.race import Race
from sim.track import load_track

FIRST_TRAINING_TRACK = 1000
CAMERA_HEIGHT_SPREAD = 0.10     # +- share of the height
FOCAL_SPREAD = 0.05             # +- share of the focal length
HORIZON_SPREAD_PX = 3.0         # +- rows


@dataclass(frozen=True)
class Scenario:
    track: str
    seed: int
    sim: Dict[str, float] = field(default_factory=dict, hash=False, compare=True)


@dataclass
class Summary:
    progress: float                  # laps driven, with the fraction of the current one
    laps: int
    best_lap: Optional[float]
    first_exit_time: Optional[float]
    lost_share: float
    mean_offset: Optional[float]
    exits: int = 0                   # times the car left the road
    stuck: bool = False              # not back on the road within the limit: the race ended
    score: float = 0.0               # progress minus the penalty for each exit


def training_scenarios(n: int = 16, seed: int = 0) -> List[Scenario]:
    """n random A0 tracks, each with its own race seed and a slightly wrong camera."""
    base = SimParams()
    rng = np.random.default_rng(seed)
    out = []
    for k in range(n):
        out.append(Scenario(f"random:{FIRST_TRAINING_TRACK + k}", k, {
            "cam_height_cm": base.cam_height_cm * (1 + rng.uniform(-CAMERA_HEIGHT_SPREAD, CAMERA_HEIGHT_SPREAD)),
            "focal_px": base.focal_px * (1 + rng.uniform(-FOCAL_SPREAD, FOCAL_SPREAD)),
            "horizon_row": base.horizon_row + rng.uniform(-HORIZON_SPREAD_PX, HORIZON_SPREAD_PX),
        }))
    return out


def run_scenario(params: Params, scenario: Scenario, race_seconds: Optional[float] = None,
                 mode: str = "headless", driver: str = "classic") -> Summary:
    """One race in the scenario (each exit costs a penalty). "headless": 5 s off the road ends
    it; "marshal": the car is put back on the road and the race goes on."""
    sim = replace(SimParams(), **scenario.sim)
    if race_seconds is not None:
        sim = replace(sim, race_seconds=race_seconds)
    r = Race(load_track(scenario.track), sim, params, seed=scenario.seed, mode=mode, driver=driver).run()
    return Summary(r.progress_laps, r.laps, r.best_lap, r.first_exit_time,
                   r.confidence_shares.get("LOST", 0.0), r.mean_abs_offset, r.exits, r.stuck, r.score)
