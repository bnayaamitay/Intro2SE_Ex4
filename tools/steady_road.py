"""
How steady and how right the simple driver's path is, against the simulator's true road.

    python -m tools.steady_road --track board:7 --frames 400
    python -m tools.steady_road --track random:7 --sim '{"effects": false}' --simple '{"road_width_cm": 16}'

A perfect controller drives the car (pure pursuit to the true center 20 cm ahead, at a steady
speed), so the car is smooth and never leaves the road. The simple driver only watches: it
gets each frame and is told the command that really ran. The video and command delays are 0,
so each frame shows the pose the car has when it steps. For each frame the path's lateral
position 12 and 25 cm ahead of the camera is compared with the true center's.

Prints the error (median and 90th percentile, cm) and the share of frames whose error changes
by more than 0.5 cm from the frame before (a jump).
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import sys
from typing import Dict, List

import numpy as np

from core.controls import Command
from driver.controller import steer_to_wheel
from sim.params import SimParams
from sim.race import Race
from sim.track import load_track

AHEAD_CM = (12.0, 25.0)
PURSUIT_CM = 20.0           # the perfect controller steers to the true center this far ahead
SPEED_PCT = 45.0
JUMP_CM = 0.5
BEHIND_CM = 10.0            # the true center is searched from this far behind the car...
AHEAD_SEARCH_CM = 70.0      # ... to this far ahead, along the track
STEP_CM = 0.5
LOCATE_WINDOW_CM = 60.0
KEYS = ("err12_median", "err12_p90", "err25_median", "err25_p90", "jump12_share", "jump25_share")


def _car_frame(state, pts: np.ndarray, camera_to_rear_axle_cm: float) -> np.ndarray:
    """World points -> (lateral cm, + right; forward cm from the camera)."""
    f = np.array([math.cos(state.heading), math.sin(state.heading)])
    r = np.array([-math.sin(state.heading), math.cos(state.heading)])
    d = np.asarray(pts, float).reshape(-1, 2) - np.array([state.x, state.y])
    return np.stack([d @ r, d @ f - camera_to_rear_axle_cm], axis=1)


def measure(track: str, frames: int, sim_overrides: Dict, simple_overrides: Dict) -> Dict[str, float]:
    sim = SimParams(**{**sim_overrides, "video_delay_frames": 0, "command_delay_frames": 0})
    hint: List = [None]
    race: List[Race] = []

    def locate(state):
        i, s, _ = race[0].track.locate(np.array([state.x, state.y]), hint=hint[0], window_cm=LOCATE_WINDOW_CM)
        hint[0] = i
        return s

    def control(_result) -> Command:
        r = race[0]
        st = r.car.state
        tx, ty, _ = r.track.pose_at(locate(st) + PURSUIT_CM)
        lat, fwd = _car_frame(st, [[tx, ty]], r.params.camera_to_rear_axle_cm)[0]
        cmd = Command(wheel=steer_to_wheel((lat, fwd), r.params), speed=SPEED_PCT)
        r.driver.ran(cmd)
        return cmd

    race.append(Race(load_track(track), sim=sim, mode="marshal", control=control, driver="simple"))
    r = race[0]
    d = r.driver
    if simple_overrides:
        d.sp = dataclasses.replace(d.sp, **simple_overrides)
        d.memory.sp = d.sp
        d.width.sp = d.sp
        d.width.reset()
    back = r.params.camera_to_rear_axle_cm
    errs = {f: [] for f in AHEAD_CM}
    for _ in range(frames):
        st = dataclasses.replace(r.car.state)              # the pose this frame is drawn from
        r.step()
        path = d._last_path
        ss = locate(st) + np.arange(-BEHIND_CM, AHEAD_SEARCH_CM, STEP_CM)
        truth = _car_frame(st, [r.track.pose_at(v)[:2] for v in ss], back)
        start = int(BEHIND_CM / STEP_CM)                   # not the samples behind the car
        for f in AHEAD_CM:
            ahead = np.flatnonzero(truth[start:, 1] >= f)  # the first crossing: not a hairpin's far branch
            if path is None or path.xy[:, 1].min() > f or path.xy[:, 1].max() < f or not len(ahead):
                errs[f].append(math.nan)
            else:                                          # + = the path lies right of the truth
                errs[f].append(-float(path.offset(truth[start + ahead[0]][None])[0]))
    out: Dict[str, float] = {}
    for f in AHEAD_CM:
        e = np.array(errs[f])
        jump = np.abs(np.diff(e))
        key = f"{f:.0f}"
        out[f"err{key}_median"] = float(np.nanmedian(np.abs(e)))
        out[f"err{key}_p90"] = float(np.nanpercentile(np.abs(e), 90))
        valid = ~np.isnan(jump)
        out[f"jump{key}_share"] = float(np.mean(jump[valid] > JUMP_CM)) if valid.any() else math.nan
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="The simple driver's path against the simulator's true road.")
    ap.add_argument("--track", default="board:7")
    ap.add_argument("--frames", type=int, default=400)
    ap.add_argument("--sim", default="{}", help="simulator parameter overrides, JSON")
    ap.add_argument("--simple", default="{}", help="simple driver parameter overrides, JSON")
    args = ap.parse_args(argv)
    m = measure(args.track, args.frames, json.loads(args.sim), json.loads(args.simple))
    print(f"{args.track}, {args.frames} frames")
    for f in AHEAD_CM:
        k = f"{f:.0f}"
        print(f"  {k} cm ahead: error median {m[f'err{k}_median']:.2f} cm, p90 {m[f'err{k}_p90']:.2f} cm; "
              f"jumps over {JUMP_CM} cm in {100 * m[f'jump{k}_share']:.0f} % of frames")
    return 0


if __name__ == "__main__":
    sys.exit(main())
