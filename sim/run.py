"""
Run one simulated race without a window and print how it went.

    python -m sim.run --track dark_mat
    python -m sim.run --track random:7 --record          # also save videos + CSV in output/
    python -m sim.run --track white_board --params my_params.json --seconds 30

Tracks: dark_mat, white_board, oval, wide_oval, random:<number>, long:<number>.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from dataclasses import replace

from core.controls import FRAME_HEIGHT, FRAME_WIDTH
from driver.params import CAR_PARAMS, load_params
from driver.recording import Recorder
from sim.params import read_sim_params, sim_for
from sim.race import Race, RaceResult
from sim.track import TRACK_NAMES, load_track


RACE_S = 120.0      # without --seconds or --sim-params: a lap of the white board takes the real car's settings 105 s


def _fail(message: str) -> int:
    print(f"error: {message}", file=sys.stderr)
    return 2


def summary(res: RaceResult, seconds: float) -> str:
    """One line: score, laps, best lap, exits, confidence shares, speed."""
    best = f"{res.best_lap:.1f} s" if res.best_lap is not None else "-"
    exits = f"exits {res.exits}" + (f" (first at {res.first_exit_time:.1f} s)" if res.exits else "")
    stuck = ", stuck" if res.stuck else ""
    shares = " ".join(f"{name} {100 * share:.0f}%" for name, share in res.confidence_shares.items())
    return (f"score {res.score:.2f}, laps {res.laps} ({res.progress_laps:.2f}), best lap {best}, {exits}{stuck}, "
            f"{shares}, {res.frames} frames in {seconds:.1f} s")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Run one simulated race (no window).")
    ap.add_argument("--track", default="dark_mat", help=TRACK_NAMES)
    ap.add_argument("--seed", type=int, default=0, help="seed for the randomness (default 0)")
    ap.add_argument("--params", default=str(CAR_PARAMS),
                    help=f"driver parameters JSON (default: params/{CAR_PARAMS.name}, the real car's)")
    ap.add_argument("--sim-params", default=None, help="simulator parameters JSON, on top of the track's own")
    ap.add_argument("--seconds", type=float, default=None, help=f"race length (default {RACE_S:g})")
    ap.add_argument("--record", action="store_true", help="save original video, overlay video and CSV")
    ap.add_argument("--out-dir", default="output", help="where recordings go (default: output)")
    args = ap.parse_args(argv)

    try:
        track = load_track(args.track)
        params = load_params(args.params)
        sim = sim_for(track, {"race_seconds": RACE_S,
                              **(read_sim_params(args.sim_params) if args.sim_params is not None else {})})
    except (OSError, ValueError, KeyError, json.JSONDecodeError) as exc:
        return _fail(str(exc))
    if args.seed < 0:
        return _fail(f"--seed must be 0 or more, got {args.seed}")
    if args.seconds is not None:
        if not (math.isfinite(args.seconds) and args.seconds > 0):
            return _fail(f"--seconds must be a number greater than 0, got {args.seconds}")
        sim = replace(sim, race_seconds=args.seconds)

    race = Race(track, sim, params, seed=args.seed)
    started = time.perf_counter()
    if args.record:
        stem = f"{track.name.replace(':', '_')}_{args.seed}"
        with Recorder(args.out_dir, stem, sim.fps, (FRAME_WIDTH, FRAME_HEIGHT), original=True) as rec:
            res = race.run(recorder=rec)
        print(f"recorded {stem}_original.mp4, {stem}_overlay.mp4, {stem}.csv in {args.out_dir}")
    else:
        res = race.run()
    print(summary(res, time.perf_counter() - started))
    return 0


if __name__ == "__main__":
    sys.exit(main())
