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
from driver.params import load_params
from driver.recording import Recorder
from sim.params import load_sim_params
from driver.choose import DRIVER_NAMES
from sim.race import Race, RaceResult
from sim.track import TRACK_NAMES, load_track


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
    ap.add_argument("--params", default=None, help="driver parameters JSON (default: built-in)")
    ap.add_argument("--sim-params", default=None, help="simulator parameters JSON (default: built-in)")
    ap.add_argument("--seconds", type=float, default=None, help="race length (default 60)")
    ap.add_argument("--record", action="store_true", help="save original video, overlay video and CSV")
    ap.add_argument("--out-dir", default="output", help="where recordings go (default: output)")
    ap.add_argument("--driver", choices=DRIVER_NAMES, default="classic", help="classic (default) or simple (driver/simple/)")
    args = ap.parse_args(argv)

    try:
        track = load_track(args.track)
        params = load_params(args.params)
        sim = load_sim_params(args.sim_params)
    except (OSError, ValueError, KeyError, json.JSONDecodeError) as exc:
        return _fail(str(exc))
    if args.seed < 0:
        return _fail(f"--seed must be 0 or more, got {args.seed}")
    if args.seconds is not None:
        if not (math.isfinite(args.seconds) and args.seconds > 0):
            return _fail(f"--seconds must be a number greater than 0, got {args.seconds}")
        sim = replace(sim, race_seconds=args.seconds)

    race = Race(track, sim, params, seed=args.seed, driver=args.driver)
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
