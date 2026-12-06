"""
The race broadcast window: watch the driver race on simulated tracks, or drive.

    python simulate.py                                  # dark mat, Auto
    python simulate.py --track white_board --params my_params.json
    python simulate.py --track random:7 --record        # also save videos + CSV in output/

Keys: M auto/manual, W/S faster/slower (reverse below 0), A/D steer, R restart,
T next track, V record, P pause, ESC menu.
"""

from __future__ import annotations

import argparse
import json
import sys

from driver.params import load_params
from sim.params import load_sim_params
from sim.run import _fail
from sim.session import FIRST_TRACK, Session
from sim.track import TRACK_NAMES, load_track


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Race broadcast window (simulator).")
    ap.add_argument("--track", default=FIRST_TRACK, help=TRACK_NAMES)
    ap.add_argument("--params", default=None, help="driver parameters JSON (default: built-in)")
    ap.add_argument("--sim-params", default=None, help="simulator parameters JSON (default: built-in)")
    ap.add_argument("--seed", type=int, default=0, help="seed for the randomness (default 0)")
    ap.add_argument("--record", action="store_true", help="save original video, overlay video and CSV")
    ap.add_argument("--out-dir", default="output", help="where recordings go (default: output)")
    args = ap.parse_args(argv)

    if args.seed < 0:
        return _fail(f"--seed must be 0 or more, got {args.seed}")
    try:
        load_track(args.track)
        params = load_params(args.params)
        sim = load_sim_params(args.sim_params)
    except (OSError, ValueError, KeyError, json.JSONDecodeError) as exc:
        return _fail(str(exc))

    from sim.broadcast import run_window          # pygame only when the window opens
    run_window(Session(args.track, sim, params, args.seed, args.out_dir, args.record))
    return 0


if __name__ == "__main__":
    sys.exit(main())
