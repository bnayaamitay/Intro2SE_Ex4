"""
Compare driver parameter sets on scenarios the tuner never sees.

    python benchmark.py --params params/real_speeds.json
    python benchmark.py --params params/tuned.json --groups all --mode headless
    python benchmark.py --params params/tuned.json --videos path/to/reference/videos

By default the groups like the real tracks (real_mat, narrow), in marshal mode (the car
is put back on the road when it leaves it, as with the real car), 120 s a race.
The built-in defaults are always included. Prints the tables and saves them as Markdown
(--out, default next to the first parameters file, or output/benchmark.md).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from driver.choose import DRIVER_NAMES
from driver.params import Params, load_params
from sim.benchmark import REAL_GROUPS, benchmark_scenarios, markdown, run_benchmark, video_shares

DEFAULT_SECONDS = 120.0     # the measured car is slow: a lap of the real mat takes about a minute


def _fail(message: str) -> int:
    print(f"error: {message}", file=sys.stderr)
    return 2


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Compare driver parameter sets (simulator and videos).")
    ap.add_argument("--params", nargs="*", default=[], help="parameter JSON files to compare with the defaults")
    ap.add_argument("--videos", default=None, help="folder with the reference FPV videos")
    ap.add_argument("--out", default=None, help="Markdown file for the tables")
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 1, help="parallel races")
    ap.add_argument("--seconds", type=float, default=DEFAULT_SECONDS, help=f"race length (default {DEFAULT_SECONDS:.0f})")
    ap.add_argument("--groups", nargs="+", default=["real"],
                    help=f"scenario groups: real ({', '.join(REAL_GROUPS)}, the default), all, or names")
    ap.add_argument("--mode", choices=("marshal", "headless"), default="marshal",
                    help="marshal: the car is put back on the road (default); headless: 5 s off the road ends a race")
    ap.add_argument("--per-group", type=int, default=None, help="only the first N scenarios of each group")
    ap.add_argument("--driver", choices=DRIVER_NAMES, default="classic", help="classic (default) or simple (driver/simple/)")
    args = ap.parse_args(argv)
    if args.workers < 1:
        return _fail("--workers must be at least 1")

    label = "" if args.driver == "classic" else f" ({args.driver})"
    sets = {"defaults" + label: Params()}
    try:
        for path in args.params:
            sets[Path(path).name + label] = load_params(path)
    except (OSError, ValueError, KeyError, json.JSONDecodeError) as exc:
        return _fail(str(exc))
    try:
        groups = benchmark_scenarios(args.groups[0] if args.groups in (["real"], ["all"]) else args.groups)
    except ValueError as exc:
        return _fail(str(exc))
    folder = Path(args.videos) if args.videos else None
    videos = None
    try:
        if folder is not None:
            videos = {name: video_shares(p, folder, args.driver) for name, p in sets.items()}
    except FileNotFoundError as exc:
        return _fail(str(exc))

    if args.per_group is not None:
        groups = {g: s[:args.per_group] for g, s in groups.items()}
    results = run_benchmark(sets, groups, args.workers, args.seconds, args.mode, driver=args.driver)
    text = markdown(results, videos, args.mode)
    print(text)
    out = Path(args.out) if args.out else (Path(args.params[0]).with_name(Path(args.params[0]).stem + "_benchmark.md")
                                            if args.params else Path("output") / "benchmark.md")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8")
    print(f"saved {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
