"""
What the driver sees and how fast it wants to go on a recorded video (open loop: the
video does not follow the commands).

    python -m tools.replay_stats --video output/car_20261213_143821_original.mp4 [--params p.json]
    python -m tools.replay_stats --driver simple --video output/car_X_original.mp4 --commands output/car_X.csv

Prints the share of frames per confidence, the median curvature on frames that saw only the
dashes, and the mean commanded speed (on those frames and on all frames).
"""

from __future__ import annotations

import argparse
import math
import sys
from typing import Dict, Iterable, Iterator, List, Optional

import cv2
import numpy as np

from core.controls import Command
from driver.choose import DRIVER_NAMES, make_driver
from driver.lane import Confidence
from driver.params import Params, load_params
from driver.recording import read_commands


def _mean(values) -> float:
    return float(np.mean(values)) if len(values) else math.nan


def replay_stats(frames: Iterable[np.ndarray], params: Params, fps: float,
                 camera: Optional[str] = None, driver: str = "classic",
                 commands: Optional[List[Command]] = None) -> Dict[str, float]:
    """Run a fresh driver over the frames (t = index / fps) and summarize what it saw.
    commands (the simple driver only): the recorded run's commands, which moved the car."""
    if commands is not None and driver != "simple":
        raise ValueError("commands need the simple driver")
    driver = make_driver(driver, params, camera)
    counts = {c: 0 for c in Confidence}
    dash_curv, dash_speed, speeds = [], [], []
    n = 0
    for i, frame in enumerate(frames):
        if commands is not None and 0 < i <= len(commands):
            driver.ran(commands[i - 1])
        r = driver.step(frame, i / fps)
        n += 1
        counts[r.confidence] += 1
        speeds.append(r.command.speed)
        if r.confidence == Confidence.DASHES:
            dash_curv.append(r.lane.curvature)
            dash_speed.append(r.command.speed)
    stats: Dict[str, float] = {"frames": n}
    for c in Confidence:
        stats[f"share_{c.name}"] = counts[c] / n if n else 0.0
    stats["dashes_median_curvature"] = float(np.median(dash_curv)) if dash_curv else math.nan
    stats["dashes_mean_speed"] = _mean(dash_speed)
    stats["mean_speed"] = _mean(speeds)
    return stats


def _video_frames(path: str) -> Iterator[np.ndarray]:
    cap = cv2.VideoCapture(path)
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                return
            yield frame
    finally:
        cap.release()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="What the driver sees on a recorded video.")
    ap.add_argument("--video", required=True)
    ap.add_argument("--params", help="driver parameters (JSON); default: the built-in ones")
    ap.add_argument("--camera", help="camera calibration (default: the default camera)")
    ap.add_argument("--fps", type=float, default=20.0, help="frame rate of the recording (default: 20)")
    ap.add_argument("--driver", choices=DRIVER_NAMES, default="classic", help="classic (default) or simple")
    ap.add_argument("--commands", help="the recorded run's CSV (with --driver simple): moves its memory")
    args = ap.parse_args(argv)
    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        print(f"error: cannot open {args.video}", file=sys.stderr)
        return 2
    cap.release()
    params = load_params(args.params) if args.params else Params()
    if args.commands and args.driver != "simple":
        print("error: --commands needs --driver simple", file=sys.stderr)
        return 2
    commands = read_commands(args.commands) if args.commands else None
    stats = replay_stats(_video_frames(args.video), params, args.fps, args.camera, args.driver, commands)
    for key, value in stats.items():
        print(f"{key}: {value:.4f}" if isinstance(value, float) else f"{key}: {value}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
