"""
Run the driver on a video and save what it decided.

    python drive.py --video path/to/video.mp4
    python drive.py --driver simple --video output/car_X_original.mp4 --commands output/car_X.csv

Writes, into output/:
    <name>_overlay.mp4   the video with the lane center in yellow and Wheel / Speed
    <name>.csv           one row per frame: time, frame, wheel, speed, center_offset
    <name>_debug.mp4     (with --debug) the bird's-eye view, to help tuning
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections import Counter
from pathlib import Path

import cv2

from driver.choose import DRIVER_NAMES, make_driver
from driver.lane import Confidence
from driver.overlay import draw_debug
from driver.params import load_params
from driver.recording import Recorder, read_commands

FALLBACK_FPS = 25.0
ESC = 27


def frame_time(index: int, fps: float) -> float:
    """Time of a frame in seconds. Falls back to 25 fps when the video's fps is unusable."""
    if not (isinstance(fps, (int, float)) and math.isfinite(fps) and fps > 0):
        fps = FALLBACK_FPS
    return index / fps


def _fail(message: str) -> int:
    print(f"error: {message}", file=sys.stderr)
    return 2


def _writer(path: Path, fps: float, size) -> cv2.VideoWriter:
    return cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)


def run(args: argparse.Namespace) -> int:
    video = Path(args.video)
    if not video.is_file():
        return _fail(f"video not found: {video}")
    try:
        params = load_params(args.params)
        driver = make_driver(args.driver, params, args.camera)
    except (OSError, ValueError, KeyError, json.JSONDecodeError) as exc:
        return _fail(f"bad parameters: {exc}")
    commands = None
    if args.commands is not None:
        if args.driver != "simple":
            return _fail("--commands needs --driver simple (it moves the simple driver's memory)")
        try:
            commands = read_commands(args.commands)
        except (OSError, ValueError, KeyError) as exc:
            return _fail(f"bad commands file: {exc}")

    cap = cv2.VideoCapture(str(video))
    ok, frame = cap.read() if cap.isOpened() else (False, None)
    if not ok:
        return _fail(f"cannot read any frame from {video}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    if not (math.isfinite(fps) and fps > 0):
        print(f"warning: video fps unknown, assuming {FALLBACK_FPS:g}")
        fps = FALLBACK_FPS

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    h, w = frame.shape[:2]
    debug_out = None
    counts: Counter = Counter()
    index = 0
    started = time.perf_counter()

    with Recorder(out_dir, video.stem, fps, (w, h)) as recorder:
        try:
            while ok:
                t = frame_time(index, fps)
                if commands is not None and 0 < index <= len(commands):
                    driver.ran(commands[index - 1])      # the car moved under the recorded command
                result = driver.step(frame, t)
                counts[result.confidence] += 1
                shown = recorder.write(frame, result, t, index)
                if args.debug:
                    dbg = draw_debug(result)
                    if debug_out is None:
                        debug_out = _writer(out_dir / f"{video.stem}_debug.mp4", fps, dbg.shape[1::-1])
                    debug_out.write(dbg)
                if args.show:
                    cv2.imshow("drive.py (ESC to stop)", shown)
                    if cv2.waitKey(1) & 0xFF == ESC:
                        break
                index += 1
                ok, frame = cap.read()
        finally:
            cap.release()
            if debug_out is not None:
                debug_out.release()
            if args.show:
                cv2.destroyAllWindows()

    elapsed = max(time.perf_counter() - started, 1e-9)
    shares = " ".join(f"{c.name} {100 * counts[c] / max(index, 1):.0f}%"
                      for c in sorted(Confidence, reverse=True))
    print(f"{index} frames, {index / elapsed:.1f} fps processing, {shares}")
    print(f"outputs in {out_dir}")
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Run the lane-following driver on a video.")
    parser.add_argument("--video", required=True, help="video file to process")
    parser.add_argument("--params", default=None, help="parameters JSON file (default: built-in values)")
    parser.add_argument("--camera", default=None, help="camera calibration name (default: the default camera)")
    parser.add_argument("--out-dir", default="output", help="where to write the outputs (default: output)")
    parser.add_argument("--show", action="store_true", help="show the overlay live (ESC stops)")
    parser.add_argument("--debug", action="store_true", help="also write the bird's-eye debug video")
    parser.add_argument("--driver", choices=DRIVER_NAMES, default="classic",
                        help="classic (default) or simple (driver/simple/)")
    parser.add_argument("--commands", default=None,
                        help="a recorded run's CSV: the simple driver's memory moves by its commands")
    return run(parser.parse_args(argv))


if __name__ == "__main__":
    sys.exit(main())
