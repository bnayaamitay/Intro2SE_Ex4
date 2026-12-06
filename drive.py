"""
Run the driver on a video and save what it decided.

    python drive.py --video path/to/video.mp4

Writes, into output/:
    <name>_overlay.mp4   the video with the lane center in yellow and Wheel / Speed
    <name>.csv           one row per frame: time, frame, wheel, speed, center_offset
    <name>_debug.mp4     (with --debug) the bird's-eye view, to help tuning
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from collections import Counter
from pathlib import Path

import cv2

from core.controls import CSV_COLUMNS, csv_row
from driver.driver import Driver
from driver.lane import Confidence
from driver.overlay import draw, draw_debug
from driver.params import load_params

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
        driver = Driver(params, args.camera)
    except (OSError, ValueError, KeyError, json.JSONDecodeError) as exc:
        return _fail(f"bad parameters: {exc}")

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
    overlay_out = _writer(out_dir / f"{video.stem}_overlay.mp4", fps, (w, h))
    debug_out = None
    counts: Counter = Counter()
    index = 0
    started = time.perf_counter()

    with open(out_dir / f"{video.stem}.csv", "w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        try:
            while ok:
                t = frame_time(index, fps)
                result = driver.step(frame, t)
                counts[result.confidence] += 1
                writer.writerow(csv_row(t, index, result.command, result.center_offset))
                shown = draw(frame, result)
                overlay_out.write(shown)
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
            overlay_out.release()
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
    return run(parser.parse_args(argv))


if __name__ == "__main__":
    sys.exit(main())
