"""
The car's speed per speed command, measured from a recording: the dashes on the road are
found in the bird's-eye view (which is in cm) and followed from frame to frame, and the
distance they move is summed over the frames driven at each command. This is how
core.car_specs.SPEED_TABLE was measured; a new measuring drive (straight runs at fixed
commands) updates it.

    python -m tools.speed_from_video --video output/car_..._original.mp4 --csv output/car_....csv

The camera (lens and mount after C) is read from the recording's car_X_camera.json when it is
there (or --camera-file), so the distances are seen as the car saw them.

Frames less than SETTLE_S after the command changed (the car answers late) and frames
with fewer than two dashes matched (the car lifted, no dashes in view) give no
reading and are left out, along with their time.
"""

from __future__ import annotations

import argparse
import csv
import sys
from typing import Dict, Optional, Sequence

import cv2
import numpy as np

from core.controls import FRAME_HEIGHT, FRAME_WIDTH
from driver.birdseye import BirdsEye
from driver.camera import car_calibration, load_camera
from driver.params import Calibration
from driver.lines import line_mask
from driver.params import Params, load_params

DASH_LEN_CM = (0.8, 7.0)        # a dash's length...
DASH_MAX_THICK_CM = 1.2         # ...and thickness
MATCH_SIDE_CM = 1.5             # the same dash in the next frame: at most this far sideways...
MATCH_FORWARD_CM = (-0.7, 6.0)  # ...and this far toward the car
SETTLE_S = 1.5                  # the car reaches a new command's speed about this late


def dash_centers_cm(bev: np.ndarray, valid: np.ndarray, params: Params, ppc: float) -> np.ndarray:
    """Centers (x, y in cm, y down = toward the car) of the dash-sized line pieces."""
    mask = line_mask(bev, valid, params).astype(np.uint8)
    n, _, stats, centers = cv2.connectedComponentsWithStats(mask, connectivity=8)
    out = []
    for k in range(1, n):
        x, y, w, h, area = stats[k]
        length, thick = max(w, h) / ppc, min(w, h) / ppc
        inside = 2 < y and y + h < bev.shape[0] - 2           # not cut by the view's edge
        if area >= 6 and DASH_LEN_CM[0] <= length <= DASH_LEN_CM[1] and thick <= DASH_MAX_THICK_CM and inside:
            out.append(centers[k] / ppc)
    return np.array(out, float).reshape(-1, 2)


def dash_shift_cm(prev: np.ndarray, cur: np.ndarray) -> Optional[float]:
    """How far the dashes moved toward the car between two frames (cm): the median over
    the dashes of prev matched in cur; None with fewer than two matches."""
    if len(prev) == 0 or len(cur) == 0:
        return None
    shifts = []
    for q in prev:
        d = cur - q
        ok = (np.abs(d[:, 0]) < MATCH_SIDE_CM) & (d[:, 1] > MATCH_FORWARD_CM[0]) & (d[:, 1] < MATCH_FORWARD_CM[1])
        if ok.any():
            j = int(np.argmin(np.where(ok, np.abs(d[:, 1]), np.inf)))
            shifts.append(d[j, 1])
    return float(np.median(shifts)) if len(shifts) >= 2 else None


def speed_per_command(times: Sequence[float], commands: Sequence[float],
                      shifts: Sequence[Optional[float]], settle_s: float = 0.0) -> Dict[int, float]:
    """cm/s per speed command: the distance summed over the frames with a reading, over
    their time. shifts[i] is the move from frame i - 1 to frame i, at commands[i]. Frames
    less than settle_s after the command changed are left out (the car answers late)."""
    dist: Dict[int, float] = {}
    time: Dict[int, float] = {}
    since = times[0] if len(times) else 0.0
    for i in range(1, len(times)):
        if commands[i] != commands[i - 1]:
            since = times[i]
        if shifts[i] is None or times[i] - since < settle_s:
            continue
        c = int(round(commands[i]))
        dist[c] = dist.get(c, 0.0) + shifts[i]
        time[c] = time.get(c, 0.0) + (times[i] - times[i - 1])
    return {c: dist[c] / time[c] for c in dist if time[c] > 0}


def calibration_for(video: str, camera_file: Optional[str], params: Params, camera: str):
    """(the calibration to see the recording through, a line saying where it came from)."""
    from tools.replay_stats import camera_file_for
    path = camera_file or camera_file_for(video)
    if path:
        mount, lens = load_camera(path)
        return car_calibration(mount, lens), (f"camera from {path}: horizon row {mount.horizon_row:.1f}, "
                                              f"yaw {mount.yaw_deg:+.2f} deg, lens {'yes' if lens else 'no'}")
    return params.calibration(camera), f"no camera file next to the video: the default {camera} calibration"


def measure(video: str, csv_path: str, params: Params, camera: str = "car",
            settle_s: float = SETTLE_S, calibration: Optional[Calibration] = None) -> Dict[int, float]:
    with open(csv_path, newline="") as f:
        rows = list(csv.DictReader(f))
    times = [float(r["time"]) for r in rows]
    commands = [float(r["speed"]) for r in rows]
    birdseye = BirdsEye(params, calibration if calibration is not None else params.calibration(camera))
    cap = cv2.VideoCapture(video)
    prev, shifts = None, []
    for _ in range(len(rows)):
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.resize(frame, (FRAME_WIDTH, FRAME_HEIGHT), interpolation=cv2.INTER_AREA)
        bev, valid = birdseye.warp(frame)
        cur = dash_centers_cm(bev, valid, params, birdseye.px_per_cm)
        shifts.append(None if prev is None else dash_shift_cm(prev, cur))
        prev = cur
    n = len(shifts)
    return speed_per_command(times[:n], commands[:n], shifts, settle_s)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    ap.add_argument("--video", required=True)
    ap.add_argument("--csv", required=True)
    ap.add_argument("--params", help="driver params JSON (default: the defaults)")
    ap.add_argument("--camera", default="car")
    ap.add_argument("--settle", type=float, default=SETTLE_S, help="seconds left out after a command change")
    ap.add_argument("--camera-file", default=None,
                    help="the camera to see through (default: car_X_camera.json next to the video)")
    a = ap.parse_args(argv)
    params = load_params(a.params) if a.params else Params()
    calibration, note = calibration_for(a.video, a.camera_file, params, a.camera)
    print(note)
    for c, v in sorted(measure(a.video, a.csv, params, a.camera, a.settle, calibration).items()):
        print(f"{c:4d} %  {v:6.1f} cm/s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
