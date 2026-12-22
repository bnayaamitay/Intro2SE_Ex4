"""
The car's speed per speed command, measured from a recording: the dashes on the road are
found in the bird's-eye view (which is in cm) and followed from frame to frame, and the
distance they move is summed over the frames driven at each command. The mat's dashes
repeat every 4-6 cm, so above about 20 cm/s (13 fps) they alias and read low:
core.car_specs.SPEED_TABLE is now measured on floor tiles (tools/tile_odometry.py).

    python -m tools.speed_from_video --video output/car_..._original.mp4 --csv output/car_....csv

The camera (lens and mount after C) is read from the recording's car_X_camera.json when it is
there (or --camera-file), so the distances are seen as the car saw them.

Frames less than SETTLE_S after the command changed (the car answers late), frames
with fewer than two dashes matched (the car lifted, no dashes in view) and frames
steered more than STRAIGHT_WHEEL_OFF from straight (in a turn the dashes slide sideways and
turn, and their forward shift is not the speed) give no reading and are left out, along
with their time. Each speed is printed with the seconds it was measured over.

It also prints how the car answers each change of the speed command (from a speed held at
least SETTLE_S): the time from the change until the speed has gone 10, 63 and 90 % of the
way to the new speed. 10 % is about the delay before the car answers; 63 % minus it is the
time constant of the build-up (sim/params.py: speed_delay_s, speed_tau_up_s, speed_tau_down_s).

To measure: record, press C, then in Auto lock the speed with a digit key (3 = 30 %, ...,
0 = 100 %) and let the driver lap the track for 10 s or more at each speed.
"""

from __future__ import annotations

import argparse
import csv
import sys
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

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
STRAIGHT_WHEEL_OFF = 10.0       # frames steered more than this from straight (wheel 50) are left out
SMOOTH_READINGS = 5             # the response: a running median over this many frames' speeds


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


def _straight(shifts: Sequence[Optional[float]], wheels: Optional[Sequence[float]],
              max_wheel_off: Optional[float]) -> List[Optional[float]]:
    """The shifts, with None where the car was steered more than max_wheel_off from straight."""
    if wheels is None or max_wheel_off is None:
        return list(shifts)
    return [None if abs(w - 50.0) > max_wheel_off else d for d, w in zip(shifts, wheels)]


def speed_table(times: Sequence[float], commands: Sequence[float], shifts: Sequence[Optional[float]],
                settle_s: float = 0.0, wheels: Optional[Sequence[float]] = None,
                max_wheel_off: Optional[float] = None) -> Dict[int, Tuple[float, float]]:
    """(cm/s, seconds measured) per speed command: the distance summed over the frames with
    a reading, over their time. shifts[i] is the move from frame i - 1 to frame i, at
    commands[i]. Frames less than settle_s after the command changed are left out (the car
    answers late), and so are frames steered more than max_wheel_off from straight."""
    shifts = _straight(shifts, wheels, max_wheel_off)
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
    return {c: (dist[c] / time[c], time[c]) for c in dist if time[c] > 0}


def speed_per_command(times: Sequence[float], commands: Sequence[float],
                      shifts: Sequence[Optional[float]], settle_s: float = 0.0,
                      wheels: Optional[Sequence[float]] = None,
                      max_wheel_off: Optional[float] = None) -> Dict[int, float]:
    """cm/s per speed command (speed_table without the seconds)."""
    return {c: v for c, (v, _) in speed_table(times, commands, shifts, settle_s, wheels, max_wheel_off).items()}


@dataclass
class Response:
    """How the car answered one change of the speed command."""
    t: float                    # when the command changed (s, the recording's clock)
    from_pct: int
    to_pct: int
    from_cm_s: float            # the measured speeds of the two commands
    to_cm_s: float
    t10: Optional[float]        # s from the change until 10 / 63 / 90 % of the way; None: not reached
    t63: Optional[float]
    t90: Optional[float]


def _crossing(ts: np.ndarray, frac: np.ndarray, level: float) -> Optional[float]:
    """The first time frac reaches level, between the two readings around it."""
    hit = np.flatnonzero(frac >= level)
    if len(hit) == 0:
        return None
    k = int(hit[0])
    if k == 0:
        return float(ts[0])
    a, b = frac[k - 1], frac[k]
    return float(ts[k - 1] + (ts[k] - ts[k - 1]) * (level - a) / (b - a))


def responses(times: Sequence[float], commands: Sequence[float], shifts: Sequence[Optional[float]],
              steady: Dict[int, float], smooth: int = SMOOTH_READINGS, min_before_s: float = 0.0,
              wheels: Optional[Sequence[float]] = None,
              max_wheel_off: Optional[float] = None) -> List[Response]:
    """Each change between two commands whose speeds were measured (steady, cm/s) and differ
    by 1 cm/s or more, after the old command was held min_before_s: the times until the speed
    (a running median of smooth frames, each frame's speed at the middle of its interval)
    has gone 10, 63 and 90 % of the way, before the next change."""
    shifts = _straight(shifts, wheels, max_wheel_off)
    times = np.asarray(times, float)
    changes = [i for i in range(1, len(times)) if commands[i] != commands[i - 1]]
    out = []
    for n, i in enumerate(changes):
        start = changes[n - 1] if n > 0 else 0
        end = changes[n + 1] if n + 1 < len(changes) else len(times)
        a, b = int(round(commands[i - 1])), int(round(commands[i]))
        if a not in steady or b not in steady or abs(steady[b] - steady[a]) < 1.0:
            continue
        if times[i] - times[start] < min_before_s:
            continue
        ts, vs = [], []
        for j in range(i, end):
            if shifts[j] is not None and times[j] > times[j - 1]:
                ts.append((times[j] + times[j - 1]) / 2 - times[i])
                vs.append(shifts[j] / (times[j] - times[j - 1]))
        if not vs:
            continue
        k = max(1, smooth)
        v = np.array([np.median(vs[max(0, m - k // 2):m + k // 2 + 1]) for m in range(len(vs))])
        frac = (v - steady[a]) / (steady[b] - steady[a])
        ts_ = np.array(ts)
        out.append(Response(float(times[i]), a, b, steady[a], steady[b],
                            _crossing(ts_, frac, 0.1), _crossing(ts_, frac, 0.632), _crossing(ts_, frac, 0.9)))
    return out


def calibration_for(video: str, camera_file: Optional[str], params: Params, camera: str):
    """(the calibration to see the recording through, a line saying where it came from)."""
    from tools.replay_stats import camera_file_for
    path = camera_file or camera_file_for(video)
    if path:
        mount, lens = load_camera(path)
        return car_calibration(mount, lens), (f"camera from {path}: horizon row {mount.horizon_row:.1f}, "
                                              f"yaw {mount.yaw_deg:+.2f} deg, lens {'yes' if lens else 'no'}")
    return params.calibration(camera), f"no camera file next to the video: the default {camera} calibration"


def read_run(video: str, csv_path: str, params: Params, camera: str = "car",
             calibration: Optional[Calibration] = None):
    """(times, speed commands, wheels, dash shifts) of a recording, one per frame."""
    with open(csv_path, newline="") as f:
        rows = list(csv.DictReader(f))
    times = [float(r["time"]) for r in rows]
    commands = [float(r["speed"]) for r in rows]
    wheels = [float(r["wheel"]) for r in rows]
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
    return times[:n], commands[:n], wheels[:n], shifts


def measure(video: str, csv_path: str, params: Params, camera: str = "car",
            settle_s: float = SETTLE_S, calibration: Optional[Calibration] = None,
            max_wheel_off: Optional[float] = STRAIGHT_WHEEL_OFF) -> Dict[int, float]:
    times, commands, wheels, shifts = read_run(video, csv_path, params, camera, calibration)
    return speed_per_command(times, commands, shifts, settle_s, wheels, max_wheel_off)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    ap.add_argument("--video", required=True)
    ap.add_argument("--csv", required=True)
    ap.add_argument("--params", help="driver params JSON (default: the defaults)")
    ap.add_argument("--camera", default="car")
    ap.add_argument("--settle", type=float, default=SETTLE_S, help="seconds left out after a command change")
    ap.add_argument("--max-wheel-off", type=float, default=STRAIGHT_WHEEL_OFF,
                    help="frames steered more than this from straight (50) are left out")
    ap.add_argument("--camera-file", default=None,
                    help="the camera to see through (default: car_X_camera.json next to the video)")
    a = ap.parse_args(argv)
    params = load_params(a.params) if a.params else Params()
    calibration, note = calibration_for(a.video, a.camera_file, params, a.camera)
    print(note)
    times, commands, wheels, shifts = read_run(a.video, a.csv, params, a.camera, calibration)
    table = speed_table(times, commands, shifts, a.settle, wheels, a.max_wheel_off)
    print(f"speed per command (frames within {a.max_wheel_off:g} of straight, "
          f"{a.settle:g} s after each change left out):")
    for c, (v, secs) in sorted(table.items()):
        print(f"{c:4d} %  {v:6.1f} cm/s   over {secs:5.1f} s")
    steady = {c: v for c, (v, _) in table.items()}
    rs = responses(times, commands, shifts, steady, min_before_s=a.settle, wheels=wheels,
                   max_wheel_off=a.max_wheel_off)
    if rs:
        print("answer to a change (s from the change until 10 / 63 / 90 % of the way):")
        fmt = lambda x: "  -  " if x is None else f"{x:5.2f}"
        for r in rs:
            print(f"  at {r.t:6.1f} s  {r.from_pct:4d} -> {r.to_pct:4d} %  "
                  f"({r.from_cm_s:5.1f} -> {r.to_cm_s:5.1f} cm/s)   {fmt(r.t10)} {fmt(r.t63)} {fmt(r.t90)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
