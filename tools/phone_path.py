"""
The car's true path on the mat from a video of a drive taken from above with a hand-held phone:
where it drove, how fast, and how tight its full-lock turns are. It is the ground truth for
tuning the simulator and the driver.

    python -m tools.phone_path --video <phone.mp4> [--commands output/car_X.csv] [--sheet 100x70]

The sheet (a pink mat) must be seen whole in at least one frame: its corners give the straightened
mat, and every other frame is laid on that one by its own features, so the phone may move. The car
is the yellow and black blob. It writes <video>_path.png (the path on the straightened mat,
coloured by speed) and <video>_path.csv (time in the video, x, y, heading, speed). x runs along
the sheet's long side and y across it, from the corner that is top left in the picture; the
heading is the direction of travel, clockwise seen from above. Which end of the mat is which
cannot be known without a known picture: --flip turns the result by 180 degrees.

With --commands (the drive's CSV) it also finds the time between the video and the recording, from
the turning and the wheel commands, and prints a table of the full locks and the steady speeds.

Checked 2026-12-23 on a drive of 100 s (car_20261223_144744): 10 Hz, about 4 processes.
"""

from __future__ import annotations

import argparse
import csv
import math
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Dict, Iterable, Iterator, List, Optional, Sequence, Tuple

import cv2
import numpy as np

PPC = 10                    # straightened mat: pixels per cm
RATE_HZ = 10.0              # frames followed a second, and the rate of the path written
WORKERS = 4
REFERENCE_EVERY_S = 1.5     # how often the video is searched for a frame with the whole sheet
EDGE_PX = 3                 # a sheet corner this near the frame's edge may be the edge, not the corner
MIN_PINK_SATURATION = 45    # the real mat and the simulated one (about 98) are well over it; the pale paper of
                            # the other simulated tracks is about 57
MIN_FILL = 0.93             # the pink inside the four corners, of their area: less is not the sheet
MIN_SHEET_PART = 0.08       # of the frame: a smaller pink thing is not the sheet
SIFT_FEATURES = 1500
MIN_MATCHES = 12
FOCAL_PER_SIDE = 0.8        # the phone's focal length in pixels per pixel of the frame's long side
                            # (500 px for a 624 px WhatsApp video); only the car's height
                            # correction uses it, and it moves a point by under 1 %
CAR_HEIGHT_CM = 2.0         # the middle of what is seen of the car from above
CAR_AREA_CM2 = (7.0, 22.0)  # the blob's size when it is the car alone (median 12.7, 2026-12-23)
JUMP_CM = 1.6               # a reading this far from the median of those around it is not the car
JUMP_WINDOW_S = 0.8
SMOOTH_WINDOW_S = 0.7       # a parabola through the readings this near gives place and speed
SMOOTH_MIN = 5
MOVING_CM_S = 1.0           # slower than this the direction of travel is noise
TURN_LAG_S = 0.2            # the car turns about this long after the wheel command...
STEADY_WHEEL_LAG_S = 0.15
STEADY_SPEED_LAG_S = 0.4    # ...and reaches the commanded speed about this long after it
RATE_CLIP_DEG_S = 40.0      # a reverse or a lost reading turns the direction at once: not a turn
MIN_LIKENESS = 0.3          # a lower correlation of turning and wheel: the offset is doubtful
LOCK_MIN_S = 0.6
RADIUS_MIN_S = 2.0          # a shorter lock is mostly the wheels moving and a reverse's first push: no radius
STEADY_S = 0.8


# ---- the sheet and the frames ---------------------------------------------------------------

def sheet_mask(frame: np.ndarray) -> np.ndarray:
    """The pink pixels, with the lines drawn on the sheet closed over."""
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    pink = ((hsv[..., 1] > MIN_PINK_SATURATION) & ((hsv[..., 0] > 155) | (hsv[..., 0] < 4)) & (hsv[..., 2] > 110))
    k = np.ones((13, 13), np.uint8)
    return cv2.morphologyEx(cv2.morphologyEx(pink.astype(np.uint8) * 255, cv2.MORPH_CLOSE, k), cv2.MORPH_OPEN, k)


def _line_corners(contour: np.ndarray, rough: np.ndarray) -> np.ndarray:
    """The corners where lines fitted to the four sides cross: the outline's own corner points
    are rounded off by the mask's clean-up."""
    pts = contour.astype(np.float64)
    lines = []
    for k in range(4):
        a, b = rough[k], rough[(k + 1) % 4]
        side = b - a
        along = (pts - a) @ side / (side @ side)
        off = np.abs((pts[:, 0] - a[0]) * side[1] - (pts[:, 1] - a[1]) * side[0]) / np.linalg.norm(side)
        near = pts[(along > 0.08) & (along < 0.92) & (off < 6.0)]
        if len(near) < 10:
            return rough
        vx, vy, x0, y0 = cv2.fitLine(near.astype(np.float32), cv2.DIST_HUBER, 0, 0.01, 0.01).ravel()
        lines.append((np.array([x0, y0], float), np.array([vx, vy], float)))
    out = []
    for k in range(4):
        (p, u), (q, v) = lines[k - 1], lines[k]
        den = u[0] * v[1] - u[1] * v[0]
        if abs(den) < 1e-6:
            return rough
        out.append(p + u * ((q[0] - p[0]) * v[1] - (q[1] - p[1]) * v[0]) / den)
    out = np.array(out)
    return out if np.abs(out - rough).max() < 15 else rough


def find_sheet(frame: np.ndarray) -> Optional[np.ndarray]:
    """The whole sheet's corners (clockwise in the picture, from the top left), or None."""
    mask = sheet_mask(frame)
    found = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]
    if not found:
        return None
    contour = max(found, key=cv2.contourArea)
    h, w = mask.shape
    if cv2.contourArea(contour) < MIN_SHEET_PART * w * h:
        return None
    hull = cv2.convexHull(contour)
    for e in np.arange(0.01, 0.1, 0.004):
        quad = cv2.approxPolyDP(hull, e * cv2.arcLength(hull, True), True)
        if len(quad) == 4:
            break
    if len(quad) != 4:
        return None
    quad = quad[:, 0].astype(np.float64)
    d = quad - quad.mean(0)
    quad = quad[np.argsort(np.arctan2(d[:, 1], d[:, 0]))]
    quad = _line_corners(contour[:, 0], quad)
    if (quad < EDGE_PX).any() or (quad[:, 0] > w - 1 - EDGE_PX).any() or (quad[:, 1] > h - 1 - EDGE_PX).any():
        return None
    inside = np.zeros_like(mask)
    cv2.fillConvexPoly(inside, np.round(quad).astype(np.int32), 255)
    if np.count_nonzero(mask & inside) < MIN_FILL * np.count_nonzero(inside):
        return None
    return quad.astype(np.float32)


def sheet_homography(corners: np.ndarray, sheet_cm: Tuple[float, float], flip: bool = False) -> np.ndarray:
    """Picture pixels -> straightened mat pixels, the sheet's long side along x."""
    long_cm, short_cm = max(sheet_cm), min(sheet_cm)
    side = [np.linalg.norm(corners[(k + 1) % 4] - corners[k]) for k in range(4)]
    turn = 0 if side[0] + side[2] >= side[1] + side[3] else 1       # 1: the phone stands across the sheet
    turn += 2 if flip else 0
    w, h = long_cm * PPC, short_cm * PPC
    dst = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    return cv2.getPerspectiveTransform(np.float32(np.roll(corners, -turn, axis=0)), dst)


def sample_frames(video: str, every_s: float) -> Iterator[Tuple[float, np.ndarray]]:
    cap = cv2.VideoCapture(video)
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not cap.isOpened() or fps <= 0:
        return
    for t in np.arange(0.5, cap.get(cv2.CAP_PROP_FRAME_COUNT) / fps - 0.3, every_s):
        cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
        ok, frame = cap.read()
        if ok:
            yield float(t), frame


def choose_reference(frames: Iterable[Tuple[float, np.ndarray]]
                     ) -> Optional[Tuple[float, np.ndarray, np.ndarray]]:
    """(time, frame, corners) of the frame to lay the others on: of those showing the whole
    sheet, the largest and sharpest view; None when there is none."""
    best, score = None, 0.0
    for t, frame in frames:
        corners = find_sheet(frame)
        if corners is None:
            continue
        sharp = cv2.Laplacian(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var()
        s = cv2.contourArea(corners) * math.sqrt(sharp)
        if s > score:
            best, score = (t, frame, corners), s
    return best


def camera_place(H: np.ndarray, shape: Sequence[int]) -> Tuple[float, float, float]:
    """(x, y, height) cm of the phone over the mat, from a frame's homography to the mat."""
    h, w = shape[:2]
    f = FOCAL_PER_SIDE * max(h, w)
    K = np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1.0]])
    B = np.linalg.inv(K) @ np.linalg.inv(H) @ np.diag([PPC, PPC, 1.0])
    scale = 2 / (np.linalg.norm(B[:, 0]) + np.linalg.norm(B[:, 1]))
    if B[2, 2] < 0:
        scale = -scale                          # the mat is in front of the phone
    r1, r2, t = (B * scale).T
    U, _, Vt = np.linalg.svd(np.column_stack([r1, r2, np.cross(r1, r2)]))
    centre = -(U @ Vt).T @ t
    return float(centre[0]), float(centre[1]), float(abs(centre[2]))


def find_car(flat: np.ndarray, seen: np.ndarray) -> Optional[Tuple[float, float, float]]:
    """(x cm, y cm, area cm2) of the yellow and black blob on the straightened mat, or None.
    The marker lines are thinner than the opening, so only the car is left of the dark."""
    hsv = cv2.cvtColor(flat, cv2.COLOR_BGR2HSV)
    yellow = (hsv[..., 0] > 12) & (hsv[..., 0] < 40) & (hsv[..., 1] > 90) & (hsv[..., 2] > 90)
    gray = cv2.cvtColor(flat, cv2.COLOR_BGR2GRAY)
    dark = cv2.morphologyEx((gray < 90).astype(np.uint8), cv2.MORPH_OPEN, np.ones((11, 11), np.uint8)) > 0
    body = ((yellow | dark) & (seen > 0)).astype(np.uint8)
    body = cv2.morphologyEx(body, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    body = cv2.morphologyEx(body, cv2.MORPH_OPEN, np.ones((9, 9), np.uint8))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(body)
    best, most = None, 120                      # at least 1.2 cm2 of yellow: not a black sign
    for j in range(1, n):
        x0, y0, bw, bh, area = stats[j]
        yellows = np.count_nonzero(yellow[y0:y0 + bh, x0:x0 + bw] & (labels[y0:y0 + bh, x0:x0 + bw] == j))
        if area > 500 and yellows > most:
            best, most = j, yellows
    if best is None:
        return None
    ys, xs = np.nonzero(labels == best)
    (cx, cy), _, _ = cv2.minAreaRect(np.c_[xs, ys].astype(np.float32))
    return cx / PPC, cy / PPC, stats[best, 4] / PPC ** 2


class Mat:
    """The straightened mat of the reference frame, and the laying of other frames on it."""

    def __init__(self, reference: np.ndarray, corners: np.ndarray, sheet_cm: Tuple[float, float],
                 flip: bool = False):
        H0 = sheet_homography(corners, sheet_cm, flip)
        self.size = (round(max(sheet_cm) * PPC), round(min(sheet_cm) * PPC))
        self.flat = cv2.warpPerspective(reference, H0, self.size)
        self._sift = cv2.SIFT_create(SIFT_FEATURES)
        inside = np.zeros(reference.shape[:2], np.uint8)        # only the mat itself lies flat
        cv2.fillConvexPoly(inside, np.round(corners).astype(np.int32), 255)
        inside = cv2.erode(inside, np.ones((5, 5), np.uint8))
        keys, self._desc = self._sift.detectAndCompute(cv2.cvtColor(reference, cv2.COLOR_BGR2GRAY), inside)
        self._points = cv2.perspectiveTransform(np.float32([k.pt for k in keys]).reshape(-1, 1, 2), H0)[:, 0]

    def lay(self, frame: np.ndarray) -> Optional[np.ndarray]:
        """The frame's homography to the straightened mat, or None."""
        keys, desc = self._sift.detectAndCompute(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), None)
        if desc is None or len(keys) < MIN_MATCHES:
            return None
        pairs = cv2.BFMatcher(cv2.NORM_L2).knnMatch(desc, self._desc, k=2)
        good = [p[0] for p in pairs if len(p) == 2 and p[0].distance < 0.75 * p[1].distance]
        if len(good) < MIN_MATCHES:
            return None
        H, inliers = cv2.findHomography(np.float32([keys[m.queryIdx].pt for m in good]),
                                        self._points[[m.trainIdx for m in good]], cv2.RANSAC, 6.0)
        return None if H is None or inliers.sum() < MIN_MATCHES else H

    def observe(self, t: float, frame: np.ndarray) -> List[float]:
        """[t, car x, car y, car area, phone x, phone y, phone height]; NaN where not seen."""
        row = [t] + [math.nan] * 6
        H = self.lay(frame)
        if H is None:
            return row
        seen = cv2.warpPerspective(np.full(frame.shape[:2], 255, np.uint8), H, self.size)
        car = find_car(cv2.warpPerspective(frame, H, self.size), seen)
        if car is not None:
            row[1:] = [*car, *camera_place(H, frame.shape)]
        return row


# ---- the path -------------------------------------------------------------------------------

@dataclass
class Track:
    """The car's path, evenly spaced in time (NaN where it was not seen)."""
    t: np.ndarray
    x: np.ndarray           # cm
    y: np.ndarray
    speed: np.ndarray       # cm/s
    heading: np.ndarray     # rad, unwrapped, direction of travel
    rate: np.ndarray        # rad/s, + = to the right

    def shifted(self, seconds: float) -> "Track":
        return replace(self, t=self.t + seconds)


def correct_height(x: np.ndarray, y: np.ndarray, phone_x: np.ndarray, phone_y: np.ndarray,
                   phone_height: float, car_height: float = CAR_HEIGHT_CM) -> Tuple[np.ndarray, np.ndarray]:
    """Where the car is, from where it appears on the mat: it stands above the mat, so it looks
    farther from the point under the phone by car_height / phone_height."""
    k = car_height / phone_height
    return x - k * (x - phone_x), y - k * (y - phone_y)


def make_track(obs: np.ndarray, car_height_cm: float = CAR_HEIGHT_CM) -> Track:
    """The observations (rows of Mat.observe) corrected for height, without jumps, smoothed."""
    t, x, y, area, cx, cy, height = obs.T
    ok = np.isfinite(x) & (area > CAR_AREA_CM2[0]) & (area < CAR_AREA_CM2[1])
    if ok.sum() < SMOOTH_MIN:
        raise ValueError("the car was not found in enough frames")
    x, y = correct_height(x[ok], y[ok], cx[ok], cy[ok], float(np.median(height[ok])), car_height_cm)
    t = t[ok]
    for _ in range(2):
        near = [np.abs(t - a) < JUMP_WINDOW_S for a in t]
        mx = np.array([np.median(x[m]) for m in near])
        my = np.array([np.median(y[m]) for m in near])
        keep = np.hypot(x - mx, y - my) < JUMP_CM
        t, x, y = t[keep], x[keep], y[keep]
    if not any((np.abs(t - a) < SMOOTH_WINDOW_S).sum() >= SMOOTH_MIN for a in t):
        raise ValueError("the car was not found in enough frames")
    grid = np.arange(t[0], t[-1] + 1e-6, 1 / RATE_HZ)
    out = np.full((len(grid), 4), np.nan)           # x, y, vx, vy
    for i, a in enumerate(grid):
        m = np.abs(t - a) < SMOOTH_WINDOW_S
        if m.sum() >= SMOOTH_MIN:
            px, py = np.polyfit(t[m] - a, x[m], 2), np.polyfit(t[m] - a, y[m], 2)
            out[i] = px[2], py[2], px[1], py[1]
    sx, sy, vx, vy = out.T
    heading = np.arctan2(vy, vx)
    seen = np.isfinite(heading)
    heading[seen] = np.unwrap(heading[seen])
    rate = np.gradient(heading, 1 / RATE_HZ) if len(grid) > 1 else np.zeros(1)
    return Track(grid, sx, sy, np.hypot(vx, vy), heading, rate)


# ---- beside the recording's commands --------------------------------------------------------

def time_offset(track: Track, T: np.ndarray, wheel: np.ndarray) -> Optional[Tuple[float, float]]:
    """(recording time - video time, correlation): the shift at which the car's turning follows
    the wheel commands best."""
    rate = np.clip(np.degrees(track.rate), -RATE_CLIP_DEG_S, RATE_CLIP_DEG_S)
    moving = np.isfinite(rate) & (track.speed > MOVING_CM_S)
    need = max(20, min(300, int(0.6 * moving.sum())))       # 30 s of overlap, less for a short drive
    best = None
    for off in np.arange(T[0] - track.t[-1], T[-1] - track.t[0], 1 / RATE_HZ):
        w = np.interp(track.t + off - TURN_LAG_S, T, wheel, left=np.nan, right=np.nan)
        m = moving & np.isfinite(w)
        if m.sum() < need or np.ptp(w[m]) == 0 or np.ptp(rate[m]) == 0:
            continue
        r = float(np.corrcoef(w[m], rate[m])[0, 1])
        if best is None or r > best[1]:
            best = (float(off), r)
    return best


def _runs(values: np.ndarray) -> Iterator[Tuple[int, int]]:
    """(first, last) index of each run of equal values."""
    edges = np.flatnonzero(np.diff(values)) + 1
    for i, j in zip(np.r_[0, edges], np.r_[edges, len(values)]):
        yield int(i), int(j) - 1


@dataclass
class Lock:
    side: str
    start: float            # s, in the recording
    end: float
    command: float          # speed command, %
    turned_deg: float       # + = to the right
    speed: float            # cm/s
    deg_s: float
    radius_cm: float


def lock_table(track: Track, T: np.ndarray, wheel: np.ndarray, speed: np.ndarray) -> List[Lock]:
    """One row for each full lock driven; track is in the recording's time. The radius comes from
    the chord between its ends, which was found more exact than speed over turn rate."""
    state = np.where(wheel >= 99, 1, np.where(wheel <= 1, -1, 0)) * np.sign(speed)     # forward or back
    side = np.where(wheel >= 99, 1, -1)
    out = []
    for i, j in _runs(state * 2 + (state != 0) * side):
        if state[i] == 0 or T[j] - T[i] <= LOCK_MIN_S:
            continue
        a, b = T[i], T[j]
        seen = np.flatnonzero((track.t >= a - 0.05) & (track.t <= b + 0.05) & np.isfinite(track.heading)
                              & (track.speed > MOVING_CM_S))
        if len(seen) < 3:
            continue
        p, q = seen[0], seen[-1]
        turn = float(track.heading[q] - track.heading[p])
        chord = math.hypot(track.x[q] - track.x[p], track.y[q] - track.y[p])
        half = abs(math.sin(turn / 2))
        steady = seen[(track.t[seen] > a + 0.6) & (track.t[seen] < b - 0.2)]
        long_enough = track.t[q] - track.t[p] >= RADIUS_MIN_S
        radius = chord / (2 * half) if half > 0.15 and long_enough else math.nan  # half: near 0 or a full circle
        out.append(Lock("right" if wheel[i] >= 99 else "left", float(a), float(b),
                        float(np.median(speed[i:j + 1])), math.degrees(turn),
                        float(np.median(track.speed[steady if len(steady) else seen])),
                        abs(math.degrees(turn)) / float(track.t[q] - track.t[p]), radius))
    return out


def steady_speeds(track: Track, T: np.ndarray, wheel: np.ndarray, speed: np.ndarray
                  ) -> Dict[int, Tuple[float, float]]:
    """{speed command: (cm/s, seconds)} while the wheel was nearly straight and the command held."""
    w = np.interp(track.t - STEADY_WHEEL_LAG_S, T, wheel, left=np.nan, right=np.nan)
    v = np.interp(track.t - STEADY_SPEED_LAG_S, T, speed, left=np.nan, right=np.nan)
    n = int(STEADY_S * RATE_HZ)

    def held(m: np.ndarray) -> np.ndarray:
        return np.convolve(m.astype(float), np.ones(n) / n, "same") > 0.99

    straight = held(np.abs(w - 50) < 12) & np.isfinite(track.speed)
    out = {}
    for pct in sorted({int(round(s)) for s in speed if round(s) != 0}):
        # the recorded command is the percent times the car's trim (6 % -> 6.05)
        m = straight & held(np.abs(v - pct) < max(0.15, 0.012 * abs(pct)))
        if m.sum() > 8:
            out[pct] = (float(np.median(track.speed[m])), float(m.sum() / RATE_HZ))
    return out


# ---- results --------------------------------------------------------------------------------

def draw_path(flat: np.ndarray, track: Track) -> np.ndarray:
    """The path on the straightened mat, coloured by speed, with the legend under it."""
    seen = np.isfinite(track.x)
    top = max(1.0, float(np.ceil(np.percentile(track.speed[seen], 98))))
    colours = cv2.applyColorMap(np.arange(256, dtype=np.uint8).reshape(-1, 1), cv2.COLORMAP_TURBO)[:, 0]
    img = np.vstack([flat, np.full((60, flat.shape[1], 3), 255, np.uint8)])
    px = np.round(np.c_[track.x, track.y] * PPC)
    for i in range(1, len(track.t)):
        if seen[i] and seen[i - 1]:
            c = colours[int(np.clip(track.speed[i] / top, 0, 1) * 255)]
            cv2.line(img, tuple(int(v) for v in px[i - 1]), tuple(int(v) for v in px[i]),
                     tuple(int(v) for v in c), 3, cv2.LINE_AA)
    first = np.flatnonzero(seen)[0]
    cv2.circle(img, tuple(int(v) for v in px[first]), 7, (0, 0, 0), 2, cv2.LINE_AA)
    y = flat.shape[0]
    img[y + 12:y + 32, 20:20 + 256] = colours[None, :, :]
    for text, x in (("0", 16), (f"{top:.0f} cm/s", 256), ("circle = start", 420)):
        cv2.putText(img, text, (x, y + 52), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1, cv2.LINE_AA)
    return img


def write_results(out_dir: Path, stem: str, flat: np.ndarray, track: Track) -> Tuple[Path, Path]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    png, table = out_dir / f"{stem}_path.png", out_dir / f"{stem}_path.csv"
    png.write_bytes(cv2.imencode(".png", draw_path(flat, track))[1].tobytes())  # imwrite fails on Hebrew paths
    with open(table, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["time", "x_cm", "y_cm", "heading_deg", "speed_cm_s"])
        for t, x, y, h, v in zip(track.t, track.x, track.y, np.degrees(track.heading), track.speed):
            if np.isfinite(x):
                w.writerow([f"{t:.2f}", f"{x:.2f}", f"{y:.2f}", f"{(h + 180) % 360 - 180:.1f}", f"{v:.2f}"])
    return png, table


def read_commands(path: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    return tuple(np.array([float(r[k]) for r in rows]) for k in ("time", "wheel", "speed"))


def print_tables(track: Track, T: np.ndarray, wheel: np.ndarray, speed: np.ndarray) -> None:
    found = time_offset(track, T, wheel)
    if found is None:
        print("the video and the recording could not be lined up (too little driving in common)")
        return
    offset, likeness = found
    print(f"recording time = video time {offset:+.1f} s (correlation of turning and wheel {likeness:.2f})")
    if likeness < MIN_LIKENESS:
        print("that is weak: is this the video of this drive?")
    car = track.shifted(offset)
    print("full locks (turned: + = right):")
    print("  side    start     end  command  turned deg  cm/s  deg/s  radius cm")
    for k in lock_table(car, T, wheel, speed):
        print(f"  {k.side:5s} {k.start:7.2f} {k.end:7.2f} {k.command:6.1f} % {k.turned_deg:11.0f} "
              f"{k.speed:5.2f} {k.deg_s:6.1f} {k.radius_cm:10.1f}")
    print("steady speed nearly straight:")
    for pct, (v, seconds) in steady_speeds(car, T, wheel, speed).items():
        print(f"  {pct:3d} %  {v:5.2f} cm/s   over {seconds:.1f} s")


# ---- the video ------------------------------------------------------------------------------

def _follow_part(job) -> List[List[float]]:
    video, first, last, step, reference, corners, sheet_cm, flip = job
    cv2.setNumThreads(1)                                    # the processes are the parallelism
    mat = Mat(reference, corners, sheet_cm, flip)
    cap = cv2.VideoCapture(video)
    cap.set(cv2.CAP_PROP_POS_FRAMES, first)
    rows = []
    for i in range(first, last):
        if not cap.grab():
            break
        if i % step == 0:
            ok, frame = cap.retrieve()
            if ok:
                rows.append(mat.observe(cap.get(cv2.CAP_PROP_POS_MSEC) / 1000, frame))
    return rows


def follow_video(video: str, reference: np.ndarray, corners: np.ndarray, sheet_cm: Tuple[float, float],
                 flip: bool) -> np.ndarray:
    cap = cv2.VideoCapture(video)
    n, fps = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), cap.get(cv2.CAP_PROP_FPS)
    step = max(1, round(fps / RATE_HZ))
    workers = min(WORKERS, os.cpu_count() or 1)
    edges = np.linspace(0, n, workers + 1).astype(int)
    jobs = [(video, int(a), int(b), step, reference, corners, sheet_cm, flip) for a, b in zip(edges, edges[1:])]
    with ProcessPoolExecutor(workers) as pool:
        rows = [r for part in pool.map(_follow_part, jobs) for r in part]
    return np.array(sorted(rows))


def _sheet(text: str) -> Tuple[float, float]:
    try:
        w, h = (float(v) for v in text.lower().split("x"))
    except ValueError:
        raise argparse.ArgumentTypeError("the sheet is given as WIDTHxHEIGHT in cm, like 100x70")
    return w, h


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    ap.add_argument("--video", required=True, help="the phone's video, taken from above")
    ap.add_argument("--commands", help="the drive's CSV (output/car_X.csv)")
    ap.add_argument("--sheet", type=_sheet, default=(100.0, 70.0), help="the sheet's size in cm")
    ap.add_argument("--out", default="output")
    ap.add_argument("--flip", action="store_true", help="turn the mat by 180 degrees")
    a = ap.parse_args(argv)
    commands = read_commands(a.commands) if a.commands else None       # fail before the slow part
    ref = choose_reference(sample_frames(a.video, REFERENCE_EVERY_S))
    if ref is None:
        print(f"No frame of {a.video} shows the whole sheet with all four corners, so the mat cannot "
              f"be straightened: film it again with the whole sheet in view.", file=sys.stderr)
        return 2
    t, frame, corners = ref
    print(f"reference frame at {t:.1f} s")
    obs = follow_video(a.video, frame, corners, a.sheet, a.flip)
    try:
        track = make_track(obs)
    except ValueError as e:
        print(f"{e}.", file=sys.stderr)
        return 3
    found = np.isfinite(obs[:, 1])
    print(f"{len(obs)} frames followed, the car found in {found.sum()}; phone about "
          f"{np.median(obs[found, 6]):.0f} cm above the mat")
    flat = Mat(frame, corners, a.sheet, a.flip).flat
    png, table = write_results(a.out, Path(a.video).stem, flat, track)
    print(f"wrote {png} and {table}")
    if commands is not None:
        print_tables(track, *commands)
    return 0


if __name__ == "__main__":
    sys.exit(main())
