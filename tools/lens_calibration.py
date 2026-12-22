"""
Measure the car camera's lens once: a chessboard on this screen, seen through the camera.

    python -m tools.lens_calibration                  # the driver's reader (GStreamer, else FFmpeg)
    python -m tools.lens_calibration --reader opencv

Only reads the camera stream: it sends nothing to the car. The computer must be on the car's
WiFi. The screen shows a chessboard. Hold the car so its camera sees the whole board, and
move it slowly: near (about 15 cm) and far (about 40 cm), the board in the middle and in each
corner of the picture, and tilted to each side. A view is kept when the board stands still
for two frames and differs from the views kept so far; the top line counts them and shows
which parts of the picture are covered. After 15 views with the board seen in all four
corners of the picture (or ENTER with at least 10) it computes the lens and saves it to
core/camera_lens.json when the error is under 1 px, the corners were covered and the lens
does not turn back inside the picture.
Keys: ENTER finishes, ESC or Q quits without saving.
"""

from __future__ import annotations

import argparse
import os
import sys
from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np

from core.car_link import RTSP_URL, CarCamera
from core.lens import LENS_PATH, Lens, save_lens
from core.stream import open_stream

PATTERN = (9, 6)                # inner corners (columns, rows): a board of 10 x 7 squares
VIEWS_DONE = 15
VIEWS_MIN = 10
MAX_RMS_PX = 1.0
MOVE_FRAC = 0.10                # a view is new when its centre moved this much of the frame width...
SIZE_FRAC = 0.20                # ...or its size changed this much...
TILT_FRAC = 0.15                # ...or its tilt (one side longer than the other) changed this much
STILL_PX = 1.5                  # the board stood still: its corners moved less than this between frames
GRID = (3, 4)                   # coverage cells (rows, columns)
SCREEN = (1920, 1080)


def chessboard_image(w: int, h: int, pattern: Tuple[int, int] = PATTERN) -> np.ndarray:
    """A w x h gray image of the board (pattern = inner corners), square squares, centred,
    with a white margin of at least one square around it."""
    cols, rows = pattern[0] + 1, pattern[1] + 1
    sq = int(min(w / (cols + 2), h / (rows + 2)))
    img = np.full((h, w), 255, np.uint8)
    x0, y0 = (w - cols * sq) // 2, (h - rows * sq) // 2
    for r in range(rows):
        for c in range(cols):
            if (r + c) % 2 == 0:
                img[y0 + r * sq: y0 + (r + 1) * sq, x0 + c * sq: x0 + (c + 1) * sq] = 0
    return img


def _shape(corners: np.ndarray) -> Tuple[np.ndarray, float, float]:
    """Centre, size (mean distance of the corners from it) and tilt (left side length over
    right side length, minus 1, and the same for top over bottom, whichever is larger)."""
    c = corners.reshape(-1, 2).astype(float)
    centre = c.mean(axis=0)
    size = float(np.hypot(*(c - centre).T).mean())
    tilt = 0.0
    if len(c) == PATTERN[0] * PATTERN[1]:
        g = c.reshape(PATTERN[1], PATTERN[0], 2)
        side = lambda a, b: float(np.hypot(*(a - b)))
        lr = side(g[0, 0], g[-1, 0]) / max(side(g[0, -1], g[-1, -1]), 1e-9) - 1
        tb = side(g[0, 0], g[0, -1]) / max(side(g[-1, 0], g[-1, -1]), 1e-9) - 1
        tilt = lr if abs(lr) >= abs(tb) else tb
    return centre, size, tilt


class ViewPicker:
    """Keeps the board views that differ from the ones kept so far."""

    def __init__(self, size: Tuple[int, int]):
        self.size = size
        self.views: List[np.ndarray] = []
        self._shapes: List[Tuple[np.ndarray, float, float]] = []
        self.covered = np.zeros(GRID, bool)

    def add(self, corners: np.ndarray) -> bool:
        """Keep corners when they differ enough from every kept view; True when kept."""
        centre, size, tilt = _shape(corners)
        for c, s, t in self._shapes:
            moved = np.hypot(*(centre - c)) >= MOVE_FRAC * self.size[0]
            resized = abs(size / s - 1) >= SIZE_FRAC
            tilted = abs(tilt - t) >= TILT_FRAC
            if not (moved or resized or tilted):
                return False
        self.views.append(np.asarray(corners, np.float32).reshape(-1, 1, 2))
        self._shapes.append((centre, size, tilt))
        pts = np.asarray(corners, float).reshape(-1, 2)
        rows = np.clip((pts[:, 1] / self.size[1] * GRID[0]).astype(int), 0, GRID[0] - 1)
        cols = np.clip((pts[:, 0] / self.size[0] * GRID[1]).astype(int), 0, GRID[1] - 1)
        self.covered[rows, cols] = True
        return True

    @property
    def corners_covered(self) -> bool:
        """The board was seen in all four corners of the picture, where the lens bends most."""
        c = self.covered
        return bool(c[0, 0] and c[0, -1] and c[-1, 0] and c[-1, -1])


def save_problem(lens: Lens, picker: ViewPicker) -> Optional[str]:
    """Why the measured lens must not be saved (None when it may)."""
    if lens.rms_px >= MAX_RMS_PX:
        return (f"error {lens.rms_px:.2f} px is not under {MAX_RMS_PX:.0f} px. Move slower and keep "
                "the whole board in the picture")
    if not picker.corners_covered:
        return "the board was not seen in all four corners of the picture. Reach each corner"
    return lens.problem()


def calibrate(views: Sequence[np.ndarray], size: Tuple[int, int], pattern: Tuple[int, int] = PATTERN) -> Lens:
    """The lens from the board's views (each the inner corners in raw pixels)."""
    cols, rows = pattern
    obj = np.zeros((cols * rows, 3), np.float32)
    obj[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2)
    rms, K, dist, _, _ = cv2.calibrateCamera([obj] * len(views),
                                             [np.asarray(v, np.float32).reshape(-1, 1, 2) for v in views],
                                             tuple(size), None, None)
    return Lens(tuple(size), K, dist.ravel()[:5], float(rms))


def find_board(gray: np.ndarray) -> Optional[np.ndarray]:
    """The board's inner corners (N, 2) in gray's pixels, refined; None when not seen.
    Searched at half size (quicker), refined at full size."""
    half = cv2.resize(gray, (gray.shape[1] // 2, gray.shape[0] // 2), interpolation=cv2.INTER_AREA)
    flags = cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE | cv2.CALIB_CB_FAST_CHECK
    found, corners = cv2.findChessboardCorners(half, PATTERN, flags=flags)
    if not found:
        return None
    corners = corners * 2.0
    criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_MAX_ITER, 30, 0.01)
    corners = cv2.cornerSubPix(gray, corners.astype(np.float32), (11, 11), (-1, -1), criteria)
    return corners.reshape(-1, 2)


def _screen_size() -> Tuple[int, int]:
    try:
        import ctypes
        user32 = ctypes.windll.user32
        return int(user32.GetSystemMetrics(0)), int(user32.GetSystemMetrics(1))
    except (AttributeError, OSError):
        return SCREEN


def _reader(name: str):
    return cv2.VideoCapture if name == "opencv" else open_stream


def _status(board: np.ndarray, picker: ViewPicker, line: str, flash: bool) -> np.ndarray:
    """The board with the status line in its top margin and the coverage grid at the right."""
    out = cv2.cvtColor(board, cv2.COLOR_GRAY2BGR)
    h, w = out.shape[:2]
    if flash:
        cv2.rectangle(out, (0, 0), (w - 1, h - 1), (0, 200, 0), 12)
    cv2.putText(out, line, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 200), 2, cv2.LINE_AA)
    cell = 24
    x0, y0 = w - GRID[1] * cell - 20, 15
    for r in range(GRID[0]):
        for c in range(GRID[1]):
            color = (0, 180, 0) if picker.covered[r, c] else (200, 200, 200)
            cv2.rectangle(out, (x0 + c * cell, y0 + r * cell), (x0 + (c + 1) * cell - 3, y0 + (r + 1) * cell - 3),
                          color, -1)
    return out


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Measure the car camera's lens from a chessboard on the screen.")
    ap.add_argument("--reader", choices=("driver", "opencv"), default="driver",
                    help="driver: the driver's reader (GStreamer, else FFmpeg); opencv: OpenCV's own")
    ap.add_argument("--transport", choices=("tcp", "udp"), default="tcp", help="the RTSP transport")
    ap.add_argument("--url", default=RTSP_URL)
    ap.add_argument("--out", default=str(LENS_PATH), help="where the lens is saved")
    args = ap.parse_args(argv)
    os.environ["CAR_RTSP_TRANSPORT"] = args.transport

    camera = CarCamera(args.url, open_capture=_reader(args.reader)).start()
    if not camera.wait_first(8.0):
        print(f"no video from {args.url}. Is the computer on the car's WiFi?")
        camera.close()
        return 1
    board = chessboard_image(*_screen_size())
    name = "lens calibration"
    cv2.namedWindow(name, cv2.WINDOW_NORMAL)
    cv2.setWindowProperty(name, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
    picker: Optional[ViewPicker] = None
    seen, previous, flash_until = -1, None, 0
    try:
        while True:
            f = camera.latest()
            if f is not None and f.index != seen:
                seen = f.index
                gray = cv2.cvtColor(f.image, cv2.COLOR_BGR2GRAY)
                if picker is None:
                    picker = ViewPicker((gray.shape[1], gray.shape[0]))
                corners = find_board(gray)
                still = corners is not None and previous is not None and \
                    float(np.hypot(*(corners - previous).T).mean()) < STILL_PX
                if still and picker.add(corners):
                    flash_until = seen + 5
                previous = corners
            n = len(picker.views) if picker else 0
            line = f"views {n}/{VIEWS_DONE}" + (f", ENTER to finish" if n >= VIEWS_MIN else "") + ", ESC to quit"
            if picker is not None and n >= VIEWS_DONE and not picker.corners_covered:
                line = f"views {n}: now reach the picture's corners (grey squares), ESC to quit"
            cv2.imshow(name, _status(board, picker or ViewPicker((1, 1)), line, seen < flash_until))
            key = cv2.waitKey(1) & 0xFF
            if key in (27, ord("q")):
                print("stopped: nothing saved")
                return 1
            corners = picker is not None and picker.corners_covered
            if (n >= VIEWS_DONE and corners) or (key == 13 and n >= VIEWS_MIN):
                break
    finally:
        camera.close()
        cv2.destroyAllWindows()

    lens = calibrate(picker.views, picker.size)
    print(f"{len(picker.views)} views at {picker.size[0]}x{picker.size[1]}: rms {lens.rms_px:.2f} px, "
          f"f {lens.K[0, 0]:.1f} px, centre ({lens.K[0, 2]:.0f}, {lens.K[1, 2]:.0f}), k1 {lens.dist[0]:+.3f}, "
          f"k2 {lens.dist[1]:+.3f}; covered {int(picker.covered.sum())}/{picker.covered.size} parts of the picture")
    problem = save_problem(lens, picker)
    if problem:
        print(f"not saved: {problem}, and try again.")
        return 1
    save_lens(lens, args.out)
    print(f"saved to {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
