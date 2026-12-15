"""
How late the car's video is: from a flash on this screen to the frame that shows it.

    python -m tools.camera_latency                     # FFmpeg when installed (the default reader)
    python -m tools.camera_latency --reader opencv     # OpenCV's reader, to compare
    python -m tools.camera_latency --transport udp     # FFmpeg over UDP

Only reads the camera stream: it sends nothing to the car. The computer must be on the car's
WiFi. Put the car so its camera sees the left half of the window: that half turns white and
black once a second. For each flash the tool finds the first frame whose brightness crossed
the middle between dark and white, and the time it arrived. Prints the frames per second and
the delay (median and range). The screen itself adds a little (about one refresh, 10-20 ms).
Keys: ESC or Q ends early.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np

from core.car_link import RTSP_URL, CarCamera
from core.stream import open_stream

FLASH_S = 1.0
MAX_CAMERA_FPS = 40.0       # the car sends about 20-25 frames per second
MIN_CONTRAST = 40.0         # the camera must see at least this much between dark and white
WINDOW = (1280, 720)


def latencies(flashes: Sequence[Tuple[float, bool]], frames: Sequence[Tuple[float, float]]) -> List[float]:
    """For each flash (time, white), the time until the first later frame (time, brightness)
    on the flash's side of the middle brightness; flashes never seen are left out."""
    if not frames:
        return []
    levels = np.array([b for _, b in frames], float)
    lo, hi = np.percentile(levels, 5), np.percentile(levels, 95)
    if hi - lo < MIN_CONTRAST:
        return []
    mid = (lo + hi) / 2
    out = []
    for k, (t0, white) in enumerate(flashes):
        t_end = flashes[k + 1][0] if k + 1 < len(flashes) else float("inf")
        for t, b in frames:
            if t0 < t < t_end and (b > mid) == white:
                out.append(t - t0)
                break
    return out


def _reader(name: str):
    if name == "opencv":
        return cv2.VideoCapture
    return open_stream


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="The car's video delay, from a flash on the screen.")
    ap.add_argument("--reader", choices=("ffmpeg", "opencv"), default="ffmpeg")
    ap.add_argument("--transport", choices=("tcp", "udp"), default="tcp", help="FFmpeg's RTSP transport")
    ap.add_argument("--seconds", type=float, default=15.0)
    ap.add_argument("--url", default=RTSP_URL)
    args = ap.parse_args(argv)
    os.environ["CAR_RTSP_TRANSPORT"] = args.transport

    camera = CarCamera(args.url, open_capture=_reader(args.reader)).start()
    if not camera.wait_first(8.0):
        print(f"no video from {args.url}. Is the computer on the car's WiFi?")
        camera.close()
        return 1
    flashes: List[Tuple[float, bool]] = []
    frames: List[Tuple[float, float]] = []
    seen, white = -1, False
    start = time.monotonic()
    next_flash = start + FLASH_S
    w, h = WINDOW
    try:
        while time.monotonic() - start < args.seconds:
            now = time.monotonic()
            if now >= next_flash:
                white = not white
                next_flash += FLASH_S
            panel = np.zeros((h, w, 3), np.uint8)
            panel[:, : w // 2] = 255 if white else 0
            f = camera.latest()
            if f is not None:
                small = cv2.resize(f.image, (w // 2, h // 2))
                panel[: h // 2, w // 2:] = small
                if f.index != seen:
                    seen = f.index
                    fh, fw = f.image.shape[:2]
                    frames.append((f.t, float(f.image[fh // 4: 3 * fh // 4, fw // 4: 3 * fw // 4].mean())))
            cv2.imshow("camera latency", panel)
            key = cv2.waitKey(1) & 0xFF
            if not flashes or flashes[-1][1] != white:
                flashes.append((time.monotonic(), white))      # after imshow: the flash is on the screen
            if key in (27, ord("q")):
                break
    finally:
        camera.close()
        cv2.destroyAllWindows()

    span = frames[-1][0] - frames[0][0] if len(frames) > 1 else 0.0
    fps = len(frames) / span if span else 0.0
    print(f"reader: {args.reader}{' (' + args.transport + ')' if args.reader == 'ffmpeg' else ''}; frames: {len(frames)}, {fps:.1f} per second")
    if fps > MAX_CAMERA_FPS:
        print(f"  more than the camera sends ({MAX_CAMERA_FPS:.0f}): the reader repeats frames")
    lat = latencies(flashes[1:], frames)
    if not lat:
        print("no flash seen: is the camera looking at the left half of the window?")
        return 1
    ms = np.array(lat) * 1000
    print(f"delay: median {np.median(ms):.0f} ms (from {ms.min():.0f} to {ms.max():.0f} ms, {len(ms)} flashes)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
