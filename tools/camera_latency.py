"""
How late the car's video is: from a flash on this screen to the frame that shows it.

    python -m tools.camera_latency                     # FFmpeg when installed (the default reader)
    python -m tools.camera_latency --reader opencv     # OpenCV's reader, to compare
    python -m tools.camera_latency --transport udp     # FFmpeg over UDP
    python -m tools.camera_latency --reader gstreamer --decoder avdec   # GStreamer (auto, avdec, d3d11)
    python -m tools.camera_latency --compare           # each of COMPARE in turn, then a table

Only reads the camera stream: it sends nothing to the car. The computer must be on the car's
WiFi. Put the car so its camera sees the left half of the window: that half turns white and
black once a second. For each flash the tool finds the first frame whose brightness crossed
the middle between dark and white, and the time it arrived. Prints the frames per second and
the delay (median and range). The screen itself adds a little (about one refresh, 10-20 ms).
Keys: ESC or Q ends early.
"""

from __future__ import annotations

import argparse
import sys
import time
from dataclasses import dataclass
from typing import Callable, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from core.car_link import RTSP_URL, CarCamera
from core.stream import FfmpegCapture, GstCapture, find_ffmpeg, find_gstreamer, gst_args

FLASH_S = 1.0
MAX_CAMERA_FPS = 40.0       # the car sends about 20-25 frames per second
MIN_CONTRAST = 40.0         # the camera must see at least this much between dark and white
WINDOW = (1280, 720)
PAUSE_S = 2.0               # between readers in --compare: the camera lets the last one go
# (label, (reader, transport, decoder)), in the order --compare measures them
COMPARE = [("ffmpeg tcp", ("ffmpeg", "tcp", "auto")),
           ("gstreamer tcp auto", ("gstreamer", "tcp", "auto")),
           ("gstreamer tcp avdec", ("gstreamer", "tcp", "avdec")),
           ("gstreamer tcp d3d11", ("gstreamer", "tcp", "d3d11")),
           ("gstreamer udp auto", ("gstreamer", "udp", "auto"))]


@dataclass
class Result:
    label: str
    fps: float
    delays: List[float]             # seconds, one per flash seen
    problem: Optional[str] = None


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


def reader(name: str, transport: str = "tcp", decoder: str = "auto") -> Callable:
    """What opens the stream for this reader: url -> a capture."""
    if name == "opencv":
        return cv2.VideoCapture
    if name == "gstreamer":
        return lambda url: GstCapture(url, transport=transport, decoder=decoder)
    return lambda url: FfmpegCapture(url, find_ffmpeg() or "ffmpeg", transport=transport)


def measure(open_capture: Callable, url: str, seconds: float, label: str) -> Result:
    """Flash the left half of a window for `seconds` and time the camera's frames."""
    camera = CarCamera(url, open_capture=open_capture).start()
    if not camera.wait_first(8.0):
        camera.close()
        return Result(label, 0.0, [], "no video")
    flashes: List[Tuple[float, bool]] = []
    frames: List[Tuple[float, float]] = []
    seen, white = -1, False
    start = time.monotonic()
    next_flash = start + FLASH_S
    w, h = WINDOW
    try:
        while time.monotonic() - start < seconds:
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
            cv2.putText(panel, label, (w // 2 + 10, h // 2 + 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 200, 255), 2)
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
    delays = latencies(flashes[1:], frames)
    problem = None
    if not delays:
        problem = "no flash seen: is the camera looking at the left half of the window?"
    elif fps > MAX_CAMERA_FPS:
        problem = f"more than the camera sends ({MAX_CAMERA_FPS:.0f} per second): the reader repeats frames"
    return Result(label, fps, delays, problem)


def line(r: Result) -> str:
    if not r.delays:
        return f"{r.label:22s}  {r.problem}"
    ms = np.array(r.delays) * 1000
    text = (f"{r.label:22s}  {np.median(ms):4.0f} ms  (from {ms.min():.0f} to {ms.max():.0f} ms, "
            f"{len(ms)} flashes)  {r.fps:4.1f} frames per second")
    return text + (f"  ! {r.problem}" if r.problem else "")


def table(results: Sequence[Result]) -> str:
    """The readers by median delay, the fastest first; those that failed last."""
    ok = sorted((r for r in results if r.delays), key=lambda r: float(np.median(r.delays)))
    return "\n".join(["reader                  median delay"] + [line(r) for r in ok]
                     + [line(r) for r in results if not r.delays])


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="The car's video delay, from a flash on the screen.")
    ap.add_argument("--reader", choices=("ffmpeg", "gstreamer", "opencv"), default="ffmpeg")
    ap.add_argument("--transport", choices=("tcp", "udp"), default="tcp", help="RTSP transport (FFmpeg, GStreamer)")
    ap.add_argument("--decoder", choices=("auto", "avdec", "d3d11"), default="auto", help="GStreamer's decoder")
    ap.add_argument("--compare", action="store_true", help="measure each reader of COMPARE in turn")
    ap.add_argument("--seconds", type=float, default=15.0, help="per reader")
    ap.add_argument("--url", default=RTSP_URL)
    args = ap.parse_args(argv)

    if args.compare:
        runs = COMPARE
    else:
        label = args.reader if args.reader == "opencv" else f"{args.reader} {args.transport}"
        label += f" {args.decoder}" if args.reader == "gstreamer" else ""
        runs = [(label, (args.reader, args.transport, args.decoder))]
    results = []
    for k, (label, (name, transport, decoder)) in enumerate(runs):
        if k:
            time.sleep(PAUSE_S)
        print(f"measuring {label} ({args.seconds:.0f} s)...", flush=True)
        r = measure(reader(name, transport, decoder), args.url, args.seconds, label)
        print("  " + line(r), flush=True)
        if r.problem == "no video" and name == "gstreamer":
            print("  to see why, run: " + " ".join(f'"{a}"' if " " in a else a for a in
                                                  gst_args(find_gstreamer() or "gst-launch-1.0", args.url,
                                                           transport=transport, decoder=decoder))
                  .replace("fdsink fd=1 sync=false", "fakesink").replace(" -q ", " -v "))
        results.append(r)
    if len(results) > 1:
        print()
        print(table(results))
    if all(r.problem == "no video" for r in results):
        print(f"no video from {args.url}. Is the computer on the car's WiFi?")
        return 1
    return 0 if any(r.delays for r in results) else 1


if __name__ == "__main__":
    sys.exit(main())
