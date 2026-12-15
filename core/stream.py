"""
The car's video stream with as little delay as we can get.

OpenCV's own reader buffers the RTSP stream and decodes in our process, where the driver and
the drawing compete with it: when the main loop slows down, frames wait in its buffer and the
picture falls behind. FFmpeg run as its own process, told not to buffer (nobuffer, low_delay,
a tiny probe), decodes on its own and writes raw frames to a pipe; our reader thread only
copies bytes (no Python work while it waits) and keeps the newest frame.

open_stream(url) gives an FFmpeg reader when ffmpeg is installed (or named in the CAR_FFMPEG
environment variable), else OpenCV's. Both have isOpened(), read() and release().
CAR_RTSP_TRANSPORT=udp asks for UDP (default tcp). Measured on the car (tools/camera_latency.py,
2026-12-15): OpenCV 777 ms median delay, FFmpeg over TCP 233 ms, both 25 frames per second;
FFmpeg over UDP lost packets on the WiFi: 9.9 frames per second, 409 ms median (7-709 ms).
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from typing import List, Optional, Tuple

import cv2
import numpy as np

STREAM_SIZE = (1280, 720)       # the car's live stream (core/car_specs.py)


def find_ffmpeg() -> Optional[str]:
    return os.environ.get("CAR_FFMPEG") or shutil.which("ffmpeg")


def ffmpeg_args(ffmpeg: str, url: str, size: Tuple[int, int] = STREAM_SIZE, transport: str = "tcp") -> List[str]:
    """The FFmpeg command: low delay in, raw BGR frames of size (w, h) out on stdout."""
    w, h = size
    args = [ffmpeg, "-hide_banner", "-loglevel", "error", "-nostdin",
            "-fflags", "nobuffer", "-flags", "low_delay", "-probesize", "32", "-analyzeduration", "0"]
    if url.startswith("rtsp://"):
        args += ["-rtsp_transport", transport]   # tcp: no lost packets, no smeared frames
    args += ["-i", url, "-an", "-vf", f"scale={w}:{h}",
             "-fps_mode", "passthrough",          # each frame once: a fixed output rate would add copies
             "-f", "rawvideo", "-pix_fmt", "bgr24", "-"]
    return args


class FfmpegCapture:
    """Frames from an FFmpeg process, with the same calls as cv2.VideoCapture."""

    def __init__(self, url: str, ffmpeg: Optional[str] = None, size: Tuple[int, int] = STREAM_SIZE,
                 transport: str = "tcp"):
        self._shape = (size[1], size[0], 3)
        self._nbytes = size[0] * size[1] * 3
        self._proc: Optional[subprocess.Popen] = None
        flags = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
        try:
            self._proc = subprocess.Popen(ffmpeg_args(ffmpeg or "ffmpeg", url, size, transport), stdin=subprocess.DEVNULL,
                                          stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, bufsize=0,
                                          creationflags=flags)
        except OSError:
            self._proc = None

    def isOpened(self) -> bool:
        return self._proc is not None and self._proc.poll() is None

    def read(self):
        if self._proc is None or self._proc.stdout is None:
            return False, None
        buf = bytearray(self._nbytes)
        view, got = memoryview(buf), 0
        while got < self._nbytes:
            n = self._proc.stdout.readinto(view[got:])
            if not n:
                return False, None          # the stream ended or FFmpeg stopped
            got += n
        return True, np.frombuffer(buf, np.uint8).reshape(self._shape)

    def release(self) -> None:
        if self._proc is None:
            return
        try:
            self._proc.kill()
            self._proc.wait(timeout=2.0)
        except (OSError, subprocess.TimeoutExpired):
            pass
        if self._proc.stdout is not None:
            self._proc.stdout.close()
        self._proc = None


def open_stream(url: str):
    """The low-delay FFmpeg reader when FFmpeg is installed, else OpenCV's reader."""
    ffmpeg = find_ffmpeg()
    if ffmpeg is not None:
        return FfmpegCapture(url, ffmpeg, transport=os.environ.get("CAR_RTSP_TRANSPORT", "tcp"))
    return cv2.VideoCapture(url)
