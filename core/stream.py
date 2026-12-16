"""
The car's video stream with as little delay as we can get.

OpenCV's own reader buffers the RTSP stream and decodes in our process, where the driver and
the drawing compete with it: when the main loop slows down, frames wait in its buffer and the
picture falls behind. FFmpeg run as its own process, told not to buffer (nobuffer, low_delay,
a tiny probe), decodes on its own and writes raw frames to a pipe; our reader thread only
copies bytes (no Python work while it waits) and keeps the newest frame.

GstCapture reads the same way through GStreamer (gst-launch-1.0, no jitter buffer:
latency=0), and is faster still.

open_stream(url) gives the GStreamer reader (H.264 decoded on the CPU, over TCP) when
GStreamer is installed (or named in CAR_GSTREAMER), else FFmpeg's (or CAR_FFMPEG), else
OpenCV's. All have isOpened(), read() and release(). CAR_READER=gstreamer|ffmpeg|opencv picks
one; CAR_RTSP_TRANSPORT=udp asks for UDP (default tcp).

Measured on the car (tools/camera_latency.py, median delay from the camera to the driver,
25 frames per second unless said):
- 2026-12-15: OpenCV 777 ms; FFmpeg over TCP 233 ms; FFmpeg over UDP lost packets on the
  WiFi: 9.9 frames per second, 409 ms (7-709 ms).
- 2026-12-16, --compare twice: FFmpeg over TCP 222 ms both times; GStreamer over TCP with
  avdec_h264 109 and 102 ms (98-142), with the GPU decoder (d3d11) 115 and 136 ms, with
  decodebin 125 and 124 ms; GStreamer over UDP 114 and 131 ms, with spikes to 202 ms.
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


GST_DECODERS = {
    "auto": ["decodebin"],                                              # whatever the stream needs
    "avdec": ["rtph264depay", "!", "h264parse", "!", "avdec_h264", "max-threads=1"],   # H.264 on the CPU, no frame threads
    "d3d11": ["rtph264depay", "!", "h264parse", "!", "d3d11h264dec", "!", "d3d11download"],  # H.264 on the GPU
}


def find_gstreamer() -> Optional[str]:
    """gst-launch-1.0: CAR_GSTREAMER, else the official installer's (its RTSP and decoders; the
    MSYS2 one on the PATH may have neither), else any on the PATH."""
    named = os.environ.get("CAR_GSTREAMER")
    if named:
        return named
    root = os.environ.get("GSTREAMER_1_0_ROOT_MSVC_X86_64")
    if root:
        exe = os.path.join(root, "bin", "gst-launch-1.0.exe")
        if os.path.exists(exe):
            return exe
    return shutil.which("gst-launch-1.0")


def gst_args(gst: str, url: str, size: Tuple[int, int] = STREAM_SIZE, transport: str = "tcp",
             decoder: str = "auto") -> List[str]:
    """The gst-launch command: the stream with no jitter buffer, raw BGR frames of size (w, h)
    out on stdout. A file (for tests) is decoded by decodebin."""
    w, h = size
    if url.startswith("rtsp://"):
        src = ["rtspsrc", f"location={url}", "latency=0", "drop-on-latency=true", f"protocols={transport}",
               "!"] + GST_DECODERS[decoder]
    else:
        src = ["filesrc", f"location={url.replace(chr(92), '/')}", "!", "decodebin"]   # gst-launch reads \\ as an escape
    return [gst, "-q"] + src + ["!", "videoconvert", "!", "videoscale", "!",
                                f"video/x-raw,format=BGR,width={w},height={h}", "!", "fdsink", "fd=1", "sync=false"]


class PipeCapture:
    """Raw BGR frames of size (w, h) from a process's stdout, with the same calls as
    cv2.VideoCapture."""

    def __init__(self, args: List[str], size: Tuple[int, int]):
        self._shape = (size[1], size[0], 3)
        self._nbytes = size[0] * size[1] * 3
        self._proc: Optional[subprocess.Popen] = None
        flags = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
        try:
            self._proc = subprocess.Popen(args, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                          stderr=subprocess.DEVNULL, bufsize=0, creationflags=flags)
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


class FfmpegCapture(PipeCapture):
    """Frames from an FFmpeg process."""

    def __init__(self, url: str, ffmpeg: Optional[str] = None, size: Tuple[int, int] = STREAM_SIZE,
                 transport: str = "tcp"):
        super().__init__(ffmpeg_args(ffmpeg or "ffmpeg", url, size, transport), size)


class GstCapture(PipeCapture):
    """Frames from a GStreamer process."""

    def __init__(self, url: str, gst: Optional[str] = None, size: Tuple[int, int] = STREAM_SIZE,
                 transport: str = "tcp", decoder: str = "auto"):
        super().__init__(gst_args(gst or find_gstreamer() or "gst-launch-1.0", url, size, transport, decoder), size)


READERS = ("gstreamer", "ffmpeg", "opencv")


def open_stream(url: str):
    """The fastest reader installed: GStreamer, else FFmpeg, else OpenCV (CAR_READER picks one;
    a reader that is not installed falls to the next)."""
    reader = os.environ.get("CAR_READER", "gstreamer").strip().lower()
    if reader not in READERS:
        raise ValueError(f"CAR_READER={reader!r}: use one of {', '.join(READERS)}")
    transport = os.environ.get("CAR_RTSP_TRANSPORT", "tcp")
    order = READERS[READERS.index(reader):]
    gst = find_gstreamer() if "gstreamer" in order else None
    if gst is not None:
        return GstCapture(url, gst, transport=transport, decoder="avdec")
    ffmpeg = find_ffmpeg() if "ffmpeg" in order else None
    if ffmpeg is not None:
        return FfmpegCapture(url, ffmpeg, transport=transport)
    return cv2.VideoCapture(url)
