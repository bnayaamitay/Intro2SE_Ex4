"""core/stream.py: the car's video through FFmpeg with low delay, else OpenCV."""

import shutil

import cv2
import numpy as np
import pytest

from core import stream
from core.stream import FfmpegCapture, ffmpeg_args, open_stream

needs_ffmpeg = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg is not installed")


def test_ffmpeg_args_ask_for_low_delay_and_raw_frames():
    args = ffmpeg_args("ffmpeg", "rtsp://x/live", (1280, 720))
    joined = " ".join(args)
    for part in ("-fflags nobuffer", "-flags low_delay", "-probesize 32", "-analyzeduration 0",
                 "-rtsp_transport tcp", "-i rtsp://x/live", "-f rawvideo", "-pix_fmt bgr24",
                 "scale=1280:720", "-an", "-fps_mode passthrough"):   # each frame once: no copies
        assert part in joined
    assert args[-1] == "-"


def test_ffmpeg_args_leave_out_rtsp_options_for_a_file():
    assert "-rtsp_transport" not in ffmpeg_args("ffmpeg", "clip.mp4", (64, 48))


@needs_ffmpeg
def test_ffmpeg_capture_reads_the_frames_of_a_video(tmp_path):
    path = str(tmp_path / "clip.avi")
    out = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"MJPG"), 20, (64, 48))
    for v in (40, 120, 200):
        for _ in range(3):
            out.write(np.full((48, 64, 3), v, np.uint8))
    out.release()
    cap = FfmpegCapture(path, size=(64, 48))
    assert cap.isOpened()
    frames = []
    while True:
        ok, image = cap.read()
        if not ok:
            break
        frames.append(image)
    cap.release()
    assert len(frames) in (8, 9)          # the tiny probe (low delay) may cost the first frame
    assert frames[0].shape == (48, 64, 3) and frames[0].dtype == np.uint8
    assert abs(int(frames[0].mean()) - 40) <= 6 and abs(int(frames[-1].mean()) - 200) <= 6


def test_ffmpeg_capture_without_ffmpeg_is_not_opened():
    cap = FfmpegCapture("rtsp://x/live", ffmpeg="no-such-ffmpeg-here")
    assert not cap.isOpened()
    assert cap.read() == (False, None)
    cap.release()


def test_open_stream_falls_back_to_opencv_without_ffmpeg(monkeypatch):
    opened = []
    monkeypatch.setattr(stream, "find_ffmpeg", lambda: None)
    monkeypatch.setattr(stream.cv2, "VideoCapture", lambda url, *a: opened.append(url) or "cv-capture")
    assert open_stream("rtsp://x/live") == "cv-capture"
    assert opened == ["rtsp://x/live"]


def test_open_stream_uses_ffmpeg_when_found(monkeypatch):
    monkeypatch.setattr(stream, "find_ffmpeg", lambda: "ffmpeg")
    monkeypatch.delenv("CAR_RTSP_TRANSPORT", raising=False)
    monkeypatch.setattr(stream, "FfmpegCapture", lambda url, ffmpeg, transport: ("ff", url, ffmpeg, transport))
    assert open_stream("rtsp://x/live") == ("ff", "rtsp://x/live", "ffmpeg", "tcp")


def test_ffmpeg_args_can_use_udp():
    assert "-rtsp_transport udp" in " ".join(ffmpeg_args("ffmpeg", "rtsp://x/live", (64, 48), transport="udp"))


def test_the_transport_comes_from_the_environment(monkeypatch):
    seen = []
    monkeypatch.setenv("CAR_RTSP_TRANSPORT", "udp")
    monkeypatch.setattr(stream, "find_ffmpeg", lambda: "ffmpeg")
    monkeypatch.setattr(stream, "FfmpegCapture", lambda url, ffmpeg, transport="tcp": seen.append(transport))
    open_stream("rtsp://x/live")
    assert seen == ["udp"]
