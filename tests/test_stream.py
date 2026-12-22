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


@pytest.fixture
def no_reader_choice(monkeypatch):
    monkeypatch.delenv("CAR_READER", raising=False)
    monkeypatch.delenv("CAR_RTSP_TRANSPORT", raising=False)


def test_open_stream_falls_back_to_opencv_without_ffmpeg(monkeypatch, no_reader_choice):
    opened = []
    monkeypatch.setattr(stream, "find_gstreamer", lambda: None)
    monkeypatch.setattr(stream, "find_ffmpeg", lambda: None)
    monkeypatch.setattr(stream.cv2, "VideoCapture", lambda url, *a: opened.append(url) or "cv-capture")
    assert open_stream("rtsp://x/live") == "cv-capture"
    assert opened == ["rtsp://x/live"]


def test_open_stream_uses_ffmpeg_without_gstreamer(monkeypatch, no_reader_choice):
    monkeypatch.setattr(stream, "find_gstreamer", lambda: None)
    monkeypatch.setattr(stream, "find_ffmpeg", lambda: "ffmpeg")
    monkeypatch.setattr(stream, "FfmpegCapture", lambda url, ffmpeg, transport: ("ff", url, ffmpeg, transport))
    assert open_stream("rtsp://x/live") == ("ff", "rtsp://x/live", "ffmpeg", "tcp")


def test_ffmpeg_args_can_use_udp():
    assert "-rtsp_transport udp" in " ".join(ffmpeg_args("ffmpeg", "rtsp://x/live", (64, 48), transport="udp"))


def test_the_transport_comes_from_the_environment(monkeypatch, no_reader_choice):
    seen = []
    monkeypatch.setenv("CAR_RTSP_TRANSPORT", "udp")
    monkeypatch.setattr(stream, "find_gstreamer", lambda: None)
    monkeypatch.setattr(stream, "find_ffmpeg", lambda: "ffmpeg")
    monkeypatch.setattr(stream, "FfmpegCapture", lambda url, ffmpeg, transport="tcp": seen.append(transport))
    open_stream("rtsp://x/live")
    assert seen == ["udp"]



def test_open_stream_prefers_gstreamer_decoding_on_the_cpu_over_tcp(monkeypatch, no_reader_choice):
    # measured on the car (tools/camera_latency.py --compare, 2026-12-16): GStreamer with
    # avdec_h264 over TCP 102-109 ms, FFmpeg 222 ms
    monkeypatch.setattr(stream, "find_gstreamer", lambda: "gst")
    monkeypatch.setattr(stream, "find_ffmpeg", lambda: "ffmpeg")
    monkeypatch.setattr(stream, "GstCapture", lambda url, gst, transport, decoder: ("gst", url, gst, transport, decoder))
    assert open_stream("rtsp://x/live") == ("gst", "rtsp://x/live", "gst", "tcp", "avdec")


@pytest.mark.parametrize("name, expected", [("ffmpeg", "ff"), ("opencv", "cv"), ("gstreamer", "gst")])
def test_car_reader_picks_the_reader(monkeypatch, no_reader_choice, name, expected):
    monkeypatch.setenv("CAR_READER", name)
    monkeypatch.setattr(stream, "find_gstreamer", lambda: "gst")
    monkeypatch.setattr(stream, "find_ffmpeg", lambda: "ffmpeg")
    monkeypatch.setattr(stream, "GstCapture", lambda url, *a, **k: "gst")
    monkeypatch.setattr(stream, "FfmpegCapture", lambda url, *a, **k: "ff")
    monkeypatch.setattr(stream.cv2, "VideoCapture", lambda url, *a: "cv")
    assert open_stream("rtsp://x/live") == expected


def test_an_unknown_car_reader_is_refused_by_name(monkeypatch, no_reader_choice):
    monkeypatch.setenv("CAR_READER", "vlc")
    with pytest.raises(ValueError, match="vlc"):
        open_stream("rtsp://x/live")

# --- GStreamer --------------------------------------------------------------------------------

from core.stream import GstCapture, find_gstreamer, gst_args

needs_gst = pytest.mark.skipif(find_gstreamer() is None, reason="GStreamer is not installed")


def test_gst_args_ask_for_no_buffer_and_raw_bgr_frames():
    joined = " ".join(gst_args("gst-launch-1.0", "rtsp://x/live", (1280, 720)))
    for part in ("-q", "rtspsrc location=rtsp://x/live", "latency=0", "drop-on-latency=true", "protocols=tcp",
                 "video/x-raw,format=BGR,width=1280,height=720", "fdsink fd=1 sync=false"):
        assert part in joined


@pytest.mark.parametrize("decoder, part", [("auto", "decodebin"),
                                           ("avdec", "rtph264depay ! h264parse ! avdec_h264 max-threads=1"),
                                           ("d3d11", "rtph264depay ! h264parse ! d3d11h264dec ! d3d11download")])
def test_gst_args_use_the_decoder_asked_for(decoder, part):
    assert part in " ".join(gst_args("gst", "rtsp://x/live", (64, 48), decoder=decoder))


def test_gst_args_over_udp_and_for_a_file():
    assert "protocols=udp" in " ".join(gst_args("gst", "rtsp://x/live", (64, 48), transport="udp"))
    joined = " ".join(gst_args("gst", "clip.avi", (64, 48)))
    assert "filesrc location=clip.avi ! decodebin" in joined and "rtspsrc" not in joined


def test_find_gstreamer_takes_the_named_one_then_the_installers(monkeypatch, tmp_path):
    monkeypatch.setenv("CAR_GSTREAMER", "C:/my/gst-launch-1.0.exe")
    assert find_gstreamer() == "C:/my/gst-launch-1.0.exe"
    monkeypatch.delenv("CAR_GSTREAMER")
    exe = tmp_path / "bin" / "gst-launch-1.0.exe"
    exe.parent.mkdir()
    exe.write_bytes(b"")
    monkeypatch.setenv("GSTREAMER_1_0_ROOT_MSVC_X86_64", str(tmp_path))
    assert find_gstreamer() == str(exe)       # before any other on the PATH (MSYS2's has no RTSP)


@needs_gst
def test_gst_capture_reads_the_frames_of_a_video(tmp_path):
    path = str(tmp_path / "clip.avi")
    out = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"MJPG"), 20, (64, 48))
    for v in (10, 13, 200):                   # \n and \r bytes come through the pipe unchanged
        for _ in range(3):
            out.write(np.full((48, 64, 3), v, np.uint8))
    out.release()
    cap = GstCapture(path, size=(64, 48))
    assert cap.isOpened()
    frames = []
    while True:
        ok, image = cap.read()
        if not ok:
            break
        frames.append(image)
    cap.release()
    assert len(frames) == 9
    assert [int(f.mean()) for f in frames[::3]] == [10, 13, 200]


def test_gst_capture_without_gstreamer_is_not_opened():
    cap = GstCapture("rtsp://x/live", gst="no-such-gst-here")
    assert not cap.isOpened() and cap.read() == (False, None)
    cap.release()
