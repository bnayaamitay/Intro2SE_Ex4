"""tools/camera_latency.py: the delay from a flash on the screen to the frame that shows it."""

import pytest

from tools.camera_latency import latencies


def test_each_flash_is_matched_with_the_first_frame_that_shows_it():
    flashes = [(1.00, True), (2.00, False), (3.00, True)]          # (time, screen white)
    frames = [(0.9, 10), (1.1, 12), (1.25, 200), (1.4, 210), (2.1, 205), (2.32, 15), (3.3, 14), (3.45, 220)]
    assert latencies(flashes, frames) == pytest.approx([0.25, 0.32, 0.45])


def test_a_flash_never_seen_is_left_out():
    flashes = [(1.0, True), (2.0, False)]
    frames = [(0.5, 10), (1.2, 200), (1.5, 205), (2.5, 210)]       # the dark flash never shows
    assert latencies(flashes, frames) == pytest.approx([0.2])


def test_no_contrast_gives_nothing():
    assert latencies([(1.0, True)], [(0.5, 100), (1.5, 101)]) == []


def test_the_comparison_tries_each_reader_once():
    from tools.camera_latency import COMPARE
    labels = [label for label, _ in COMPARE]
    assert labels == ["ffmpeg tcp", "gstreamer tcp auto", "gstreamer tcp avdec", "gstreamer tcp d3d11",
                      "gstreamer udp auto"]


def test_a_gstreamer_reader_opens_gstreamer_with_its_settings(monkeypatch):
    from tools import camera_latency
    made = []
    monkeypatch.setattr(camera_latency, "GstCapture", lambda url, **kw: made.append((url, kw)) or "cap")
    assert camera_latency.reader("gstreamer", "udp", "avdec")("rtsp://x") == "cap"
    assert made == [("rtsp://x", {"transport": "udp", "decoder": "avdec"})]


def test_the_table_puts_the_fastest_first_and_marks_failures():
    from tools.camera_latency import Result, table
    text = table([Result("ffmpeg tcp", 25.0, [0.23, 0.24, 0.22]), Result("gstreamer tcp auto", 25.0, [0.18, 0.2]),
                  Result("gstreamer tcp d3d11", 0.0, [], "no video")])
    lines = text.splitlines()
    assert "gstreamer tcp auto" in lines[1] and "190 ms" in lines[1]
    assert "ffmpeg tcp" in lines[2] and "230 ms" in lines[2]
    assert "gstreamer tcp d3d11" in lines[3] and "no video" in lines[3]
