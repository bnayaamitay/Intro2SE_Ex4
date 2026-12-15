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
