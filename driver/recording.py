"""
Saving a run to files: the overlay video, the CSV log and (optionally) the
original video. Used by the runners (drive.py and the simulator); the Driver
itself still knows nothing about files.

    with Recorder("output", "race", fps=25, frame_size=(640, 360), original=True) as rec:
        shown = rec.write(frame, result, t, index)

BackgroundRecorder saves on its own thread, for a car that must not wait for the files.
"""

from __future__ import annotations

import csv
import queue
import threading
from pathlib import Path
from typing import List, Optional, Tuple, Union

import cv2
import numpy as np

from core.controls import CSV_COLUMNS, Command, csv_row
from driver.driver import DriveResult
from driver.overlay import draw


def read_commands(path: Union[str, Path]) -> List[Command]:
    """The commands of a recorded run's CSV, one per frame, in frame order."""
    with open(path, newline="", encoding="utf-8") as f:
        return [Command(float(row["wheel"]), float(row["speed"])) for row in csv.DictReader(f)]


def _writer(path: Path, fps: float, size: Tuple[int, int]) -> cv2.VideoWriter:
    return cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)


class Recorder:
    def __init__(self, out_dir: Union[str, Path], stem: str, fps: float,
                 frame_size: Tuple[int, int], original: bool = False):
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        self.overlay = _writer(out / f"{stem}_overlay.mp4", fps, frame_size)
        self.original = _writer(out / f"{stem}_original.mp4", fps, frame_size) if original else None
        self.csv_file = open(out / f"{stem}.csv", "w", newline="", encoding="utf-8")
        self.csv = csv.DictWriter(self.csv_file, fieldnames=CSV_COLUMNS)
        self.csv.writeheader()

    def write(self, frame: np.ndarray, result: DriveResult, t: float, index: int) -> np.ndarray:
        """Save one frame (original, overlay) and its CSV row; returns the overlay frame."""
        if self.original is not None:
            self.original.write(frame)
        shown = draw(frame, result)
        self.overlay.write(shown)
        self.csv.writerow(csv_row(t, index, result.command, result.center_offset))
        return shown

    def close(self) -> None:
        self.overlay.release()
        if self.original is not None:
            self.original.release()
        self.csv_file.close()

    def __enter__(self) -> "Recorder":
        return self

    def __exit__(self, *exc) -> None:
        self.close()


class BackgroundRecorder:
    """A Recorder that saves on its own thread, so driving does not wait for the two videos
    (about 12 ms a frame at 1280x720, 2026-12-23). The frame and the result must not be changed
    after write(). At most max_waiting frames wait (a frame is 2.8 MB); past that write() waits
    too, so none is lost. A failure ends the saving, not the driving: close() raises it."""

    def __init__(self, recorder: Recorder, max_waiting: int = 60):
        self._recorder = recorder
        self._waiting: queue.Queue = queue.Queue(max_waiting)
        self.error: Optional[Exception] = None      # why the saving ended early, if it did
        self._closed = False
        self._thread = threading.Thread(target=self._run, name="recorder", daemon=True)
        self._thread.start()

    def write(self, frame: np.ndarray, result: DriveResult, t: float, index: int) -> None:
        self._waiting.put((frame, result, t, index))

    def close(self) -> None:
        """Save the frames that wait, then close the files (safe to call more than once)."""
        if self._closed:
            return
        self._closed = True
        self._waiting.put(None)
        self._thread.join()
        self._recorder.close()
        if self.error is not None:
            raise self.error

    def _run(self) -> None:
        while (item := self._waiting.get()) is not None:
            if self.error is not None:
                continue                    # keep taking them, or write() would wait forever
            try:
                self._recorder.write(*item)
            except Exception as exc:        # noqa: BLE001  whatever it was: close() raises it
                self.error = exc
                print(f"The recording stopped: {exc}")

    def __enter__(self) -> "BackgroundRecorder":
        return self

    def __exit__(self, *exc) -> None:
        self.close()
