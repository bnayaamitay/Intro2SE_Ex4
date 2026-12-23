"""
The connection to the real car: commands out over UDP, camera frames in over RTSP.

CarLink sends the current command about 20 times per second on its own thread, a new
command at once, and sends stop when the program has not set a command for a moment (watchdog),
so a frozen or crashed program does not leave the car driving. Nothing is sent
before start().

CarCamera reads the stream on its own thread and keeps only the newest frame:
frames that waited in a buffer are old, and the driver must see the road as it
is now. It reads through GStreamer or FFmpeg with low delay, whichever is installed
(core/stream.py), else through OpenCV. A stream that fails is opened again.
"""

from __future__ import annotations

import socket
import threading
import time
from dataclasses import dataclass
from typing import Callable, Optional, Tuple

import numpy as np

from core.controls import Command, build_packet
from core.stream import open_stream

CAR_IP = "172.16.11.1"
CONTROL_PORT = 23458
RTSP_URL = "rtsp://172.16.11.1/live/ch00_1"
STOP_REPEATS = 5        # stop is sent this many times in a row: a UDP packet can get lost


class CarLink:
    """Sends the current command to the car, rate_hz times per second."""

    def __init__(self, sock=None, address: Tuple[str, int] = (CAR_IP, CONTROL_PORT), rate_hz: float = 20.0,
                 watchdog_s: float = 0.3, clock: Callable[[], float] = time.monotonic):
        self._sock = sock if sock is not None else socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._address = address
        self._period = 1.0 / rate_hz
        self._watchdog_s = watchdog_s
        self._clock = clock
        self._lock = threading.Lock()
        self._command = Command.stop()
        self._set_at: Optional[float] = None
        self._thread: Optional[threading.Thread] = None
        self._new = threading.Event()       # a new command is set: send it now
        self.closed = False

    def start(self) -> "CarLink":
        self._thread = threading.Thread(target=self._run, name="car-link", daemon=True)
        self._thread.start()
        return self

    def send(self, cmd: Command) -> None:
        """The command to send from now on (call it every frame: it also feeds the watchdog).
        A command other than the last leaves at once: waiting for the next packet of the 20 a
        second cost 0-50 ms (about 20 on the median, measured to a fake socket, 2026-12-23)."""
        with self._lock:
            new = cmd != self._command
            self._command, self._set_at = cmd, self._clock()
        if new:
            self._new.set()

    def pump(self) -> Command:
        """Send one packet now: the set command, or stop if it is too old."""
        with self._lock:
            fresh = self._set_at is not None and self._clock() - self._set_at <= self._watchdog_s
            cmd = self._command if fresh else Command.stop()
            self._sendto(build_packet(cmd))
        return cmd

    def stop(self) -> None:
        """Stop now: the set command becomes stop, sent several times."""
        with self._lock:
            self._command, self._set_at = Command.stop(), self._clock()
            for _ in range(STOP_REPEATS):
                self._sendto(build_packet(Command.stop()))

    def _sendto(self, packet: bytes) -> None:
        try:
            self._sock.sendto(packet, self._address)
        except OSError:
            pass            # e.g. the car's WiFi is out of reach: keep sending, it may come back

    def close(self) -> None:
        """Stop the car and end the thread (safe to call more than once)."""
        if self.closed:
            return
        # The thread sees closed at its next packet. No wake-up here: a Ctrl+C inside send() can
        # leave the Event locked, and the stop below must go out all the same.
        self.closed = True
        if self._thread is not None:
            self._thread.join(timeout=1.0)
        self.stop()
        self._sock.close()

    def _run(self) -> None:
        while not self.closed:
            self._new.clear()               # before pump: a command set from here on wakes the wait
            self.pump()
            self._new.wait(self._period)


@dataclass(frozen=True)
class Frame:
    index: int          # frames read since start()
    t: float            # clock() when it was read
    image: np.ndarray


class CarCamera:
    """The newest frame of the car's video stream."""

    def __init__(self, url: str = RTSP_URL, open_capture: Callable = open_stream, reopen_s: float = 1.0,
                 clock: Callable[[], float] = time.monotonic):
        self._url = url
        self._open = open_capture
        self._reopen_s = reopen_s
        self._clock = clock
        self._lock = threading.Condition()  # notified on each new frame
        self._latest: Optional[Frame] = None
        self._count = 0
        self._first = threading.Event()
        self._closed = threading.Event()
        self._thread: Optional[threading.Thread] = None

    def start(self) -> "CarCamera":
        self._thread = threading.Thread(target=self._run, name="car-camera", daemon=True)
        self._thread.start()
        return self

    def latest(self) -> Optional[Frame]:
        with self._lock:
            return self._latest

    def wait_newer(self, index: Optional[int], timeout_s: float) -> bool:
        """Wait (at most timeout_s) for a frame other than the one of this index (None: any
        frame); True when there is one."""
        with self._lock:
            return self._lock.wait_for(
                lambda: self._latest is not None and self._latest.index != index, timeout_s)

    def wait_first(self, timeout_s: float) -> bool:
        """True once a first frame has arrived (waits at most timeout_s)."""
        return self._first.wait(timeout_s)

    def close(self) -> None:
        self._closed.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)

    def _run(self) -> None:
        while not self._closed.is_set():
            cap = None
            try:
                cap = self._open(self._url)
                if cap.isOpened():
                    self._read_all(cap)
            except Exception:                           # noqa: BLE001  a broken stream: open it again
                pass
            finally:
                if cap is not None:
                    cap.release()
            self._closed.wait(self._reopen_s)

    def _read_all(self, cap) -> None:
        while not self._closed.is_set():
            ok, image = cap.read()
            if not ok:
                return
            with self._lock:
                self._latest = Frame(self._count, self._clock(), image)
                self._count += 1
                self._lock.notify_all()
            self._first.set()
