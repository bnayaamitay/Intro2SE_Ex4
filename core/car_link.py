"""
The connection to the real car: commands out over UDP, camera frames in over RTSP.

CarLink sends the current command about 20 times per second on its own thread,
and sends stop when the program has not set a command for a moment (watchdog),
so a frozen or crashed program does not leave the car driving. Nothing is sent
before start().
"""

from __future__ import annotations

import socket
import threading
import time
from typing import Callable, Optional, Tuple

from core.controls import Command, build_packet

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
        self.closed = False

    def start(self) -> "CarLink":
        self._thread = threading.Thread(target=self._run, name="car-link", daemon=True)
        self._thread.start()
        return self

    def send(self, cmd: Command) -> None:
        """The command to send from now on (call it every frame: it also feeds the watchdog)."""
        with self._lock:
            self._command, self._set_at = cmd, self._clock()

    def pump(self) -> Command:
        """Send one packet now: the set command, or stop if it is too old."""
        with self._lock:
            fresh = self._set_at is not None and self._clock() - self._set_at <= self._watchdog_s
            cmd = self._command if fresh else Command.stop()
            self._sock.sendto(build_packet(cmd), self._address)
        return cmd

    def stop(self) -> None:
        """Stop now: the set command becomes stop, sent several times."""
        with self._lock:
            self._command, self._set_at = Command.stop(), self._clock()
            for _ in range(STOP_REPEATS):
                self._sock.sendto(build_packet(Command.stop()), self._address)

    def close(self) -> None:
        """Stop the car and end the thread (safe to call more than once)."""
        if self.closed:
            return
        self.closed = True
        if self._thread is not None:
            self._thread.join(timeout=1.0)
        self.stop()
        self._sock.close()

    def _run(self) -> None:
        while not self.closed:
            self.pump()
            time.sleep(self._period)
