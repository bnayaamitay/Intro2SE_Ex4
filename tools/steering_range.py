"""
Find the real steering range of the car, with the wheels in the air.

Sends steering bytes one at a time, always with the throttle at stop (0x80), and
waits for Enter between them so you can look at the front wheels. At the end, or
on Ctrl+C, it sends "straight + stop" a few times.

    1. Lift the car so its wheels do not touch anything (for example on its box).
    2. Connect the computer to the car's WiFi.
    3. python tools/steering_range.py

For each value, note whether the wheels turned further than at the value before
it. The value where they stop turning further is the real full lock.
"""

from __future__ import annotations

import socket
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core.controls import (BASE_PACKET, CHECKSUM_BYTE_OFFSET, CHECKSUM_INPUT_OFFSETS,  # noqa: E402
                           STEERING_BYTE_OFFSET, THROTTLE_BYTE_OFFSET)

CAR_IP = "172.16.11.1"
CONTROL_PORT = 23458
CENTER = 0x80
THROTTLE_STOP = 0x80          # never changed: the car must not drive
SEND_EVERY_S = 0.1

# right side first, then the left side; each list goes from the usual limit outward
STEPS = [
    ("straight", CENTER),
    ("right, the current limit", 0xC0),
    ("right, further", 0xD8),
    ("right, further", 0xF0),
    ("right, the end of the byte", 0xFF),
    ("straight", CENTER),
    ("left, the current limit", 0x40),
    ("left, further", 0x28),
    ("left, further", 0x10),
    ("left, the end of the byte", 0x00),
]


def packet(steering: int) -> bytes:
    p = bytearray(BASE_PACKET)
    p[STEERING_BYTE_OFFSET] = steering
    p[THROTTLE_BYTE_OFFSET] = THROTTLE_STOP
    checksum = 0
    for offset in CHECKSUM_INPUT_OFFSETS:
        checksum ^= p[offset]
    p[CHECKSUM_BYTE_OFFSET] = checksum
    return bytes(p)


class Sender:
    """Keeps sending the current steering value (throttle stopped) until closed."""

    def __init__(self) -> None:
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.steering = CENTER
        self.running = True
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    def _loop(self) -> None:
        while self.running:
            self.sock.sendto(packet(self.steering), (CAR_IP, CONTROL_PORT))
            time.sleep(SEND_EVERY_S)

    def close(self) -> None:
        self.steering = CENTER
        time.sleep(0.5)                 # a few "straight + stop" packets
        self.running = False
        self.thread.join()
        self.sock.close()


def main() -> None:
    print("Lift the car first: its wheels must not touch anything.")
    input("Press Enter when the wheels are in the air (Ctrl+C to quit)... ")
    sender = Sender()
    try:
        for label, value in STEPS:
            sender.steering = value
            print()
            print(f"steering = {value} ({label}), throttle = {THROTTLE_STOP} (stopped)")
            input("  Look at the front wheels, then press Enter for the next value... ")
    except KeyboardInterrupt:
        print()
        print("stopped")
    finally:
        sender.close()
        print("Sent straight + stop. Done.")


if __name__ == "__main__":
    main()
