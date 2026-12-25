"""
Shared control units for the whole project.

Every part of the project (simulation, controller, video overlay, CSV log and
the real car) talks about driving in the same two numbers:

    wheel   0 .. 100    50 = straight, above 50 = right, below 50 = left
                        (0 = full left, 100 = full right), as in the
                        assignment's example "Wheel: 55%" = a bit right.

    speed   0 .. 100    percent of the calibrated max speed, 0 = stopped.
                        Down to -30 only when the driver backs up to find the
                        road again (or by hand in Manual).

Values outside these ranges are clamped to the nearest limit. A value that is
not a real number (NaN / infinity) is a bug somewhere upstream, so it raises
an error instead of being sent to the car.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import numpy as np

# --- Control ranges ---------------------------------------------------------
WHEEL_MIN = 0
WHEEL_CENTER = 50
WHEEL_MAX = 100

SPEED_MIN = 0
SPEED_MAX = 100
REVERSE_MAX_PCT = 30     # the most the driver backs up at (% of max speed)

# --- Shared loop settings ---------------------------------------------------
FRAME_WIDTH = 640
FRAME_HEIGHT = 360

# One CSV row per video frame. The first four columns are the ones the
# assignment requires, in its order. center_offset is where the lane center
# was seen: -1 = left edge of the image, 0 = middle, +1 = right edge.
# Empty when no lane was detected in that frame.
CSV_COLUMNS = ("time", "frame", "wheel", "speed", "center_offset")


def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def _require_finite(name: str, value: float) -> None:
    if not math.isfinite(value):
        raise ValueError(f"{name} must be a real number, got {value!r}")


@dataclass(frozen=True)
class Command:
    """One driving command: how much to steer and how fast to go."""

    wheel: float = WHEEL_CENTER
    speed: float = SPEED_MIN

    def __post_init__(self) -> None:
        _require_finite("wheel", self.wheel)
        _require_finite("speed", self.speed)
        object.__setattr__(self, "wheel", _clamp(self.wheel, WHEEL_MIN, WHEEL_MAX))
        object.__setattr__(self, "speed", _clamp(self.speed, -REVERSE_MAX_PCT, SPEED_MAX))

    @classmethod
    def stop(cls) -> Command:
        """Straight wheels, no throttle."""
        return cls(wheel=WHEEL_CENTER, speed=SPEED_MIN)


def overlay_text(cmd: Command) -> tuple[str, str]:
    """The two text lines drawn on the video, e.g. ("Wheel: 55%", "Speed: 60%")."""
    wheel_line = f"Wheel: {round(cmd.wheel)}%"
    speed_line = f"Speed: {round(cmd.speed)}%"
    return wheel_line, speed_line


def csv_row(
    time_s: float, frame: int, cmd: Command, center_offset: Optional[float] = None
) -> dict:
    """One CSV log row with keys exactly CSV_COLUMNS.

    center_offset is a measurement, not a command, so it is not clamped.
    None (no lane detected) is written as an empty cell, never as 0.
    """
    if center_offset is None:
        center_value = ""
    else:
        _require_finite("center_offset", center_offset)
        center_value = center_offset
    values = (time_s, frame, cmd.wheel, cmd.speed, center_value)
    return dict(zip(CSV_COLUMNS, values))


# --- The real car (protocol from starter/beginner_car_control.py) ----------
#
# Calibration: fill these in once we test the real car.
STEERING_BYTE_LEFT = 0x40    # byte sent for wheel = 0
STEERING_BYTE_CENTER = 0x75  # byte sent for wheel = 50: where the wheels point straight. At 0x80
                             # the car turned right by itself (2026-12-16, car_20261216_181023 and
                             # _174821: the driver held the wheel near 37-44 to go straight). The
                             # full locks (19 deg at 0xC0, 13.9 at 0x40, 2026-12-15) gave 0x76 (the
                             # same 0.257 deg per byte on both sides); trimming with [ ] on the mat
                             # (2026-12-16, by eye on video) went straight at 0x75: not yet certain
STEERING_BYTE_RIGHT = 0xC0   # byte sent for wheel = 100
STEERING_REVERSED = False    # set True if the car turns the wrong way
# The car does not hear small moves around 0x80, the middle of its own remote control: every byte from 0x7B to
# 0x86 turns it as 0x7A does, and from 0x8E on it follows again, a little less than asked. (the byte sent, the byte
# it turns as), from the camera's yaw over the floor's way: 3,900 frames of 11 drives (2026-12-22 to 25, mats and
# white boards), whose medians agree within a byte, at 5 cm/s as at 20 and from either side. Before this was known a
# wheel of 54-62 turned the car as 53.5: driven clockwise it lost every gentle correction to the right and came out
# of the turns 1-2.5 cm over the outer line (20261225_002702, filmed from above)
STEERING_ANSWER = ((0x40, 0x40), (122.3, 122.3), (134.3, 122.8), (135.8, 125.1), (137.3, 129.6), (138.8, 133.7),
                   (140.3, 137.4), (141.8, 139.7), (143.3, 141.6), (147.8, 145.5), (151.5, 148.8), (158.3, 155.3),
                   (162.0, 159.0), (0xC0, 0xC0))
STEERING_SKIP_DEAD = True    # send the byte that turns the car as the wheel says (False: the wheel's own byte)
THROTTLE_STOP_BYTE = 0x80    # byte sent for speed = 0
SPEED_MAX_BYTE = 0xFF        # byte sent for speed = 100: the car's full throttle (raised from 0xA0 on
                             # 2026-12-15; every % is faster now: the speed and turn-rate tables in
                             # core/car_specs.py were measured at 0xA0 and need measuring again)
SPEED_FLOOR_BYTE = 0x88      # the smallest positive speed: the least throttle that starts the car
                             # (measured 2026-12-13 from a standstill: on the floor it started at
                             # 0x85 and 0x88 in two runs, not at 0x86 in one; on the mat 0x84 stood
                             # still and 0x88 crawled; it drives steadily from about 0x8A)

# The car expects this 16-byte UDP packet; only steering, throttle and the
# checksum change from one packet to the next.
BASE_PACKET = bytes.fromhex("ca 47 d5 00 00 00 00 00 66 80 80 80 00 00 80 99")
STEERING_BYTE_OFFSET = 9
THROTTLE_BYTE_OFFSET = 10
CHECKSUM_BYTE_OFFSET = 14
CHECKSUM_INPUT_OFFSETS = (9, 10, 11)  # checksum = XOR of these bytes


def _to_byte(value: float) -> int:
    return int(_clamp(round(value), 0, 255))


def wheel_to_byte(wheel: float, reversed_: Optional[bool] = None) -> int:
    """Wheel 0..100 -> steering byte.

    Two straight pieces: 0..50 goes LEFT -> CENTER and 50..100 goes CENTER -> RIGHT,
    so wheel 50 is always exactly STEERING_BYTE_CENTER, even if the calibrated range
    is not symmetric. Reversed swaps the two ends. reversed_=None uses STEERING_REVERSED.
    With STEERING_SKIP_DEAD that is the byte the car shall turn as, and the one that makes it do so is sent.
    """
    if reversed_ is None:
        reversed_ = STEERING_REVERSED
    wheel = _clamp(wheel, WHEEL_MIN, WHEEL_MAX)
    left, right = STEERING_BYTE_LEFT, STEERING_BYTE_RIGHT
    if reversed_:
        left, right = right, left
    if wheel <= WHEEL_CENTER:
        byte = left + (wheel - WHEEL_MIN) * (STEERING_BYTE_CENTER - left) / (WHEEL_CENTER - WHEEL_MIN)
    else:
        byte = STEERING_BYTE_CENTER + (wheel - WHEEL_CENTER) * (right - STEERING_BYTE_CENTER) / (WHEEL_MAX - WHEEL_CENTER)
    if STEERING_SKIP_DEAD:
        sent, turns_as = zip(*STEERING_ANSWER)
        byte = float(np.interp(byte, turns_as, sent)) if turns_as[0] <= byte <= turns_as[-1] else byte
    return _to_byte(byte)


def byte_to_wheel(byte: float) -> float:
    """The wheel the car turns as when it gets this steering byte (the simulated car's steering)."""
    sent, turns_as = zip(*STEERING_ANSWER)
    byte = float(np.interp(byte, sent, turns_as)) if sent[0] <= byte <= sent[-1] else byte
    left, right = STEERING_BYTE_LEFT, STEERING_BYTE_RIGHT
    if STEERING_REVERSED:
        left, right = right, left
    return float(np.interp(byte, *zip(*sorted(((left, WHEEL_MIN), (STEERING_BYTE_CENTER, WHEEL_CENTER), (right, WHEEL_MAX))))))


def speed_to_byte(speed: float, max_byte: Optional[int] = None, floor_byte: Optional[int] = None) -> int:
    """Speed -100..100 -> throttle byte. A speed that rounds to 0 is THROTTLE_STOP_BYTE; a positive speed goes
    linearly from floor_byte (the least throttle that moves the car, for the smallest speed)
    to max_byte (speed 100). Reverse mirrors both around THROTTLE_STOP_BYTE.

    None uses SPEED_MAX_BYTE / SPEED_FLOOR_BYTE.
    """
    if max_byte is None:
        max_byte = SPEED_MAX_BYTE
    if floor_byte is None:
        floor_byte = SPEED_FLOOR_BYTE
    floor_byte = _clamp(floor_byte, THROTTLE_STOP_BYTE, max_byte)
    speed = _clamp(speed, -SPEED_MAX, SPEED_MAX)
    if round(speed) == 0:                 # what the gauge shows as 0 % must not crawl at the floor
        return THROTTLE_STOP_BYTE
    floor_up, span = floor_byte - THROTTLE_STOP_BYTE, max_byte - floor_byte
    side = 1 if speed > 0 else -1
    return _to_byte(THROTTLE_STOP_BYTE + side * (floor_up + abs(speed) * span / SPEED_MAX))


def byte_to_speed(byte: int) -> float:
    """The speed command in the middle of those that send this throttle byte (the inverse of speed_to_byte; not
    limited to its range). One byte is 0.84 % of speed, so 8.0 and 8.7 % are the same to the car."""
    off = byte - THROTTLE_STOP_BYTE
    floor_up = SPEED_FLOOR_BYTE - THROTTLE_STOP_BYTE
    if abs(off) < floor_up:
        return 0.0
    return math.copysign((abs(off) - floor_up) * SPEED_MAX / (SPEED_MAX_BYTE - SPEED_FLOOR_BYTE), off)


def build_packet(cmd: Command) -> bytes:
    """The 16-byte UDP packet that tells the real car to do `cmd` (a negative speed reverses)."""
    packet = bytearray(BASE_PACKET)
    packet[STEERING_BYTE_OFFSET] = wheel_to_byte(cmd.wheel)
    packet[THROTTLE_BYTE_OFFSET] = speed_to_byte(cmd.speed)
    checksum = 0
    for offset in CHECKSUM_INPUT_OFFSETS:
        checksum ^= packet[offset]
    packet[CHECKSUM_BYTE_OFFSET] = checksum
    return bytes(packet)
