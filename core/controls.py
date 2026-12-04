"""
Shared control units for the whole project.

Every part of the project (simulation, controller, video overlay, CSV log and
the real car) talks about driving in the same two numbers:

    wheel   0 .. 180    90 = straight, 0 = full left, 180 = full right
                        (think of a half clock in front of the car:
                         9 o'clock = 0, 12 o'clock = 90, 3 o'clock = 180).
                        It is a scale, not the real angle of the wheels.

    speed   0 .. 100    percent of the calibrated max speed, 0 = stopped.
                        No reverse.

Values outside these ranges are clamped to the nearest limit. A value that is
not a real number (NaN / infinity) is a bug somewhere upstream, so it raises
an error instead of being sent to the car.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

# --- Control ranges ---------------------------------------------------------
WHEEL_MIN = 0
WHEEL_CENTER = 90
WHEEL_MAX = 180

SPEED_MIN = 0
SPEED_MAX = 100

# --- Shared loop settings ---------------------------------------------------
COMMAND_RATE_HZ = 20  # commands sent to the car per second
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
        object.__setattr__(self, "speed", _clamp(self.speed, SPEED_MIN, SPEED_MAX))

    @classmethod
    def stop(cls) -> Command:
        """Straight wheels, no throttle."""
        return cls(wheel=WHEEL_CENTER, speed=SPEED_MIN)


def wheel_to_percent(wheel: float) -> float:
    """0..180 wheel scale as a percent (90 -> 50%), as the assignment shows it."""
    return wheel / WHEEL_MAX * 100


def overlay_text(cmd: Command) -> tuple[str, str]:
    """The two text lines drawn on the video, e.g. ("Wheel: 99° (55%)", "Speed: 60%")."""
    wheel_line = f"Wheel: {round(cmd.wheel)}° ({round(wheel_to_percent(cmd.wheel))}%)"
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
STEERING_BYTE_CENTER = 0x80  # byte sent for wheel = 90
STEERING_BYTE_RIGHT = 0xC0   # byte sent for wheel = 180
STEERING_REVERSED = False    # set True if the car turns the wrong way
THROTTLE_STOP_BYTE = 0x80    # byte sent for speed = 0
SPEED_MAX_BYTE = 0xA0        # byte sent for speed = 100 (start low, raise after testing)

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
    """Wheel 0..180 -> steering byte.

    Two straight pieces: 0..90 goes LEFT -> CENTER and 90..180 goes CENTER -> RIGHT,
    so wheel 90 is always exactly STEERING_BYTE_CENTER, even if the calibrated range
    is not symmetric. Reversed swaps the two ends. reversed_=None uses STEERING_REVERSED.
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
    return _to_byte(byte)


def speed_to_byte(speed: float, max_byte: Optional[int] = None) -> int:
    """Speed 0..100 -> throttle byte, linear from THROTTLE_STOP_BYTE to max_byte.

    Never goes below THROTTLE_STOP_BYTE (no reverse). max_byte=None uses SPEED_MAX_BYTE.
    """
    if max_byte is None:
        max_byte = SPEED_MAX_BYTE
    speed = _clamp(speed, SPEED_MIN, SPEED_MAX)
    span = max_byte - THROTTLE_STOP_BYTE
    return _to_byte(THROTTLE_STOP_BYTE + (speed - SPEED_MIN) * span / (SPEED_MAX - SPEED_MIN))


def build_packet(cmd: Command) -> bytes:
    """The 16-byte UDP packet that tells the real car to do `cmd`."""
    packet = bytearray(BASE_PACKET)
    packet[STEERING_BYTE_OFFSET] = wheel_to_byte(cmd.wheel)
    packet[THROTTLE_BYTE_OFFSET] = speed_to_byte(cmd.speed)
    checksum = 0
    for offset in CHECKSUM_INPUT_OFFSETS:
        checksum ^= packet[offset]
    packet[CHECKSUM_BYTE_OFFSET] = checksum
    return bytes(packet)
