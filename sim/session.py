"""
Everything the broadcast window does, without drawing it: which track and mode,
manual driving from held keys, the menu, pause, restart and recording.

The window (sim/broadcast.py) only turns keys and clicks into actions for this
session and draws what it holds, so all of this can be tested without a screen.
"""

from __future__ import annotations

from dataclasses import dataclass

from core.controls import WHEEL_CENTER, WHEEL_MAX, WHEEL_MIN, Command
from sim.car import ManualCommand
from sim.params import SimParams

SPEED_STEP = 2.0        # % per frame while W / S is held
WHEEL_STEP = 4.0        # wheel units per frame while A / D is held, and back to straight
FIRST_TRACK = "dark_mat"


@dataclass
class Held:
    """The driving keys held down this frame."""
    faster: bool = False
    slower: bool = False
    left: bool = False
    right: bool = False


class ManualControl:
    """Manual driving: W / S move a speed setting that stays when released (like a
    throttle; below 0 the car reverses), A / D turn the wheel, which goes back to
    straight when released."""

    def __init__(self, sim: SimParams):
        self.sim = sim
        self.wheel = float(WHEEL_CENTER)
        self.speed = 0.0

    def start_from(self, cmd: Command) -> None:
        """Take over from the driver's last command, so the car does not jerk."""
        self.wheel, self.speed = float(cmd.wheel), float(cmd.speed)

    def stop(self) -> None:
        """Throttle to 0 (the car was put back on the road, stopped)."""
        self.speed = 0.0

    def update(self, held: Held) -> ManualCommand:
        """One frame: move the settings by the held keys and return the command."""
        if held.faster != held.slower:
            step = SPEED_STEP if held.faster else -SPEED_STEP
            self.speed = max(-self.sim.reverse_max_pct, min(100.0, self.speed + step))
        if held.left != held.right:
            step = WHEEL_STEP if held.right else -WHEEL_STEP
            self.wheel = max(float(WHEEL_MIN), min(float(WHEEL_MAX), self.wheel + step))
        else:
            back = WHEEL_CENTER - self.wheel
            self.wheel += max(-WHEEL_STEP, min(WHEEL_STEP, back))
        return ManualCommand(self.wheel, self.speed)


def track_after(name: str) -> str:
    """The next track for the T key: dark mat, white board, then random:1, random:2, ..."""
    if name == "dark_mat":
        return "white_board"
    if name.startswith("random:") and name[len("random:"):].isdigit():
        return f"random:{int(name[len('random:'):]) + 1}"
    return "random:1"
