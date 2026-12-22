"""
The recovery ladder: what the car does after it lost the road for a while.

Each step is tried only if the one before did not find the road again:
- rewind: replay the last forward commands (rewind_s seconds of them, for at most
  rewind_max_s) in reverse order, with the same wheel and the speed reversed. Reversing at
  the same wheel angle goes back along the same arc, to where the road was still seen;
- back: reverse with the wheel at full lock away from the road's side (the nose swings
  toward it);
- search: drive slowly forward with the wheel at full lock toward the road's side;
- wait: stop. The caller ends the wait when it sees the road again.
A few seen frames in a row (recover_frames) end the ladder with one stop.
"""

from __future__ import annotations

import math
from collections import deque
from typing import Deque, Optional

from core.controls import WHEEL_MAX, Command
from driver.params import Params

_REVERSE_STEPS = ("rewind", "back")


class RecoveryLadder:
    def __init__(self, params: Params):
        self.p = params
        self.history: Deque[Command] = deque()   # commands sent moving forward, newest last
        self.step: Optional[str] = None          # rewind, back, search, wait; None = off
        self.road_side = 1          # +1 the road is to the right, -1 to the left (set at start)
        self._since = 0.0           # when the current step started
        self._found = 0             # seen frames in a row
        self._entry: Optional[Command] = None    # the history entry being replayed
        self._carry = 0.0           # frames left of it

    @property
    def active(self) -> bool:
        return self.step is not None

    @property
    def rewinding(self) -> bool:
        """Backing up: along the way we came, then turned away from the road."""
        return self.step in _REVERSE_STEPS

    @property
    def searching(self) -> bool:
        """Driving slowly forward, turned toward the road."""
        return self.step == "search"

    @property
    def has_history(self) -> bool:
        return bool(self.history)

    def remember(self, cmd: Command, frame_dt: float) -> None:
        """Keep a forward command (rewind_s seconds of them at frames frame_dt apart)."""
        if cmd.speed <= 0:
            return
        self.history.append(cmd)
        keep = max(1, math.ceil(self.p.rewind_s / frame_dt - 1e-9))
        while len(self.history) > keep:
            self.history.popleft()

    def clear_history(self) -> None:
        self.history.clear()
        self._entry, self._carry = None, 0.0

    def end(self) -> None:
        self.step, self._entry, self._carry = None, None, 0.0

    def start(self, t: float, road_side: int, back_first: bool) -> Command:
        """Start the ladder at time t and return its first command. back_first skips the
        rewind (after a push the history was driven before the car was turned)."""
        self.road_side = road_side
        self._found, self._entry, self._carry = 0, None, 0.0
        self._enter("back" if back_first else "rewind", t)
        return self._command(t)

    def frame(self, seen: bool, t: float) -> Command:
        """The command for a frame during the ladder. In wait it is always a stop."""
        if self.step == "wait":
            return Command.stop()
        self._found = self._found + 1 if seen else 0
        if self._found >= self.p.recover_frames:     # the road is back: stop, then drive
            self.end()
            return Command.stop()
        return self._command(t)

    def _enter(self, step: str, t: float) -> None:
        self.step, self._since = step, t
        if step in ("back", "search"):          # the car has left the recorded path
            self.clear_history()

    def _rewind_step(self) -> Optional[Command]:
        """The next backing-up command: the newest history entry, speed reversed. An
        entry lasts entry.speed / rewind_speed frames (about the same distance).
        None when the history is used up."""
        while self._carry <= 0:
            if not self.history:
                self._entry = None
                return None
            self._entry = self.history.pop()
            self._carry += self._entry.speed / self.p.rewind_speed
        self._carry -= 1
        return Command(wheel=self._entry.wheel, speed=-self.p.rewind_speed)

    def _lock(self, side: int) -> float:
        return float(WHEEL_MAX) if side > 0 else 0.0

    def _command(self, t: float) -> Command:
        """The command of the current step, moving on to the next one when it is over."""
        p = self.p
        if self.step == "rewind":
            cmd = self._rewind_step() if t - self._since < p.rewind_max_s else None
            if cmd is not None:
                return cmd
            self._enter("back", t)
        if self.step == "back":
            if t - self._since < p.back_s:
                return Command(wheel=self._lock(-self.road_side), speed=-p.rewind_speed)
            self._enter("search", t)
        if self.step == "search":
            if t - self._since < p.search_s:
                return Command(wheel=self._lock(self.road_side), speed=p.search_speed)
            self._enter("wait", t)
        return Command.stop()
