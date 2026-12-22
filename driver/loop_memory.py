"""
The loop memory: the track is a closed loop, so its tight turns come back in the same
order lap after lap. The memory learns them from our own commands and tells which turn
comes next and how far away it is, so the car can move to the outside of the road before
the turn is in the camera's view.

- A turn: the wheel turned tightly to one side (|wheel - 50| >= turn_commit_wheel) for
  recover_frames frames in a row. It ends after recover_frames frames that are not.
- Each turn is recorded as (side, gap): the distance driven since the previous turn began.
  Distance is summed from the commands (speed % times time, at the car's nominal top speed):
  the real speed per % is not measured, but the same scale is used on every lap.
- The loop is known when the last loop_match_turns turns repeat the turns P before them
  (same side, gaps within loop_tolerance), for the smallest P >= 2.
- Any surprise forgets it: a turn of the other side or at another distance than predicted,
  or a predicted turn that does not come. The controller also forgets it after an exit,
  a push or manual driving.
"""

from __future__ import annotations

from typing import List, Optional, Tuple

from core.controls import WHEEL_CENTER
from driver.params import Params


class LoopMemory:
    def __init__(self, params: Params):
        self.p = params
        self.forget()

    def forget(self) -> None:
        """Drop everything learned (the record starts again with the next turn)."""
        self.events: List[Tuple[int, float]] = []   # (side, gap cm) per turn, oldest first
        self._period: Optional[int] = None          # turns per lap, once the loop is known
        self._since = 0.0                           # cm driven since the last turn began
        self._run_side, self._run_len = 0, 0        # tight frames in a row (before a turn begins)
        self._in_turn, self._quiet = 0, 0           # the side of the turn under way; frames not tight

    @property
    def known(self) -> bool:
        return self._period is not None

    def next_turn(self) -> Optional[Tuple[int, float]]:
        """(side, cm left) of the next turn, or None when the loop is not known."""
        if self._period is None:
            return None
        side, gap = self.events[len(self.events) - self._period]
        return side, max(0.0, gap - self._since)

    def observe(self, wheel: float, dist_cm: float) -> None:
        """One driving frame: the wheel commanded and the distance driven."""
        self._since += dist_cm
        d = wheel - WHEEL_CENTER
        side = (1 if d > 0 else -1) if abs(d) >= self.p.turn_commit_wheel else 0
        if self._in_turn == 0:
            if side != 0 and side == self._run_side:
                self._run_len += 1
            else:
                self._run_side, self._run_len = side, 1 if side else 0
            if self._run_len >= self.p.recover_frames:
                self._in_turn, self._quiet = side, 0
                self._turn(side)
        else:
            self._quiet = 0 if side == self._in_turn else self._quiet + 1
            if self._quiet >= self.p.recover_frames:
                self._in_turn, self._run_side, self._run_len = 0, 0, 0
        if self._period is not None:
            _, gap = self.events[len(self.events) - self._period]
            if self._since > (1 + self.p.loop_tolerance) * gap:       # the predicted turn did not come
                self._drop()

    # --- helpers ------------------------------------------------------------------------

    def _same_gap(self, a: float, b: float) -> bool:
        return abs(a - b) <= self.p.loop_tolerance * max(a, b)

    def _drop(self) -> None:
        """Forget the loop but keep tracking the turn under way."""
        self.events, self._period = [], None

    def _turn(self, side: int) -> None:
        gap, self._since = self._since, 0.0
        if self._period is not None:
            want_side, want_gap = self.events[len(self.events) - self._period]
            if side != want_side or not self._same_gap(gap, want_gap):
                self._drop()                        # not the loop we knew: start a fresh record
        self.events.append((side, gap))
        if self._period is None:
            self._period = self._find_period()

    def _find_period(self) -> Optional[int]:
        n, k = len(self.events), self.p.loop_match_turns
        for period in range(2, n - k + 1):
            if all(self.events[i][0] == self.events[i - period][0]
                   and (i - period < 1 or self._same_gap(self.events[i][1], self.events[i - period][1]))
                   for i in range(n - k, n)):
                return period
        return None
