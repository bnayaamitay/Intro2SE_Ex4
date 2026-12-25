"""
The real car's laps, counted from its own camera (issue #55): how many whole laps, the last one's time and the best.

`LapCounter` counts them by the car's place on its board (sim/place.py). On a board that was never traced it counts
by the turning: a closed road turns the car by 360 degrees a lap, whatever its shape.

`LapWatch` runs it for the car's window in a process of its own. Placing takes 5 ms a frame (up to 170 where it
searches a whole board), and in a thread of the window each of its steps could hold the driver back; the other
process has a lower priority, takes the newest picture when it is ready for one, and whatever goes wrong in it only
leaves the window without a lap count.
"""

from __future__ import annotations

import math
import multiprocessing
import sys
from multiprocessing import shared_memory
from typing import Dict, List, NamedTuple, Optional, Sequence, Tuple

import cv2
import numpy as np

from driver.birdseye import BirdsEye
from driver.params import Calibration, Params
from sim.place import SCALE, Board, LapTimes, Placer

CAR_BOARDS = ("real_mat", "real_mat2", "real_board", "real_board2")     # the boards the real car drives on
STOPPED_S = 3.0         # a car that was stopped this long begins its laps anew when it drives on: it was carried back
TURN_EARLY_DEG = 20.0   # by the turning a lap is over this much before 360 degrees: the camera's yaw is 1-3 % off
UNPLACED_S = 6.0        # a car that found no board so long after it began is counted by its turning


class LapState(NamedTuple):
    laps: int = 0                   # whole laps of this drive
    last_s: Optional[float] = None  # the last one's time
    best_s: Optional[float] = None  # the best one's since the window opened, on this board
    board: Optional[str] = None     # the board it is on (None: none found, counted by the turning)


class LapCounter:
    """A lap is the whole length of the road, from where the car began to drive."""

    def __init__(self, boards: Sequence[Board], eye: BirdsEye, scale: float = SCALE):
        self.placer = Placer(boards, eye, scale)
        self.reset()

    def reset(self) -> None:
        self.placer.reset()
        self.state = LapState()
        self._drives = False
        self._stopped: Optional[float] = -math.inf      # since when it stands
        self._turns: Optional[LapTimes] = None          # the laps by its turning (degrees)
        self._turned = 0.0
        self._bests: Dict[Optional[str], float] = {}    # each board's best lap (None: counted by the turning)

    def set_view(self, eye: BirdsEye) -> None:
        """The camera's calibration changed: the picture is another one from the same place."""
        self.placer.set_view(eye)
        self.placer.guesses = []

    def feed(self, t: float, bev: np.ndarray, turned: Optional[float], gone: Optional[float], driving: bool) -> LapState:
        """The next frame, taken at t: how far the car turned (rad to the right) and drove (cm) since the last one,
        None when not measured, and whether it was told to drive."""
        best = self.placer.feed(t, bev, turned, gone, driving)
        if driving and self._stopped is not None and t - self._stopped >= STOPPED_S:
            self._begin(t)
        if not driving and self._stopped is None:
            self._stopped = t
        elif driving:
            self._stopped = None
        if self._turns is None:                         # it did not drive yet
            return self.state
        self._turned += math.degrees(turned or 0.0)
        self._turns.drive(t, abs(self._turned))
        if self.placer.sure:
            self._show(best.laps.took(), best.board.name)
        elif self.placer.was is None and t - self._turns.times[0] >= UNPLACED_S:
            self._show(self._turns.took(), None)
        return self.state

    def _begin(self, t: float) -> None:
        self._turned, self._turns = 0.0, LapTimes(0.0, t, 360.0, TURN_EARLY_DEG)
        for g in self.placer.guesses:
            g.laps = LapTimes(g.way, t, g.board.length)
        if self.placer.was is not None and self.placer.was not in self.placer.guesses:
            self.placer.was = None                      # it lost sight of the car, and the car may be anywhere now
        self.state = self.state._replace(laps=0, last_s=None)

    def _show(self, took: List[float], board: Optional[str]) -> None:
        if took:
            self._bests[board] = min(took + [self._bests.get(board, math.inf)])
        self.state = LapState(len(took), took[-1] if took else None, self._bests.get(board), board)


# --- in a process of its own ------------------------------------------------------------------

SLOTS = 3               # pictures on their way: one is written while another one is read
WAITING_MAX = 2         # with so many not answered yet the next picture is left out (it never waits for the counter)


def _slower() -> None:
    """The driver goes first."""
    if sys.platform == "win32":
        import ctypes
        kernel = ctypes.windll.kernel32
        kernel.GetCurrentProcess.restype = ctypes.c_void_p
        kernel.SetPriorityClass(ctypes.c_void_p(kernel.GetCurrentProcess()), 0x4000)       # below normal


def _count_laps(pipe, memory: str, shape: Tuple[int, ...], params: Params, calibration: Calibration,
                boards: Sequence[str], scale: float) -> None:
    """The counting process: takes ("frame", slot, t, turned, gone, driving), ("view", calibration), ("reset",) and
    ("end",); answers each frame with the LapState."""
    _slower()
    cv2.setNumThreads(1)
    shared = shared_memory.SharedMemory(name=memory)
    try:
        slots = np.ndarray((SLOTS, *shape), np.uint8, buffer=shared.buf)
        counter = LapCounter([Board(name) for name in boards], BirdsEye(params, calibration), scale)
        while True:
            what, *rest = pipe.recv()
            if what == "frame":
                slot, t, *moved = rest
                pipe.send(counter.feed(t, slots[slot].copy(), *moved))
            elif what == "view":
                counter.set_view(BirdsEye(params, rest[0]))
            elif what == "reset":
                counter.reset()
            else:
                return
    except (EOFError, OSError, KeyboardInterrupt):
        pass                                        # the window is gone
    finally:
        slots = None                                # (the memory cannot be closed while an array looks at it)
        shared.close()


class LapWatch:
    """The window's side of the counting process. No call here waits, and none raises."""

    def __init__(self, params: Params, calibration: Calibration, boards: Sequence[str] = CAR_BOARDS, scale: float = SCALE):
        self.state = LapState()
        self.error: Optional[str] = None
        self._waiting = self._n = 0
        self._old = 0                               # so many of the answers still to come are from before the last reset
        self._turned: Optional[float] = 0.0         # rad, and cm driven, since the last picture that was sent
        self._gone: Optional[float] = 0.0
        self._shape = BirdsEye(params, calibration).valid.shape + (3,)
        self._shared = shared_memory.SharedMemory(create=True, size=SLOTS * int(np.prod(self._shape)))
        self._slots = np.ndarray((SLOTS, *self._shape), np.uint8, buffer=self._shared.buf)
        context = multiprocessing.get_context("spawn")
        self._pipe, theirs = context.Pipe()
        self._process = context.Process(target=_count_laps, daemon=True, name="lap counter",
                                        args=(theirs, self._shared.name, self._shape, params, calibration, tuple(boards), scale))
        self._process.start()
        theirs.close()

    def _tell(self, *message) -> None:
        if self.error is None:
            try:
                self._pipe.send(message)
            except (OSError, ValueError) as exc:
                self.error = str(exc) or type(exc).__name__

    def _listen(self) -> None:
        try:
            while self.error is None and self._pipe.poll():
                state = self._pipe.recv()           # (one for each picture, in their order)
                self._waiting -= 1
                if self._old:
                    self._old -= 1
                else:
                    self.state = state
        except (OSError, EOFError) as exc:
            self.error = str(exc) or type(exc).__name__
        if self.error is None and self._waiting >= WAITING_MAX and not self._process.is_alive():
            self.error = "the lap counter ended"

    def offer(self, t: float, bev: np.ndarray, yaw_deg: Optional[float], way_cm: Optional[float], driving: bool) -> None:
        """This frame's picture, for when the counter is ready for one, and how far the car turned (+ = right) and
        drove since the last frame, as the driver measured it (None = not measured)."""
        self._listen()
        self._turned = None if yaw_deg is None or self._turned is None else self._turned + math.radians(yaw_deg)
        self._gone = None if way_cm is None or self._gone is None else self._gone + way_cm
        if self.error is not None or self._waiting >= WAITING_MAX or bev.shape != self._shape:
            return
        slot = self._n % SLOTS
        self._n += 1
        self._slots[slot] = bev
        self._waiting += 1
        self._tell("frame", slot, t, self._turned, self._gone, bool(driving))
        self._turned = self._gone = 0.0

    def set_calibration(self, calibration: Calibration) -> None:
        self._tell("view", calibration)

    def reset(self) -> None:
        self._tell("reset")
        self._old = self._waiting
        self.state = LapState()

    def close(self) -> None:
        self._tell("end")
        self._process.join(1.0)
        if self._process.is_alive():
            self._process.terminate()
            self._process.join(1.0)
        self._pipe.close()
        self.error = self.error or "closed"
        self._slots = None
        try:
            self._shared.close()
            self._shared.unlink()
        except (OSError, BufferError):
            pass
