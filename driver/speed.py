"""
How fast the car really drives, and the throttle that keeps it at the speed asked for (speed_hold).

One throttle does not give one speed. On the pink mat (2026-12-24) 7.06 % drove the straights at 11 cm/s when
a drive began and at 3-4 cm/s four minutes later, 7.45 % at 15-17 cm/s in the first lap and at 7 in the third: a
little under 8 % the motor only just turns, and the battery gives less the longer it works. So the laps of
one drive got slower and slower (62, 73, 78 s), and a driver that works out from its command how far it has
come is wrong by as much: simulated at 15 cm/s it began the corners' locks up to 9 cm late and left the road
8 times in six races, and not once when it was told its true speed.

- `CarSpeed` is the speed by what was seen: at full lock the camera's yaw, on the car's own circle, else how
  far the floor came nearer (driver/floor_speed.py); in a frame that shows neither, what it was before.
- `SpeedHold` makes the car drive as fast as the controller's command means: by the table of car_specs, the
  car on an average day. It learns how much throttle the battery gives or takes, in the first seconds of a drive
  and on, and moves the throttle by as much.
"""

from __future__ import annotations

import math
from collections import deque
from typing import Deque, Dict, Optional, Tuple

import numpy as np

from core import car_specs
from core.controls import SPEED_FLOOR_BYTE, SPEED_MAX, SPEED_MAX_BYTE, THROTTLE_STOP_BYTE, Command, byte_to_speed, speed_to_byte
from driver.controller import travel_cm_s
from driver.params import Params
from driver.turn_plan import STEER_LAG_S, lock_radius_cm
from driver.yaw import MIN_STEP_S

FULL_LOCK = 0.98        # a wheel this near its end (as a share of the way) is at full lock
LOCK_SETTLED_S = 0.4    # the car turns as its wheel says this long after a full-lock command (0.25 s to half
                        # of the turn, 0.4 s to all of it: 56 locks); before that its yaw is not its speed
SMOOTH_S = 0.2          # the speed follows the frames' readings this fast
UNSEEN_S = 3.0          # ...and without a reading goes toward the command's speed this slowly,
STOPPING_S = 0.3        # ...or this fast when the command is to stop (from 22 cm/s it stood within 0.4 s)
GAP_MAX_S = 0.6         # after a longer gap in the video the car stood the rest of it (as the controller's)


def lock_side(wheel: float) -> int:
    """+1 at full lock to the right, -1 to the left, 0 not at full lock."""
    share = (wheel - 50.0) / 50.0
    return 0 if abs(share) < FULL_LOCK else (1 if share > 0 else -1)


class CarSpeed:
    """The car's speed along its way (cm/s, + = forward), from frame to frame."""

    def __init__(self, params: Params):
        self.params = params
        self.reset()

    def reset(self) -> None:
        """Start over from a standing car."""
        self.cm_s = 0.0
        self.seen = False           # the last frame's speed was measured, not taken from the command
        self._side, self._side_s = 0, 0.0           # at full lock to this side for so long

    def update(self, cmd: Command, dt: float, yaw_deg: Optional[float], floor_cm: Optional[float]) -> float:
        """How far (cm) the car drove since the last frame, dt seconds ago, under cmd: yaw_deg is how far it
        turned (+ = right) and floor_cm how far the floor came nearer, None when not measured.

            count for how long the wheel has been at full lock to this side
            for long enough (LOCK_SETTLED_S), and the yaw is known: the way is the arc of the car's own full-lock
                circle for that yaw
            else the way is how far the floor came nearer
            the way was measured, and this is no gap in the video: the speed goes toward this frame's (SMOOTH_S)
            else the speed goes toward the command's, slowly, or quickly when it is to stop, and the way is what
                the car drives at that speed, in GAP_MAX_S at most
        """
        side = lock_side(cmd.wheel)
        self._side_s = self._side_s + dt if side == self._side else 0.0
        self._side = side
        way = floor_cm
        if side != 0 and self._side_s >= LOCK_SETTLED_S and yaw_deg is not None:
            way = side * math.radians(yaw_deg) * lock_radius_cm(side, self.params)
        self.seen = way is not None and dt <= GAP_MAX_S
        if self.seen:
            step = max(dt, MIN_STEP_S)          # (a frame that came 2 ms after the last carries a whole frame's way)
            self.cm_s += min(1.0, step / SMOOTH_S) * (way / step - self.cm_s)
            return way
        dt = min(dt, GAP_MAX_S)
        self.cm_s += min(1.0, dt / (UNSEEN_S if cmd.speed > 0 else STOPPING_S)) * (travel_cm_s(cmd, self.params) - self.cm_s)
        return self.cm_s * dt


# --- the throttle -------------------------------------------------------------------------

DELAY_S = 0.3           # the car's speed (as CarSpeed shows it) answers a throttle this late...
TAU_S = 0.5             # ...and then goes to its new value with this time constant
STEADY = 0.3            # it learns while the throttle the car answers by now has changed by at most this much (%)...
STEADY_S = 0.5          # ...over so long. (Right after a change it would learn how well DELAY_S and TAU_S fit)
FIRST_S = 0.7           # what the battery gives is an average of what was seen: over this long at first...
LONG_S = 3.0            # ...and, once there is so much, over the last 3 s of learning
BATTERY_S = 1.0         # so much learning says how good the battery is (about 3 s of a drive)
OWN_SHARE = 0.3         # this much of a difference is put down to this way of driving (the road, one of the full
                        # locks), the rest to the battery
ERROR_MAX = 1.5         # one frame's difference counts as at most this much throttle (%): a car held by hand
TRIM = (-2.5, 2.0)      # the throttle is moved at most this far (%)...
PUSH = (-2.0, 1.5)      # ...and by speed_hold_gain this far beyond
# What the pictures show of the speed is late: CarSpeed is SMOOTH_S behind them, and what the driver decides on them
# happens STEER_LAG_S after them. Speeding up between the real mat's two left corners the car drove 17 cm/s where
# CarSpeed said 10 to 12 (20261225_002702, filmed from above): the second lock began 1.5 cm late, and with it the way
# into the U-turn. So the speed asked for lately says how much faster the car will be (SpeedHold.soon_cm_s):
ANSWER_S = 0.2          # in the pictures the speed answers a throttle this late...
MOTOR_S = 0.5           # ...and goes to its new value with this time constant (three filmed drives, 2026-12-24/25:
                        # 0.15-0.3 s and 0.4-0.6 s fit alike)
SOON_STEPS = 5          # the time ahead is worked out in so many steps
PCT = np.arange(0.0, 16.01, 0.1)        # throttles of the table that is read backwards
# A bulge in the mat (2026-12-26, run 20261226_205202: about 1 cm high, in the pink mat's second U-turn) takes 4 to 5 % of
# throttle, and the car crept over it at 3 to 5 cm/s for 3 s in every lap, while SpeedHold took it for the battery: 1 % more
# throttle in those 3 s, and too much of it on the straights that followed. A battery does not change within a second.
CLIMB_FROM = 2.5        # the ground takes more throttle (%) than this beyond the battery...
CLIMB_SHARE = 0.5       # ...and the car has not even this share of the speed that it should show by now: it climbs...
CLIMB_TO = 1.5          # ...until the ground takes less than this
CLIMB_SMOOTH_S = 0.15   # ...by the last frames' mean over so long
CLIMB_S = 3.0           # what lasts longer than this is the battery after all, or a hand that holds the car: no more of it
CLIMB_BLIND_S = 0.3     # ...nor when the speed was not seen for so long (0.22 s at most in 510 s of seven drives): nobody
                        # knows then when the climb is over. Blind for 5 s, the car was 3 cm/s too fast at a right lock
CLIMB_EASE = 0.25       # it gets all of that throttle while it is this share slower than asked for, and less the nearer it
                        # comes: above 12 % nobody measured how fast the car turns at full lock


class SpeedHold:
    """The throttle that makes the car as fast as the controller's command means.

    The battery moves the car's whole table: with a full one (2026-12-24, 23:34) the car drove on the road, at full
    right lock and at full left lock as fast as the table says for 1 to 2 % more throttle. That much is what this
    class learns: the throttle of the table for the speed that was seen, less the throttle that was sent. It does
    not depend on what the correction does meanwhile, so it can be quick without swinging. One number is shared by
    the three ways of driving, and each has a smaller one of its own."""

    def __init__(self, params: Params):
        """An average battery, until the car shows how good its own is."""
        self.params = params
        self.shared = 0.0                                       # how much more throttle (%) the battery is worth...
        self.own: Dict[int, float] = {0: 0.0, 1: 0.0, -1: 0.0}  # ...and on the road, at full lock to each side
        self._tables: Dict[int, np.ndarray] = {}
        self._rounding = 0.0
        self.restart()

    @property
    def battery(self) -> Optional[float]:
        """How much more throttle (%) the battery is worth than the average one's, None before the car showed it."""
        return self.shared if self._learned_s >= BATTERY_S else None

    def trim(self, side: int) -> float:
        """% more throttle than the command says, on the road (0) or at full lock to side."""
        return max(TRIM[0], min(TRIM[1], -(self.shared + self.own[side])))

    def restart(self) -> None:
        """Someone else drove the car, or it stood long. A battery that rested gives more again, so no more
        throttle than the table's until the car shows that it needs it."""
        worth = {side: max(0.0, self.shared + own) for side, own in self.own.items()}
        self.shared = max(0.0, self.shared)
        self.own = {side: w - self.shared for side, w in worth.items()}
        self._learned_s = 0.0
        self.forget()

    def forget(self) -> None:
        """The car did not get these commands (it was stopped, or driven by hand): its speed says nothing about
        them until it had time to answer again."""
        self._sent: Deque[Tuple[float, float, int]] = deque()       # (t, the throttle sent, full lock's side)
        self._late: Optional[Tuple[float, float, int]] = None       # ...the one the car answers by now
        self._gas, self._side, self._side_s = 0.0, 0, 0.0           # what it shows of it, at this lock for so long
        self._blind_s = 0.0                                         # its speed was not seen for so long
        self._were: Deque[Tuple[float, float]] = deque()            # (t, _gas) lately
        self._asked: Deque[Tuple[float, float]] = deque()           # (t, the speed asked for)
        self._model, self._shown = 0.0, 0.0     # the speed these give, and what CarSpeed would show of it by now
        self._soon: Optional[float] = None      # the speed the car will have (soon_cm_s)
        self._level()

    def _level(self) -> None:
        """No climb, and nothing that the ground takes. The battery is remembered as it is known now: a climb goes
        back to it."""
        self._takes, self._climb_s = 0.0, None  # the throttle (%) that the ground takes, and for how long the car climbs
        self._behind = 0.0                      # ...by what share it is slower than the speed asked for shows by now
        self._worth = self.shared, dict(self.own)           # the battery, as it was known before

    def _asked_at(self, t: float) -> float:
        """The speed (cm/s) of the command in force at t."""
        return next((cm_s for since, cm_s in reversed(self._asked) if since <= t), self._asked[0][1])

    def soon_cm_s(self, t: float, dt: float, speed: CarSpeed) -> float:
        """The car's mean speed over the STEER_LAG_S after this frame's picture, dt after the last one: as measured,
        and as much more as the speed asked for lately is still to give. Once per frame, before its command.

            nothing was asked for yet: the measured speed
            model: the speed that what was asked for gives the car by now (ANSWER_S late, time constant MOTOR_S)
            shown: how much of the model CarSpeed shows by now, which is SMOOTH_S behind it
            go on with the model over the next STEER_LAG_S, by what was already asked for, and take its mean there
            the answer: the measured speed, and as much more as that mean is above shown
        """
        if not self._asked:
            self._model = self._shown = speed.cm_s
            self._soon = speed.cm_s
            return speed.cm_s
        while len(self._asked) > 1 and self._asked[1][0] <= t - dt - ANSWER_S:
            self._asked.popleft()
        dt = min(dt, GAP_MAX_S)
        self._model += min(1.0, dt / MOTOR_S) * (self._asked_at(t - ANSWER_S) - self._model)
        self._shown += min(1.0, dt / SMOOTH_S) * (self._model - self._shown)
        soon, way, step = self._model, 0.0, STEER_LAG_S / SOON_STEPS
        for k in range(1, SOON_STEPS + 1):
            soon += step / MOTOR_S * (self._asked_at(t - ANSWER_S + k * step) - soon)
            way += soon * step
        self._soon = max(0.0, speed.cm_s + way / STEER_LAG_S - self._shown)
        return self._soon

    def _throttle_for(self, cm_s: float, side: int) -> float:
        """The table read backwards: the throttle (%) of this speed, straight on or at full lock to side."""
        if side not in self._tables:
            wheel = 50.0 + 50.0 * side
            self._tables[side] = np.array([travel_cm_s(Command(wheel, pct), self.params) for pct in PCT])
        return float(np.interp(cm_s, self._tables[side], PCT))

    def learn(self, t: float, dt: float, speed: CarSpeed) -> None:
        """This frame's speed against the throttle sent a moment ago.

            find the throttle that the car answers by now: the one sent DELAY_S ago (none yet: nothing to learn)
            it is for another way of driving (the road, a lock to either side), or a stop, or the speed was not seen
                for CLIMB_BLIND_S: whatever climb there was is over
            gas: how much of that throttle the speed shows by now (time constant TAU_S)
            the speed was not seen, the throttle is a stop, or this way of driving is too new: nothing to learn
            worth: the table's throttle for the speed that was seen, less gas
            error: how much more that is than what is known of the battery
            the ground takes the throttle (_climbs), or gas changed within STEADY_S: that says nothing of the battery
            else what is known of the battery goes toward worth, quickly in the first seconds, slowly later:
                most of the error (ERROR_MAX at most) for all ways of driving, the rest (OWN_SHARE) for this one alone
        """
        while self._sent and self._sent[0][0] <= t - DELAY_S:
            self._late = self._sent.popleft()
        if self._late is None:
            return
        _, sent, side = self._late
        self._side_s = self._side_s + dt if side == self._side else 0.0
        self._blind_s = 0.0 if speed.seen else self._blind_s + dt
        if side != self._side or sent <= 0 or self._blind_s > CLIMB_BLIND_S:
            self._level()
        self._side = side
        self._gas += min(1.0, dt / TAU_S) * (sent - self._gas)
        self._were.append((t, self._gas))
        while len(self._were) > 1 and self._were[1][0] <= t - STEADY_S:
            self._were.popleft()
        steady = t - self._were[0][0] >= STEADY_S and all(abs(gas - self._gas) <= STEADY for _, gas in self._were)
        if not speed.seen or sent <= 0 or self._side_s < LOCK_SETTLED_S:
            return
        worth = self._throttle_for(max(0.0, speed.cm_s), side) - self._gas
        error = worth - (self.shared + self.own[side])
        if self._climbs(dt, -error, speed) or not steady:
            return
        error = max(-ERROR_MAX, min(ERROR_MAX, error))
        self._learned_s += dt
        part = min(1.0, dt / min(LONG_S, FIRST_S + self._learned_s)) * error
        self.shared = max(-TRIM[1], min(-TRIM[0], self.shared + (1 - OWN_SHARE) * part))
        # no more than the throttle is moved for: what a car held by hand taught it beyond that had to be learned back
        # first, and a car held for 40 s was too fast for 20 s after it was let go (simulated, 2026-12-25)
        worth = self.shared + self.own[side] + OWN_SHARE * part
        self.own[side] = max(-TRIM[1], min(-TRIM[0], worth)) - self.shared

    def _climbs(self, dt: float, takes: float, speed: CarSpeed) -> bool:
        """With speed_hold_climb: whether something slows the car that is not its battery. takes is how much throttle
        (%) the car gets and does not show in its speed, the battery counted in.

            off, or the battery is not known yet: no
            the newest command is for another lock, or for the road again: only say whether a climb was going on
            smooth takes over the last frames, and see by what share the car is slower than it should show by now
            a climb goes on until the ground takes CLIMB_TO or less; count how long it lasts
            it begins where the ground takes more than CLIMB_FROM and the car has not even CLIMB_SHARE of that speed:
                the battery is then again what it was before the ground took any
            no climb, and the ground takes little: remember the battery as it is known now
            the answer: a climb goes on, and has not lasted longer than CLIMB_S
        """
        if self.params.speed_hold_climb <= 0 or self._learned_s < BATTERY_S:
            return False
        if self._sent and self._sent[-1][2] != self._side:
            return self._climb_s is not None    # the wheels turn already: this is neither the lock's speed nor the road's
        self._takes += min(1.0, dt / CLIMB_SMOOTH_S) * (max(0.0, takes) - self._takes)
        self._behind = 1.0 - speed.cm_s / self._shown if self._shown > 0 else 0.0
        if self._climb_s is not None:
            self._climb_s = self._climb_s + dt if self._takes > CLIMB_TO else None
        elif self._takes > CLIMB_FROM and self._behind > 1.0 - CLIMB_SHARE:
            self._climb_s = 0.0
            self.shared, self.own = self._worth[0], dict(self._worth[1])    # the climb's first centimeters are no battery
        elif self._takes <= CLIMB_TO:
            self._worth = self.shared, dict(self.own)
        return self._climb_s is not None and self._climb_s <= CLIMB_S

    def _climb(self, side: int) -> float:
        """...and the throttle (%) that it takes, for the road or the lock where it was seen."""
        if self._climb_s is None or self._climb_s > CLIMB_S or side != self._side:
            return 0.0
        return min(self.params.speed_hold_climb, self._takes) * max(0.0, min(1.0, self._behind / CLIMB_EASE))

    def _push(self, side: int) -> float:
        """% more throttle than the battery takes. With speed_hold_gain: more while the car will be slower than asked
        for, less while faster, but not at full lock: the right circle gets wider with the speed, and the U-turns have
        no room for that. With speed_hold_climb: what a climb takes."""
        climb = self._climb(side)
        if self.params.speed_hold_gain <= 0 or self._soon is None or side != 0:
            return climb
        push = max(PUSH[0], min(PUSH[1], self.params.speed_hold_gain * (self._asked[-1][1] - self._soon)))
        return max(push, climb) if climb > 0 else push

    def command(self, t: float, cmd: Command) -> Command:
        """The command that goes to the car for the controller's cmd.

            faster than speed_max, on a long straight (straight_speed): that teaches nothing about the battery. The table
                ends at 16 %, and the floor's speed reads low there: 24 cm/s for 32 (run 20261227_122811, filmed)
            note the speed that is asked for (soon_cm_s goes by it)
            a stop, or a way back: it goes out as it is
            else its throttle, moved for the battery (trim) and for the speed that is missing (_push)
            the nearest throttle byte is sent; what that rounds off goes into the next frame's
            note what was sent (learn compares the speed with it)
        """
        side = lock_side(cmd.wheel)
        if side == 0 and self.params.straight_speed > 0 and cmd.speed > self.params.speed_max:
            self._were.clear()                  # (straight_speed: learn waits until this throttle is over)
        self._asked.append((t, travel_cm_s(cmd, self.params)))
        if speed_to_byte(cmd.speed) <= THROTTLE_STOP_BYTE:
            self._rounding = 0.0
            self._sent.append((t, 0.0, side))
            return cmd
        # one byte is 0.84 % of throttle, and near 8 % that is 5-9 cm/s: between two bytes the car gets now the
        # one, now the other (what one frame rounded off, the next one gets)
        speed = max(0.0, cmd.speed + self.trim(side) + self._push(side))
        exact = SPEED_FLOOR_BYTE + speed * (SPEED_MAX_BYTE - SPEED_FLOOR_BYTE) / SPEED_MAX + self._rounding
        byte = max(SPEED_FLOOR_BYTE, min(SPEED_MAX_BYTE, round(exact)))
        self._rounding = max(-0.5, min(0.5, exact - byte))
        out = Command(cmd.wheel, byte_to_speed(byte))
        self._sent.append((t, out.speed, side))
        return out
