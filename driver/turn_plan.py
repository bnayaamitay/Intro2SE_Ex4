"""
When to lock the wheel for a corner, and when to let it go before a U-turn: the car's own full-lock
circle, laid on the road ahead.

The car turns a corner at full lock, on a circle whose size it cannot choose (16.4 cm to the left on
the mat, the road's own bends are tighter). So where it comes out of the corner is settled where the
lock begins. The line across the road says how far the corner is, but not at what angle the car comes
to it, and on the real mat it was often seen late: in 8 of 32 left locks of ten drives (2026-12-22/23)
the lock came 1.5-8 cm too late, the line first read at 11-15 cm.

`lock_end` answers from the whole path: a lock begun now, how far beside the road's center does it
end? The answer grows by about 1 cm for every cm driven, from the inner side of the next road to its
outer side; `LockPlan` follows it over the frames and says when it reaches the wanted place. Checked
against the phone's view of the real car at the second left corner: 0.3, -0.5 and -1.2 cm predicted at
the lock's start, -1.1, -0.4 and -1.3 cm where the car came out. At the first one the path's far end
was up to 2 cm off either way.
"""

from __future__ import annotations

import math
from typing import List, Optional, Tuple

import numpy as np

from core import car_specs
from driver.params import Params

FULL_DEG = 90.0         # a U-turn's offset is judged where it has turned this much: beyond, going on
                        # straight no longer moves the circle across the road
MIN_TURN_DEG = 75.0     # a path that bends less than this has no corner in view (or not all of it)
MIN_POINTS = 8          # a path shorter than this (4 cm) says nothing
STEER_LAG_S = 0.25      # from a picture to half the turn rate it commands (56 locks, 2026-12-22/23):
                        # the car drives on straight that long
SIGHTINGS = 5           # so many frames must agree before a lock begins on the path's word...
MATCH_CM = 2.0          # ...each within this of where the car's motion puts the last ones
GAIN = 0.4              # how far one frame moves the estimate
MISSES = 3              # frames in a row that disagree start the estimate over (from the last one)
BLIND_FRAMES = 12       # ...and so many without any answer drop it
LATE_CM = 3.5           # a corner first understood this far past the wanted place is not believed: both
                        # false ones in those ten drives appeared at once 6-8 cm to the outer side
# An island's tip is believed once the car has driven this far with it in view: for a left lock or a tip the
# car has passed to be a U-turn's, and for the way into a U-turn (UturnApproach) to end a turn. In ten
# drives of 2026-12-22/23 it was 2.9-28 cm for the true ones (in the turn before the U-turn 5-16.5) and
# 1.1 cm at most for the false ones: the second left corner's inner edge at the lens's dark corner (144744,
# 261.4 s; 230502, 62.6 s), two lines cut off by the view's side in the first right turn (144744, 223.7 s).
# At a right lock any tip still ahead does (a real U-turn's was seen in 4 frames, run 20261222_190012). A
# way and not a time or a number of frames: a faster car or a slower computer sees less of the same tip
TIP_SEEN_CM = 2.0
# The way out of a turn into a U-turn the other way (UturnApproach), measured on three filmed drives
APPROACH_FAR_CM = 16.0  # the lane's heading is the road's before the U-turn while the island's tip is this
                        # far ahead of the rear axle (-7 to +9 deg off, median -1); nearer, the lane bends
                        # into the U-turn (8 deg off, up to 15)
APPROACH_PULL_DEG = 4.0 # ...but on the median it is pulled into the U-turn even there: the direction got from
                        # it was 4 deg off on those drives (-3 to +8), 5-8 deg on the simulated mat
APPROACH_SIGHTINGS = 5  # so many headings before their median counts
APPROACH_TURN_DEG = 45.0    # a heading by which the whole turn is less than this is not the next road's: it is
                        # the old road's, still straight ahead, or a wrong one (-76 deg in a right turn, 144744)
APPROACH_GAIN = 0.4     # how far one sighting of the tip moves the car's place beside the island
APPROACH_PAST_DEG = 12.0    # the turn goes on past straight ahead by this much at most: over the 5 cm that are
                        # left it moves the car 1-2 cm, about as much as the island's place may be wrong
APPROACH_SHORT_DEG = 10.0   # ...and never ends more than this short of it
UTURN_TIP_CM = 5.0      # the U-turn's circle begins when the tip is this far ahead of the rear axle


def lock_radius_cm(side: int, params: Params) -> float:
    """The rear axle's circle at full lock to side (+1 right, -1 left)."""
    lock = params.max_steer_deg if side > 0 else params.max_steer_left_deg
    share = car_specs.MAT_STEER_SHARE if params.on_mat else 1.0
    return params.wheelbase_cm / math.tan(math.radians(lock * share))


def lock_end(path, side: int, lag_cm: float, params: Params) -> Optional[float]:
    """A full lock to side begun now, after lag_cm straight on: how far (cm) from the road's center the
    rear axle is once it has turned as far as the road does (FULL_DEG at most), + = to the corner's
    outer side. None when the path shows no such corner."""
    if path is None or len(path.xy) < MIN_POINTS:
        return None
    xy, back = path.xy, params.camera_to_rear_axle_cm
    bend = np.degrees(path.heading_at(path.s)) * side        # how far the road has turned to side, from the car
    ahead = xy[:, 1] > -back - 1.0
    if not ahead.any():
        return None
    turn = min(FULL_DEG, float(bend[ahead].max()))
    if turn < MIN_TURN_DEG:
        return None
    a, r = math.radians(turn), lock_radius_cm(side, params)
    x, y = side * r * (1 - math.cos(a)), -back + lag_cm + r * math.sin(a)
    k = int(np.argmax(ahead & (bend >= turn - 1e-6)))        # where the road first points that way
    return float(side * ((y - xy[k, 1]) * math.sin(side * a) - (x - xy[k, 0]) * math.cos(a)))


class LockPlan:
    """The predicted end of a lock to one side, followed over the frames."""

    def __init__(self):
        self.clear()

    def clear(self) -> None:
        self.end_cm: Optional[float] = None     # where a lock begun now would end (lock_end), None = no corner
        self.sightings = 0                      # frames that agree on it
        self._misses = 0

    def update(self, seen_cm: Optional[float], driven_cm: float) -> None:
        """This frame's lock_end (None: no corner in view), driven_cm after the last frame's."""
        if self.end_cm is not None:
            self.end_cm += driven_cm
        if seen_cm is None:
            self._misses += 1
            if self._misses >= BLIND_FRAMES:
                self.clear()
        elif self.end_cm is not None and abs(seen_cm - self.end_cm) <= MATCH_CM:
            self.end_cm += GAIN * (seen_cm - self.end_cm)
            self.sightings, self._misses = self.sightings + 1, 0
        else:
            self._misses += 1
            if self.end_cm is None or self._misses >= MISSES:
                self.end_cm, self.sightings, self._misses = seen_cm, 1, 0

    def ready(self, wanted_cm: float) -> bool:
        """Lock now: enough frames, the last one too, agree that it ends at wanted_cm or past it."""
        return (self.end_cm is not None and self.sightings >= SIGHTINGS and self._misses == 0
                and wanted_cm <= self.end_cm <= wanted_cm + LATE_CM)


class UturnApproach:
    """The way out of a turn into a U-turn the other way: where that U-turn's circle would lie if this
    turn ended now. The circle fills both roads, so its center belongs on the island's axis; the car
    has to come in one radius beside it. The road's direction is read from the lane while the tip is
    far ahead, and from then on follows the turn the camera measured. The car's place beside the island
    comes from the tip, and between its sightings from this turn's own circle."""

    def __init__(self, side: int, params: Params):
        self.side = side                            # the U-turn's, +1 right, -1 left
        self.past_deg: Optional[float] = None       # the nose past the road's direction, away from the island
        self.center_cm: Optional[float] = None      # the circle's center beside the axis, + = away from the island
        self._ways: List[float] = []                # the road's direction, from where the nose was at the turn's start
        self._seen_cm, self._held_cm = 0.0, 0.0     # driven with the tip in view: in all, and by the last frame
        self._turned = 0.0
        self._at: Optional[Tuple[float, float]] = None      # the rear axle: beside the axis, before the tip (cm)
        self._radius_cm, self._turn_cm = lock_radius_cm(side, params), lock_radius_cm(-side, params)
        self._back_cm = params.camera_to_rear_axle_cm

    @property
    def ready(self) -> bool:
        return len(self._ways) >= APPROACH_SIGHTINGS and self._seen_cm >= TIP_SEEN_CM

    @property
    def tip_cm(self) -> float:
        """How far ahead of the rear axle the tip is, along the road (once ready)."""
        return self._at[1]

    def update(self, heading_deg: Optional[float], turned_deg: float, apex: Optional[Tuple[float, float]],
               seen_cm: float) -> None:
        """This frame's lane heading (+ = right, None = no lane), how far this turn has turned the car,
        the island's tip (lateral, forward of the lens; None = not in view) and how far the car drove with it
        in view (it starts over when the tip was lost and is seen again: the stretches are added up)."""
        self._seen_cm += seen_cm - self._held_cm if seen_cm >= self._held_cm else seen_cm    # less: seen anew
        self._held_cm = seen_cm
        if apex is not None and heading_deg is not None:
            way = self.side * heading_deg - APPROACH_PULL_DEG - turned_deg
            past = math.radians((float(np.median(self._ways)) if self._ways else way) + turned_deg)
            if way <= -APPROACH_TURN_DEG and self._beside(apex, past)[1] >= APPROACH_FAR_CM:
                self._ways.append(way)
        if not self.ready:
            return
        self.past_deg = float(np.median(self._ways)) + turned_deg
        past, was = math.radians(self.past_deg), math.radians(self.past_deg - (turned_deg - self._turned))
        self._turned = turned_deg
        if self._at is not None:
            self._at = (self._at[0] + self._turn_cm * (math.cos(was) - math.cos(past)),
                        self._at[1] - self._turn_cm * (math.sin(past) - math.sin(was)))
        if apex is not None:
            seen = self._beside(apex, past)
            self._at = seen if self._at is None else (self._at[0] + APPROACH_GAIN * (seen[0] - self._at[0]),
                                                      self._at[1] + APPROACH_GAIN * (seen[1] - self._at[1]))
        x, y = self._at
        # where the U-turn begins after going straight on, and its circle's center from there
        self.center_cm = x + max(0.0, y - UTURN_TIP_CM) * math.sin(past) - self._radius_cm * math.cos(past)

    def _beside(self, apex: Tuple[float, float], past: float) -> Tuple[float, float]:
        """The rear axle's place from the tip's: beside the island's axis and before its tip (cm)."""
        lateral, ahead = self.side * apex[0], apex[1] + self._back_cm
        return (lateral * math.cos(past) - ahead * math.sin(past), lateral * math.sin(past) + ahead * math.cos(past))

    def fits(self) -> bool:
        """End the turn now: the circle fits around the island, or the nose is as far past as it may be."""
        return (self.ready and self.past_deg >= -APPROACH_SHORT_DEG
                and (self.center_cm >= 0.0 or self.past_deg >= APPROACH_PAST_DEG))
