"""
The simple driver's parameters: few, and each with a physical unit.

The bird's-eye view, the line threshold, the dash shape test and the recovery ladder keep
their values in driver/params.py (Params); these are the new driver's own.
"""

from __future__ import annotations

from dataclasses import dataclass

from core.car_specs import CAMERA_DELAY_S


@dataclass
class SimpleParams:
    # --- the road ---
    road_width_cm: float = 12.0        # line to line at the start (the pink mat: 11-13 cm); then measured
    width_min_cm: float = 8.0          # a measured width is kept within these bounds
    width_max_cm: float = 28.0
    width_window: int = 15             # the kept width is the median of this many recent measurements
    width_min_overlap_cm: float = 4.0  # both edges must share this much forward distance to measure
    width_min_edge_cm: float = 8.0     # ... and each must span this much (a lone dash taken for an edge does not)
    dash_offset_cm: float = 0.0        # the dashes are this far right of the center (pink mat: centered;
                                       # the white sheet: about 0.8)
    # --- stage 2: one path ---
    edge_weight: float = 1.0           # fit weight of an edge's center estimate
    dash_weight: float = 1.0           # fit weight of a dash's center estimate
    outlier_cm: float = 3.0            # estimates farther than this from the first fit are dropped
    curve_min_span_cm: float = 6.0     # width.py: edge points spanning less forward distance fit a straight line
    step_cm: float = 1.0               # the walk along the road moves this much per step
    reach_cm: float = 3.0              # ... and takes the center estimates this near its next point
                                       # (below half the 18 cm between a U-turn's legs on the mat)
    min_radius_cm: float = 5.0         # ... turning no tighter than this (the mat's tightest center
                                       # radius is about 6 cm, 2026-12-15)
    gap_cm: float = 4.0                # ... and stops after this much road without any estimate
                                       # (about one dash gap)
    max_length_cm: float = 60.0        # ... or at this length
    max_turn_deg: float = 0.0          # ... or after turning this much in all (0 = no limit): no road in view
                                       # turns more than a hairpin (180); the classic driver sets 180 (#50)
    # --- stage 3: one memory ---
    memory_cm: float = 30.0            # a carried sample is forgotten after this much driving
    memory_weight: float = 0.5         # weight of a fresh carried sample (falls linearly to 0 at memory_cm)
    delay_s: float = CAMERA_DELAY_S    # camera delay (measured): the path is moved ahead by this much driving
    # --- stage 4: control ---
    lookahead_cm: float = 12.0         # distance of the steering point from the camera
    lateral_accel_cm_s2: float = 20.0  # sideways acceleration limit on the path ahead
    far_cm: float = 30.0               # the far point (blue): this far along the road from the camera.
                                       # The speed keeps the curvature up to it below the limit, so the
                                       # car slows before a corner, not in it. At the 30 % cap (53 cm/s)
                                       # the command lands about 0.18 s after its frame, 10 cm; the rest
                                       # is for coasting down (no brakes). A first value (2026-12-20):
                                       # tune once the coast-down is measured on the tiles.
    reach_s: float = 0.5               # the car takes at least this long to reach the end of the path
    min_speed: float = 5.0             # % while a path is followed: about 4 cm/s, it crawls (core/car_specs.py
                                       # SPEED_TABLE: the motor breaks free only at 8 %, 20 cm/s)
    max_speed: float = 30.0            # % cap: 53 cm/s. The camera sees about 50 cm ahead and the
                                       # command lands about 0.18 s after the frame (16 cm at 91 cm/s),
                                       # and the car has no brakes: on the mat replays (2026-12-20,
                                       # car_20261216_19*) the driver asked 86-100 % for a tenth of the
                                       # frames once the speed table reached 100 %. Raise it step by
                                       # step (40, 50 %) once 30 % holds the real track.
