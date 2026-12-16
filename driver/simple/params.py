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
    curve_min_span_cm: float = 6.0     # points spanning less forward distance fit a straight line
    # --- stage 3: one memory ---
    memory_cm: float = 30.0            # a carried sample is forgotten after this much driving
    memory_weight: float = 0.5         # weight of a fresh carried sample (falls linearly to 0 at memory_cm)
    delay_s: float = CAMERA_DELAY_S    # camera delay (measured): the path is moved ahead by this much driving
    # --- stage 4: control ---
    lookahead_cm: float = 12.0         # distance of the steering point from the camera
    lateral_accel_cm_s2: float = 20.0  # sideways acceleration limit on the path ahead
    preview_cm: float = 25.0           # how far ahead the curvature counts for the speed
    reach_s: float = 0.5               # the car takes at least this long to reach the end of the path
    min_speed: float = 5.0             # % while a path is followed: 2.6 cm/s, it crawls (core/car_specs.py
                                       # SPEED_TABLE at 0xFF; the same throttle byte as the old 25 %)
    max_speed: float = 100.0           # % cap
