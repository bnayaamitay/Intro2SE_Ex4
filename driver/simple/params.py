"""
The parameters of the path along the road (perception.py): few, and each with a physical unit.

The bird's-eye view, the line threshold and the dash shape test keep their values in
driver/params.py (Params).
"""

from __future__ import annotations

from dataclasses import dataclass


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
                                       # turns more than a hairpin (180); the driver sets path_max_turn_deg
    # --- stage 3: one memory ---
    memory_cm: float = 30.0            # a carried sample is forgotten after this much driving
    memory_weight: float = 0.5         # weight of a fresh carried sample (falls linearly to 0 at memory_cm)
