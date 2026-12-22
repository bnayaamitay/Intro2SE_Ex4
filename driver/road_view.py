"""What the overlay draws of the road a driver believes in."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict

import numpy as np


@dataclass
class RoadView:
    left: np.ndarray                 # (N, 2) the road's left border, pixels, near to far
    right: np.ndarray                # (N, 2) its right border, the same samples
    seen: np.ndarray                 # (N,) True where this frame's lines support the sample
    points: Dict[str, np.ndarray] = field(default_factory=dict)   # "left", "right", "dash" -> (M, 2) pixels
    state: str = "LOST"              # SEEN, MEMORY, a recovery step (REWIND, BACK, SEARCH, WAIT) or LOST

    @staticmethod
    def empty(state: str = "LOST") -> "RoadView":
        none = np.zeros((0, 2))
        return RoadView(none, none, np.zeros(0, bool), {k: none for k in ("left", "right", "dash")}, state)
