"""What the overlay draws of the road the driver believes in."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class RoadView:
    left: np.ndarray                 # (N, 2) the road's left border, pixels, near to far
    right: np.ndarray                # (N, 2) its right border, the same samples

    @staticmethod
    def empty() -> "RoadView":
        return RoadView(np.zeros((0, 2)), np.zeros((0, 2)))
