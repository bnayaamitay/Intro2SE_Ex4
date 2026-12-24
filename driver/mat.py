"""
The mat's own color: a line counts only where the mat is around it.

The real mat is pink and lies on grey tiles, and the joints between the tiles are thin dark lines like
the road's. Run 20261224_112719, 256.4 s, after two clean laps: deep in the right U-turn the camera
looked over the mat's corner at the floor. The joint of two tiles lay straight ahead, broken into short
pieces: a dashed road, straight on. The turn ended after 98 of its 160 degrees and the car followed the
joint off the mat. In 16 drives (2026-12-22 to 24) one in six thin lines up to 28 cm ahead lay on the
floor, and in one frame in five the floor filled the patch in front of the car that the road's color is
taken from, so the floor passed for the road.

So the color is learned where the road is surely seen (both edges), and kept until the car is driven by
hand (Driver.forget_motion): it may have been carried to another track. A road that has none (white, black,
grey) cannot be told from the floor this way: nothing changes there.
"""

from __future__ import annotations

import math
from typing import List, Optional, Tuple

import numpy as np

from driver.lane import Confidence
from driver.lines import color_of, color_share, colors_of, find_lines, surface_color
from driver.params import Params

COLORED = 0.065       # a road has a color of its own from this far off grey (color_of). The patch in front of the
                      # car, 2544 frames of 16 drives: the mat 0.08-0.19, the floor 0.00-0.05, 13 frames between
SAME = 0.5            # a patch is the mat with at least this share of the kept color, and at most 1 / SAME of it...
HUE_DEG = 22.0        # ...when its hue is this near to the kept one's too. In 31,335 frames of 18 drives the mat's was
                      # at most 16 deg off, and it was 0.5 to 1.6 times as strong. Brown wood is 30-34 deg off a
                      # pink: taken for a light pink mat (board:2000), it had more of its color than the mat itself.
                      # Something red (a shoe, fingers over the lens) has the hue, but is 2-4 times as strong
ODD_FRAMES = 10       # the hue, but not the strength, for so many frames in a row (no such frame in those drives):
                      # not a hand that passes by but the mat in quite another light. Its color is learned again
RATE = 0.2            # how fast the kept color follows the mat's (about 5 frames): the light changes along a lap
LEARN_FRAMES = 30     # so many frames with both edges, one after the other, agree on the color (2 s of driving). On
                      # the pink mat 99 % of those frames do. On a dark mat with white lines (a video of 2026-11-08)
                      # the light tinted the patch in 8 of 21, five of them in a row: learned from those, the wrong
                      # color hid the lines in 60 % of the video
NEAR_CM = 13.0        # the mat's pixels up to this far into the view tell its color past its corner...
NEAR_STEP = 4         # ...every 4th pixel of every 4th row
NEAR_MIN = 30         # ...at least this many
NEAR_SHARE = 0.6      # ...with this share of its color, in its hue
NEAR_DARK = 0.35      # ...and no darker than this part of the road before: not a line


def _same_hue(colors: np.ndarray, kept: np.ndarray) -> np.ndarray:
    """Which of (N, 2) colors (color_of) are the kept one, strong or weak."""
    return colors @ kept >= math.cos(math.radians(HUE_DEG)) * np.hypot(colors[:, 0], colors[:, 1]) * np.hypot(*kept)


class MatColor:
    def __init__(self, params: Params):
        self.params = params
        self.color: Optional[np.ndarray] = None    # the mat's (color_of); None: not known, or it has none
        self.road = np.zeros(3)                     # its B, G and R in this frame's light
        self._patch = np.zeros(3)
        self._seen: List[np.ndarray] = []           # the colors of the last frames with both edges, while they agree
        self._odd = 0                               # the frames so far of the mat's hue, but too weak or too strong

    def forget(self) -> None:
        """Another road, perhaps."""
        self.color, self._odd = None, 0
        self._seen.clear()

    def lines(self, bev: np.ndarray, valid: np.ndarray) -> Optional[Tuple[np.ndarray, np.ndarray]]:
        """This view's lines on the mat (as lines.find_lines gives them); None while its color is not known:
        each finder then looks for itself."""
        self._patch = surface_color(bev, valid, self.params)
        if self.color is None:
            return None
        color, share = color_of(self._patch), color_share(self._patch[None], self.color)[0]
        colored = np.hypot(*color) >= COLORED
        hue = colored and _same_hue(color[None], self.color)[0]
        same = hue and SAME <= share <= 1 / SAME
        self._odd = self._odd + 1 if hue and not same else 0
        if self._odd >= ODD_FRAMES:
            self.forget()
            return None
        if same:
            self.color = self.color + RATE * (color - self.color)
            self.road = self._patch
        else:
            near = self._mat_nearby(bev, valid)
            if near is not None:
                self.road = near
            elif colored and share >= SAME:     # nothing of the mat in view: a floor, or another light on the mat.
                self.road = self._patch         # It teaches nothing, but the lines are looked for in its light
        return find_lines(bev, valid, self.params, self.road, self.color)

    def learn(self, confidence: Confidence) -> None:
        """After each frame's lane: with both edges in view the patch in front of the car is the road's."""
        if self.color is not None or confidence != Confidence.BOTH_EDGES:
            return
        color = color_of(self._patch)
        if np.hypot(*color) < COLORED:
            self._seen.clear()
            return
        if self._seen:
            mean = np.mean(self._seen, axis=0)
            if np.hypot(*(color - mean)) > (1 - SAME) * np.hypot(*mean):
                self._seen.clear()
        self._seen.append(color)
        if len(self._seen) >= LEARN_FRAMES:
            self.color, self.road = np.mean(self._seen, axis=0), self._patch

    def _mat_nearby(self, bev: np.ndarray, valid: np.ndarray) -> Optional[np.ndarray]:
        """The mat's B, G and R from its own pixels near the car, when the patch shows the floor."""
        rows = int(NEAR_CM * self.params.bev_px_per_cm)
        pixels = bev[-rows::NEAR_STEP, ::NEAR_STEP][valid[-rows::NEAR_STEP, ::NEAR_STEP]].astype(np.float64)
        on = ((color_share(pixels, self.color) >= NEAR_SHARE) & _same_hue(colors_of(pixels), self.color)
              & (pixels.sum(axis=1) >= NEAR_DARK * self.road.sum()))
        return np.median(pixels[on], axis=0) if np.count_nonzero(on) >= NEAR_MIN else None
