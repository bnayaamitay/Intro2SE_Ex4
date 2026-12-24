"""
Ceiling lamps mirrored in the glossy floor.

In a hallway with rows of ceiling lamps (run 20261223_230502) each lamp mirrors in the glossy
marker of the road's lines: there the black line takes the colour of the paper, and a line looks
broken (driver/lines.py mend_lines).

The floor is a flat mirror. The ray from the camera, h above the floor, to the floor point P goes
on up and meets the ceiling, H above the floor, at

    L = C + (P - C) * (h + H) / h          C: the camera's ground point

so P shows a lamp if L is on one. The lamps are rectangles in two rows along the hallway
(lamp_heading_deg), lamp_rows_cm apart, one on each side of the line through `origin` in that
direction; along it they repeat every lamp_step_cm, with one of each row abreast of the origin.

The marker is not a flat mirror. Seen from 3 cm above, the ray meets the paper at 10-15 degrees, and
where the paper leans 1 degree along the view the ray goes up 2 degrees steeper or flatter: a third
nearer or farther on the ceiling. So a lamp's image is a streak along the view, as the sun's on the
sea: with lamp_rough_deg > 0 each floor point mirrors the ceiling with the slopes of a rough surface.
"""

from __future__ import annotations

import math

import numpy as np

from sim.params import SimParams

SOFT_CM = 15.0      # a lamp's edge on the ceiling: from dark to full over this much (chosen, not
                    # measured: the diffuser's rim and the marker's uneven surface blur the image)
SLOPES = np.linspace(-2.0, 2.0, 9)      # of the rough surface along the view, in lamp_rough_deg...
SHARES = np.exp(-SLOPES ** 2 / 2) / np.exp(-SLOPES ** 2 / 2).sum()     # ...and how much of it leans so
FLATTEST = 0.02     # a ray flatter than this (1 deg) meets a wall, not the ceiling
BRIGHT = 3.0        # a lamp is far brighter than the paper: ink that mirrors one with a third of its
                    # surface looks like the paper (chosen, with the sizes in params/sim_hallway.json)


def lamp_strength(x: np.ndarray, y: np.ndarray, cam_xy, cam_height_cm: float, sim: SimParams,
                  origin_cm=(0.0, 0.0)) -> np.ndarray:
    """How strongly the floor points (x, y) (world cm) mirror a lamp, 0..1, as seen by a camera
    cam_height_cm above the ground point cam_xy. float32 arrays in, float32 out."""
    cx, cy = float(cam_xy[0]), float(cam_xy[1])
    dx, dy = np.asarray(x, np.float32) - np.float32(cx), np.asarray(y, np.float32) - np.float32(cy)
    if sim.lamp_rough_deg <= 0:
        k = np.float32((cam_height_cm + sim.lamp_height_cm) / cam_height_cm)
        return _on_a_lamp(dx * k + np.float32(cx - origin_cm[0]), dy * k + np.float32(cy - origin_cm[1]), sim)
    d, total = np.hypot(dx, dy), np.zeros_like(dx)
    for slope, share in zip(SLOPES, SHARES):
        lean = np.float32(math.tan(2 * math.radians(slope * sim.lamp_rough_deg)))
        up = cam_height_cm + d * lean                           # the ray leaves the floor at atan(up / down)
        down = np.maximum(d - cam_height_cm * lean, 0)
        seen = up > d * np.float32(FLATTEST)
        k = 1 + np.float32(sim.lamp_height_cm) * down / np.where(seen, up, 1) / np.maximum(d, np.float32(1e-3))
        total += np.float32(share) * seen * _on_a_lamp(dx * k + np.float32(cx - origin_cm[0]),
                                                       dy * k + np.float32(cy - origin_cm[1]), sim)
    return np.minimum(total * np.float32(BRIGHT), 1, out=total)


def _on_a_lamp(lx: np.ndarray, ly: np.ndarray, sim: SimParams) -> np.ndarray:
    """How much of a lamp is at these ceiling points (cm from the origin), 0..1."""
    a = math.radians(sim.lamp_heading_deg)
    c, s = np.float32(math.cos(a)), np.float32(math.sin(a))
    along, across = lx * c + ly * s, ly * c - lx * s
    step = np.float32(sim.lamp_step_cm)
    along -= step * np.rint(along / step)                       # from the nearest lamp's middle
    across = np.abs(across) - np.float32(sim.lamp_rows_cm / 2)  # from the nearer row's middle

    def inside(offset, size):
        edge = (np.float32(size / 2) - np.abs(offset)) * np.float32(1 / SOFT_CM) + np.float32(0.5)
        return np.clip(edge, 0, 1, out=edge)

    return inside(along, sim.lamp_length_cm) * inside(across, sim.lamp_width_cm)
