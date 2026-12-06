"""
The simulated car: a simple "bicycle" model, the same model the driver's pure
pursuit steering assumes.

    wheel 0..100  -> front-wheel angle (50 = straight, + right), turning at a
                     limited speed (a real servo is not instant)
    speed 0..100  -> target speed in cm/s; the car gets there gradually
                     (faster when slowing down). The driver never reverses;
                     manual driving may (ManualCommand, down to
                     -reverse_max_pct)

The car's position is its rear axle; heading follows the world convention of
sim/track.py (y down, a right turn increases the heading).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Union

import numpy as np

from core.controls import WHEEL_CENTER, WHEEL_MAX, Command
from sim.params import SimParams

SUBSTEPS = 4
REAR_OVERHANG_CM = 2.0          # body behind the rear axle (Claude's call)


@dataclass(frozen=True)
class ManualCommand:
    """A command from manual driving: like Command, but the speed may be negative
    (reverse). The car limits it to -reverse_max_pct .. 100."""
    wheel: float
    speed: float


@dataclass
class CarState:
    x: float
    y: float
    heading: float              # radians
    speed: float = 0.0          # cm/s
    steer_deg: float = 0.0      # front-wheel angle, + = right


class Car:
    def __init__(self, sim: SimParams, state: CarState, rng: np.random.Generator):
        self.p = sim
        self.state = state
        self.rng = rng
        self.steer_offset_deg = float(rng.uniform(-sim.steer_offset_max_deg, sim.steer_offset_max_deg))

    def step(self, cmd: Union[Command, ManualCommand], dt: float) -> CarState:
        """Move the car for dt seconds under command cmd."""
        p, s = self.p, self.state
        half = WHEEL_MAX - WHEEL_CENTER
        target_steer = (cmd.wheel - WHEEL_CENTER) / half * p.max_steer_deg + self.steer_offset_deg
        noise = 1 + p.speed_noise * float(self.rng.standard_normal()) if p.speed_noise else 1.0
        pct = max(-p.reverse_max_pct, min(100.0, cmd.speed))
        target_speed = pct / 100 * p.max_speed_cm_s * noise
        h = dt / SUBSTEPS
        for _ in range(SUBSTEPS):
            max_move = p.steer_rate_deg_s * h
            s.steer_deg += max(-max_move, min(max_move, target_steer - s.steer_deg))
            speeding_up = abs(target_speed) > abs(s.speed) and target_speed * s.speed >= 0
            tau = p.speed_tau_up_s if speeding_up else p.speed_tau_down_s
            s.speed += (target_speed - s.speed) * (1 - math.exp(-h / tau))
            s.x += s.speed * math.cos(s.heading) * h
            s.y += s.speed * math.sin(s.heading) * h
            s.heading += s.speed * math.tan(math.radians(s.steer_deg)) / p.wheelbase_cm * h
        return s

    def footprint(self) -> np.ndarray:
        """The 4 corners of the car body in world cm (rear-left, rear-right, front-right, front-left)."""
        s, p = self.state, self.p
        fwd = np.array([math.cos(s.heading), math.sin(s.heading)])
        right = np.array([-fwd[1], fwd[0]])
        back, front, half_w = -REAR_OVERHANG_CM, p.car_length_cm - REAR_OVERHANG_CM, p.car_width_cm / 2
        base = np.array([s.x, s.y])
        return np.array([base + fwd * back - right * half_w, base + fwd * back + right * half_w,
                         base + fwd * front + right * half_w, base + fwd * front - right * half_w])
