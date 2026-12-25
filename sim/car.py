"""
The simulated car: a simple "bicycle" model, the same model the driver's pure
pursuit steering assumes.

    wheel 0..100  -> front-wheel angle (50 = straight, + right; full lock is wider
                     to the left, as measured), turning at a limited speed (a real
                     servo is not instant)
    speed 0..100  -> target speed in cm/s from the speed table measured on the
                     real car (core.car_specs.speed_cm_s, scaled by
                     max_speed_cm_s), applied speed_delay_s late; the car gets
                     there gradually (faster when slowing down). The driver never
                     reverses; manual driving may (ManualCommand, down to
                     -reverse_max_pct); with turn_slowdown, slower the more the
                     wheels are turned (core.car_specs.turn_speed_cm_s)

The car's position is its rear axle; heading follows the world convention of
sim/track.py (y down, a right turn increases the heading).
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from typing import Union

import numpy as np

from core import car_specs
from core.controls import Command, byte_to_speed, byte_to_wheel, speed_to_byte, wheel_to_byte
from sim.params import SimParams

SUBSTEPS = 4
REAR_OVERHANG_CM = car_specs.REAR_OVERHANG_CM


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
    def __init__(self, sim: SimParams, state: CarState, rng: np.random.Generator, surface: str = "tiles"):
        self.p = sim
        self.surface = surface              # what it drives on (core.car_specs.SURFACES; the track says)
        self.state = state
        self.rng = rng
        self.steer_offset_deg = float(rng.uniform(-sim.steer_offset_max_deg, sim.steer_offset_max_deg))
        self.t = 0.0                        # the car's own clock
        self._speeds: deque = deque()       # (time, speed command %), oldest first

    def _late_pct(self, pct: float) -> float:
        """The speed command from speed_delay_s ago (0 before the first one)."""
        self._speeds.append((self.t, pct))
        due = self.t - self.p.speed_delay_s + 1e-9
        while len(self._speeds) > 1 and self._speeds[1][0] <= due:
            self._speeds.popleft()
        return self._speeds[0][1] if self._speeds[0][0] <= due else 0.0

    def step(self, cmd: Union[Command, ManualCommand], dt: float) -> CarState:
        """Move the car for dt seconds under command cmd."""
        p, s = self.p, self.state
        grip = car_specs.MAT_STEER_SHARE if self.surface == "mat" else 1.0
        wheel = byte_to_wheel(wheel_to_byte(cmd.wheel)) if p.steer_bytes else cmd.wheel
        target_steer = grip * car_specs.steer_deg(wheel, p.max_steer_deg, p.max_steer_left_deg) + self.steer_offset_deg
        noise = 1 + p.speed_noise * float(self.rng.standard_normal()) if p.speed_noise else 1.0
        pct = self._late_pct(max(-p.reverse_max_pct, min(100.0, cmd.speed)))
        if p.throttle_bytes:
            pct = byte_to_speed(speed_to_byte(pct))
        if pct > 0:
            pct = max(0.0, pct + p.throttle_offset_pct)
        if p.speed_model == "linear":                        # the old model (sim.params.old_speed_params)
            straight = pct / 100 * p.max_speed_cm_s * noise
        else:
            straight = car_specs.speed_cm_s(pct, self.surface) * p.max_speed_cm_s / car_specs.MAX_SPEED_CM_S * noise
        h = dt / SUBSTEPS
        for _ in range(SUBSTEPS):
            max_move = p.steer_rate_deg_s * h
            s.steer_deg += max(-max_move, min(max_move, target_steer - s.steer_deg))
            target_speed = straight
            if p.turn_slowdown and straight != 0:
                v = car_specs.speed_cm_s(pct, self.surface)
                if v != 0:
                    target_speed = straight * car_specs.turn_speed_cm_s(
                        pct, s.steer_deg, p.max_steer_deg, p.max_steer_left_deg, self.surface) / v
            speeding_up = abs(target_speed) > abs(s.speed) and target_speed * s.speed >= 0
            tau = p.speed_tau_up_s if speeding_up else p.speed_tau_down_s
            s.speed += (target_speed - s.speed) * (1 - math.exp(-h / tau))
            s.x += s.speed * math.cos(s.heading) * h
            s.y += s.speed * math.sin(s.heading) * h
            s.heading += s.speed * math.tan(math.radians(s.steer_deg)) / p.wheelbase_cm * h
        self.t += dt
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
