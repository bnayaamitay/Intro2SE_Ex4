"""
All the numbers that describe the simulated car, camera and video, in one place.

The car and camera values start equal to what the driver assumes
(driver/params.py), and are replaced by measurements once we test the real car.
They can be saved to / loaded from a JSON file, like the driver's parameters.
"""

from __future__ import annotations

import dataclasses
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Union

from core import car_specs
from core.controls import FRAME_HEIGHT
from driver.params import Params, _check


@dataclass
class SimParams:
    # --- car (cm, degrees, seconds) ---
    wheelbase_cm: float = car_specs.WHEELBASE_CM
    max_steer_deg: float = car_specs.MAX_STEER_DEG     # full lock to the right
    max_steer_left_deg: float = car_specs.MAX_STEER_LEFT_DEG   # ... to the left (the car turns wider)
    turn_slowdown: bool = True          # slower in a turn, as measured (core.car_specs.turn_speed_cm_s)
    camera_to_rear_axle_cm: float = car_specs.CAMERA_TO_REAR_AXLE_CM
    steer_rate_deg_s: float = 300.0     # how fast the front wheels can turn
    steer_offset_max_deg: float = 1.5   # each race: wheels a little off straight at wheel 50
    max_speed_cm_s: float = car_specs.MAX_SPEED_CM_S   # speed at "speed 100 %": scales the measured
                                        # speed table (car_specs.speed_cm_s) and the camera's motion blur
    speed_model: str = "measured"       # "measured" (core.car_specs.speed_cm_s) or "linear": the old straight
                                        # line, speed % of max_speed_cm_s (see old_speed_params)
    throttle_offset_pct: float = 0.0    # the battery: the motor turns as if it got this much more throttle. The real car,
                                        # on the mat (2026-12-24): about 0 at the end of a long drive, 1 to 2 with a full one
    speed_delay_s: float = 0.5          # the speed part of a command reaches the motor this late (the steering does not wait)
    speed_tau_up_s: float = 0.8         # time constant when speeding up
    speed_tau_down_s: float = 0.4       # ... and when slowing down
    speed_noise: float = 0.03           # random part of the speed (fraction)
    throttle_bytes: bool = False        # the motor gets a whole throttle byte, as the car's does: 0.84 % a step
    steer_bytes: bool = False           # the steering too, and does not hear those around 0x80 (controls.STEERING_ANSWER)
    car_length_cm: float = car_specs.CAR_LENGTH_CM
    car_width_cm: float = car_specs.CAR_WIDTH_CM
    reverse_max_pct: float = 30.0       # fastest reverse command (manual, or the driver backing up), %

    # --- timing ---
    fps: float = car_specs.VIDEO_FPS
    video_delay_frames: int = 2         # camera -> driver: 0.1 s, with the command frame 0.15 s
                                        # (the car's camera: car_specs.CAMERA_DELAY_S, 105 ms)
    command_delay_frames: int = 1       # driver -> car
    race_seconds: float = 60.0

    # --- leaving the road ---
    off_track_penalty_laps: float = 0.25    # taken from the score for each exit
    return_limit_s: float = 5.0             # an exit this long ends the race (or the marshal puts the car back)
    back_on_road_s: float = 1.0             # an exit ends after this long back on the road

    # --- camera (same model as driver.params._estimated_calibration) ---
    cam_height_cm: float = car_specs.CAMERA_HEIGHT_CM
    focal_px: float = car_specs.FOCAL_PX
    horizon_row: float = car_specs.HORIZON_ROW
    cam_yaw_deg: float = 0.0            # + = the camera looks to the right of the car (its magnet mount)
    cam_roll_deg: float = 0.0           # + = it leans to the left (driver.camera.Mount.roll_deg)
    lens: bool = False                  # through the car's measured lens (core/camera_lens.json) instead of a
                                        # pinhole of focal_px; the driver gets the same lens and mount

    # --- drawing ---
    texture_px_per_cm: float = 16.0     # the camera is low: the floor near the car needs detail

    # --- scene above the horizon (only for the eye; the driver looks at the floor) ---
    backdrop: str = "stadium"           # "stadium" (drawn, moving) or "hall" (photo of the lecture hall)

    # --- realism effects ---
    effects: bool = True
    bounce_pitch_deg: float = 0.5
    bounce_roll_deg: float = 0.7
    bounce_smooth_s: float = 0.1        # how long the bounce takes to change (a sprung car)
    motion_blur: float = 0.35
    brightness_jitter: float = 0.15
    vignette: float = 0.25
    jpeg_quality: int = 60
    noise_std: float = 3.0
    exposure: float = 1.0               # how bright the picture is (a hallway: 0.85, params/sim_hallway.json)
    ink_shine: float = 0.0              # the glossy marker mirrors the lit room: the ink's colour is this much of the
                                        # way to the paper's
    # ceiling lamps mirrored in the glossy floor (sim/lamps.py). The sizes are round numbers for a
    # hallway with rows of lamps, not measured.
    lamp_glare: float = 0.0             # 0 = off; 1 = ink in the middle of a reflection has the paper's colour
    lamp_height_cm: float = 250.0       # the ceiling above the floor
    lamp_step_cm: float = 240.0         # from lamp to lamp along the hallway
    lamp_rows_cm: float = 120.0         # between the two rows of lamps
    lamp_length_cm: float = 120.0       # one lamp, along the hallway...
    lamp_width_cm: float = 30.0         # ... and across it
    lamp_heading_deg: float = 0.0       # the hallway's direction, world coordinates (as a car's heading)
    lamp_rough_deg: float = 0.0         # how much the glossy surface leans here and there: a lamp's image becomes
                                        # a streak along the view (0 = a flat mirror)


BACKDROPS = ("stadium", "hall")
SPEED_MODELS = ("measured", "linear")


def old_speed_params(**changes) -> SimParams:
    """The car as it was before the real car was measured: its speed a straight line to
    83 cm/s at 100 %, no speed delay, the old 3-frame picture delay, quick speed changes, and the same full lock both ways with
    no slowing in turns. Kept for the tests of the driver's logic in closed loop (laps,
    pushes, getting back on the road) until the driver's default speeds are tuned for the
    measured car; then those tests move to SimParams()."""
    old = dict(speed_model="linear", max_speed_cm_s=83.0, speed_delay_s=0.0, video_delay_frames=3,
               speed_tau_up_s=0.3, speed_tau_down_s=0.15,
               max_steer_left_deg=car_specs.MAX_STEER_DEG, turn_slowdown=False)
    old.update(changes)
    return SimParams(**old)


def real_car_params(**changes) -> SimParams:
    """The car as it drives on the real mat: seen through its measured lens, at the height measured
    with it, by a camera that leans as the car's does, at the frame rate its driver really gets (0.07 s
    from frame to frame, the median of twelve drives of 2026-12-22/23). With the delays of two frames
    and one, the driver sees half the turn rate about 0.26 s after a full-lock command; on the car it
    was 0.25 s, and all of it after 0.4 s (56 locks). The car's speeds on the mat come with the track:
    Track.surface.
    The mat and its floor have the colours its camera sees (sim/draw.py: MAT_RANGE, stone_tiles), and
    the lines are as dark as in five of those drives: 0.22-0.33 of the road's light near the car and
    0.30-0.46 far ahead (0.28 and 0.30 here; 0.12 and 0.15 without the shine)."""
    real = dict(lens=True, cam_height_cm=car_specs.LENS_CAMERA_HEIGHT_CM, cam_roll_deg=car_specs.CAMERA_ROLL_DEG, fps=15.0,
                video_delay_frames=2, command_delay_frames=1, ink_shine=0.18, throttle_bytes=True,
                steer_bytes=True)
    real.update(changes)
    return SimParams(**real)


def sim_for(track, sim: Optional[Union[SimParams, str, Path, dict]] = None) -> SimParams:
    """The settings of a race on track: the given ones, else the track's own, which are the real car's
    on a track the car was measured on (its surface says so), else the defaults. A settings file
    (its path, or what read_sim_params read from it) goes on top of the track's own."""
    if isinstance(sim, SimParams):
        return sim
    own = real_car_params() if track.surface != "tiles" else SimParams()
    return dataclasses.replace(own, **sim) if isinstance(sim, dict) else load_sim_params(sim, own)


def old_car_driver(params: Optional[Params] = None) -> Params:
    """The driver's settings for the car of old_speed_params: the same full lock both ways
    and no slowing in turns; everything else as in params (default Params())."""
    return dataclasses.replace(params or Params(), max_steer_left_deg=car_specs.MAX_STEER_DEG,
                               turn_slowdown=False)


# values that may be 0 (everything else that is a number must be > 0)
_MAY_BE_ZERO = {
    "steer_offset_max_deg", "speed_noise", "bounce_pitch_deg", "bounce_roll_deg", "motion_blur",
    "brightness_jitter", "vignette", "noise_std", "video_delay_frames", "command_delay_frames",
    "speed_delay_s", "lamp_glare", "lamp_rough_deg", "ink_shine",
}
_MAY_BE_NEGATIVE = {"cam_yaw_deg", "cam_roll_deg", "lamp_heading_deg", "throttle_offset_pct"}


def load_sim_params(path: Optional[Union[str, Path]], base: Optional[SimParams] = None) -> SimParams:
    """Load from a JSON file. Missing keys keep the values of base (None: the defaults); path None =
    base itself. Unknown keys and bad values raise ValueError naming the key."""
    return dataclasses.replace(base or SimParams(), **(read_sim_params(path) if path is not None else {}))


def read_sim_params(path: Union[str, Path]) -> dict:
    """What a settings file sets, each value checked: the changes to make to the track's own settings."""
    params, changes = SimParams(), {}
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("the simulator parameters file must contain a JSON object")
    known = {f.name for f in dataclasses.fields(SimParams)}
    for key, value in data.items():
        if key not in known:
            raise ValueError(f"unknown simulator parameter {key!r}")
        value = _check(key, value, getattr(params, key))
        if not isinstance(value, (bool, str)) and key not in _MAY_BE_NEGATIVE:
            if key in _MAY_BE_ZERO and value < 0:
                raise ValueError(f"{key} must be 0 or more, got {value!r}")
            if key not in _MAY_BE_ZERO and value <= 0:
                raise ValueError(f"{key} must be greater than 0, got {value!r}")
        if key == "speed_model" and value not in SPEED_MODELS:
            raise ValueError(f"speed_model must be one of {', '.join(SPEED_MODELS)}, got {value!r}")
        if key == "backdrop" and value not in BACKDROPS:
            raise ValueError(f"backdrop must be one of {', '.join(BACKDROPS)}, got {value!r}")
        if key in ("lamp_glare", "ink_shine") and value > 1:
            raise ValueError(f"{key} must be 0..1, got {value!r}")
        if key == "jpeg_quality" and value > 100:
            raise ValueError(f"jpeg_quality must be 1..100, got {value!r}")
        if key == "horizon_row" and value >= FRAME_HEIGHT - 2:
            raise ValueError(f"horizon_row must be inside the frame (0..{FRAME_HEIGHT - 2}), got {value!r}")
        changes[key] = value
    return changes
