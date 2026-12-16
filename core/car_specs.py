"""
The real car's measurements, in one place for the simulator and the driver.

The car is a WLtoys 6401 (1:64, about 6.8 x 3.2 x 3.9 cm) with a WiFi camera on
its roof. Distances are in real cm.

The size of the race track is not known, and the reference videos may come from
another car. So the simulated tracks are sized for this car: their tightest turn
is TRACK_MARGIN times the car's tightest turn (TIGHTEST_TURN_CM).
"""

import math

import numpy as np

CAMERA_HEIGHT_CM = 3.0          # floor to the center of the lens (ruler), with today's pinhole: its
                                # focal length was fitted with this height, in the picture the lens bends
LENS_CAMERA_HEIGHT_CM = 3.1     # ... with the measured lens (core/camera_lens.json): a ruler lying
                                # ahead on the floor (output/calibration), corrected by the lens, 3.11 cm;
                                # a photo of the car beside a standing ruler, 3.1-3.15 cm (2026-12-16)
WHEELBASE_CM = 3.8              # front axle to rear axle (ruler)
CAMERA_TO_REAR_AXLE_CM = 3.9    # lens to rear axle, along the car (photos: the lens is just
                                # ahead of the front axle)
CAR_LENGTH_CM = 6.2             # bumper to bumper (ruler)
CAR_WIDTH_CM = 3.0              # body; the wheels are 2.8 cm across (ruler)
REAR_OVERHANG_CM = 1.3          # rear bumper behind the rear axle (photos)
MAX_STEER_DEG = 19.0            # front-wheel angle at full lock to the RIGHT: steering byte 192 (more
                                # turns no further); half circles 24-25 cm across, and on 2026-12-15
                                # full circles of about 11 cm radius at 30, 40 and 50 %
MAX_STEER_LEFT_DEG = 13.9       # ... to the LEFT (byte 64): the car turns wider that way, about 15.5 cm
                                # (2026-12-15, overhead videos with a tape; 15.4 cm at the rear axle)
# Turn rate at full lock (either way, about the same; 2026-12-15): (speed %, degrees per second).
# On a full-lock circle the car is slower than on a straight line at 40 and 50 %.
FULL_LOCK_RATE_DEG_S = ((30.0, 10.0), (40.0, 21.0), (50.0, 45.0))
# Lens, in the driver's 640x360 frame, measured from a ruler lying straight ahead on the
# floor (output/calibration, 2026-12-08): its edges meet at row 199 (the horizon), and its
# far end, about 17.4 cm ahead, is 52.6 rows below it -> f = 52.6 * 17.4 / 3. The ruler's
# width (1.8 cm) grows 0.6 px per row, which gives the camera height back (3.0 cm).
FOCAL_PX = 305.0                # ~93 deg across
HORIZON_ROW = 199.0             # the camera looks a little down
VIDEO_FPS = 20.0                # live stream, 1280x720 (manual)
# From the camera to the driver through the GStreamer reader, H.264 on the CPU over TCP
# (tools/camera_latency.py --compare on the car's WiFi, 2026-12-16, twice): median 109 and
# 102 ms, 98-142 ms. Through FFmpeg it was 222-233 ms (2026-12-15/16): with CAR_READER=ffmpeg,
# or without GStreamer, the camera is that much later than this.
CAMERA_DELAY_S = 0.105

# NOTE: measured with SPEED_MAX_BYTE 0xA0 (100 % = 0xA0); since 0xFF every % sends more throttle.
# Speed command % -> cm/s, measured on the real mat (output/car_20261213_212856: dashes
# followed in the bird's-eye view over straight runs at fixed commands). The car does not
# move below about 18 %. 22 - 30 % are slow and noisy, 50 - 60 % short runs; the 100 % point
# is a guess (a straight line from the measured points), as is reverse (same table by size).
SPEED_TABLE = ((0.0, 0.0), (18.0, 0.0), (22.0, 1.8), (30.0, 3.0), (40.0, 12.0),
               (50.0, 20.0), (60.0, 25.0), (100.0, 50.0))


def speed_cm_s(pct: float) -> float:
    """The car's speed for a speed command (straight lines between the table's points;
    a negative command is reverse, read by its size; above 100 % is 100 %)."""
    size = min(abs(float(pct)), 100.0)
    v = float(np.interp(size, [p for p, _ in SPEED_TABLE], [s for _, s in SPEED_TABLE]))
    return -v if pct < 0 else v


MAX_SPEED_CM_S = speed_cm_s(100.0)   # at speed 100 %


def steer_deg(wheel: float, max_right: float = MAX_STEER_DEG, max_left: float = MAX_STEER_LEFT_DEG) -> float:
    """Front-wheel angle (degrees, + right) for a wheel command 0..100 (50 = straight):
    a straight line on each side, to max_left at 0 and max_right at 100."""
    share = (float(wheel) - 50.0) / 50.0
    return share * (max_right if share > 0 else max_left)


def turn_speed_cm_s(pct: float, steer: float, max_right: float = MAX_STEER_DEG,
                    max_left: float = MAX_STEER_LEFT_DEG) -> float:
    """The car's speed for a speed command with the front wheels at steer degrees (+ right).
    At full lock: the measured turn rate (FULL_LOCK_RATE_DEG_S, read between 30 and 50 %,
    clamped to those ends) times the rear axle's radius on that side, as a share of the
    straight speed (never above 1); between straight and full lock the share goes along a
    straight line with the share of the lock."""
    v = speed_cm_s(pct)
    lock = max_right if steer > 0 else max_left
    if steer == 0 or v == 0 or lock <= 0:
        return v
    at = min(max(abs(float(pct)), FULL_LOCK_RATE_DEG_S[0][0]), FULL_LOCK_RATE_DEG_S[-1][0])
    rate = math.radians(float(np.interp(at, [p for p, _ in FULL_LOCK_RATE_DEG_S],
                                        [r for _, r in FULL_LOCK_RATE_DEG_S])))
    full = min(1.0, rate * WHEELBASE_CM / math.tan(math.radians(lock)) / speed_cm_s(at))
    share = min(1.0, abs(steer) / lock)
    return v * (1.0 - (1.0 - full) * share)

MIN_TURN_RADIUS_CM = WHEELBASE_CM / math.tan(math.radians(MAX_STEER_DEG))   # rear axle, ~11 cm
TRACK_MARGIN = 1.25
TIGHTEST_TURN_CM = TRACK_MARGIN * MIN_TURN_RADIUS_CM   # center line of the tightest simulated turn
