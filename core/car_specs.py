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

CAMERA_HEIGHT_CM = 3.0          # floor to the center of the lens (ruler)
WHEELBASE_CM = 3.8              # front axle to rear axle (ruler)
CAMERA_TO_REAR_AXLE_CM = 3.9    # lens to rear axle, along the car (photos: the lens is just
                                # ahead of the front axle)
CAR_LENGTH_CM = 6.2             # bumper to bumper (ruler)
CAR_WIDTH_CM = 3.0              # body; the wheels are 2.8 cm across (ruler)
REAR_OVERHANG_CM = 1.3          # rear bumper behind the rear axle (photos)
MAX_STEER_DEG = 19.0            # front-wheel angle at full lock: steering byte 64 / 192 (more turns
                                # no further); half circles at full lock are 24-25 cm across
# Lens, in the driver's 640x360 frame, measured from a ruler lying straight ahead on the
# floor (output/calibration, 2026-12-08): its edges meet at row 199 (the horizon), and its
# far end, about 17.4 cm ahead, is 52.6 rows below it -> f = 52.6 * 17.4 / 3. The ruler's
# width (1.8 cm) grows 0.6 px per row, which gives the camera height back (3.0 cm).
FOCAL_PX = 305.0                # ~93 deg across
HORIZON_ROW = 199.0             # the camera looks a little down
VIDEO_FPS = 20.0                # live stream, 1280x720 (manual)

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

MIN_TURN_RADIUS_CM = WHEELBASE_CM / math.tan(math.radians(MAX_STEER_DEG))   # rear axle, ~11 cm
TRACK_MARGIN = 1.25
TIGHTEST_TURN_CM = TRACK_MARGIN * MIN_TURN_RADIUS_CM   # center line of the tightest simulated turn
