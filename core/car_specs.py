"""
The real car's measurements, in one place for the simulator and the driver.

The car is a WLtoys 6401 (1:64, about 6.8 x 3.2 x 3.9 cm) with a WiFi camera on
its roof. Distances are in real cm.

The size of the race track is not known, and the reference videos may come from
another car. So the simulated tracks are sized for this car: their tightest turn
is TRACK_MARGIN times the car's tightest turn (TIGHTEST_TURN_CM).
"""

import math

CAMERA_HEIGHT_CM = 3.0          # floor to the center of the lens (ruler)
WHEELBASE_CM = 3.8              # front axle to rear axle (ruler)
CAMERA_TO_REAR_AXLE_CM = 3.9    # lens to rear axle, along the car (photos: the lens is just
                                # ahead of the front axle)
CAR_LENGTH_CM = 6.2             # bumper to bumper (ruler)
CAR_WIDTH_CM = 3.0              # body; the wheels are 2.8 cm across (ruler)
REAR_OVERHANG_CM = 1.3          # rear bumper behind the rear axle (photos)
MAX_STEER_DEG = 19.0            # front-wheel angle at full lock: steering byte 64 / 192 (more turns
                                # no further); half circles at full lock are 24-25 cm across
VIDEO_FPS = 20.0                # live stream, 1280x720 (manual)
MAX_SPEED_CM_S = 83.0           # at speed 100 % (3 km/h, a review; not measured yet)

MIN_TURN_RADIUS_CM = WHEELBASE_CM / math.tan(math.radians(MAX_STEER_DEG))   # rear axle, ~11 cm
TRACK_MARGIN = 1.25
TIGHTEST_TURN_CM = TRACK_MARGIN * MIN_TURN_RADIUS_CM   # center line of the tightest simulated turn
