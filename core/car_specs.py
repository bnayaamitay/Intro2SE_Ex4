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
CAMERA_HORIZON_ROW = 192.5      # the horizon in the 640x360 picture: the median of what key C gave on 52 drives
                                # (2026-12-16 to 24; 187-196, on one board with a narrowing road up to 201)
CAMERA_ROLL_DEG = 1.3           # the camera leans to the left in its housing. In its picture the room's
                                # upright edges (doors, cupboards, table legs) lean to the right: 1.3 deg, the
                                # median of 59 drives (2026-12-16 to 24; nearly all within 0.7-2.0). Laid on the
                                # boards as they are drawn, the lines it saw fit best with it: 0.19 cm off
                                # instead of 0.31 on the white one, 0.35 instead of 0.43 in the pink mat's first
                                # U-turn. One look at the room does not measure it: the pink mat is not flat,
                                # and on its start straight the car leans 3-4 deg the other way together with
                                # the road (whose lines fit there without a lean, or with this one)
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
# On a full-lock circle the car is slower than on a straight line at 40 and 50 %. Measured at
# the old 0xA0 top as 30, 40 and 50 %: the same throttle bytes are 6.05, 8.07 and 10.08 % at
# 0xFF (in SPEED_TABLE: about 6, 20 and 21 cm/s on a straight line).
FULL_LOCK_RATE_DEG_S = ((6.05, 10.0), (8.07, 21.0), (10.08, 45.0))
# On the pink mat the camera's own yaw (driver/yaw.py; 2026-12-22/23, the full locks of the
# recorded runs) reads faster turns than this table, and the two locks differ: the right lock
# 13.7-16.3 deg/s at 6.05-7.06 % (at 6.05 % 14-24 deg/s from run to run: the afternoon runs
# turned faster), the left 10.6-14.1 deg/s. So the commands' yaw (this table) reads the right lock
# 0.42-0.85x the camera's at 6.05 %, the left 1.09-1.30x at 7.06 %.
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

# Speed command % -> cm/s at full throttle 0xFF (core/controls.py: SPEED_MAX_BYTE), measured
# 2026-12-18/20 on a floor of 45 cm tiles, at a speed locked from a standing start (Manual: the
# digit keys, then W), straight runs with the wheel at 50:
# - tools/tile_odometry.py on the car's own video: the time between grout lines passing a mark
#   ahead, 45 cm a passing (output/car_20261218_* and car_20261220_*);
# - a phone video from the side, held still (from 40 %): the car followed frame by frame and
#   timed across the grout lines; it is trusted over the tool above 30 %, where the car's video
#   misses passings (13 fps). Both agree within 2-7 % where both read: 20 % = 42 / 39,
#   15 % = 30.6 / 31.5, 40 % = 62.8 / 64, 70 % = 77.4 / 77, 50 % = 69 / 74 (phone taken).
# Below 8 % the car crawls (2 % was pushed by hand at times; 4 %, one tile); from 7 to 8 % the
# motor breaks free (7 cm/s to 20 cm/s; both checked on the phone). Above 50 % it gains little:
# 70 % may have run on a lower battery. 100 % = 91 cm/s on the phone, three runs of 85-93.
# The old table (the mat's dashes, 2026-12-13/16) read too low: the dashes alias above 20 cm/s.
# Reverse is read from the same table by size (a guess).
SPEED_TABLE = ((0.0, 0.0), (2.0, 1.5), (4.0, 2.5), (6.0, 6.0), (7.0, 7.0), (8.0, 20.0), (10.0, 21.0),
               (15.0, 31.5), (20.0, 42.0), (30.0, 53.0), (40.0, 64.0), (50.0, 74.0), (70.0, 77.0),
               (100.0, 91.0))


# On the pink mat (smooth cardboard) the car is slower than on the tiles of SPEED_TABLE, and slows
# less in a turn. Phone videos from above of five drives (2026-12-22/23), every frame laid on the
# straightened mat (100 x 70 cm) and the car's speed fitted to the drive's commands (median miss
# 0.24 cm/s): 0.82 of the table on the evening of 12-22 and 0.66 on 12-23, at 5-7 %. At full lock
# (6.05 %) it kept 0.62 of its straight speed to the right (2.4-3.0 cm/s, 12-15 deg/s) and 0.69 to
# the left (2.6-3.3 cm/s, 9-16 deg/s).
MAT_SPEED_SHARE = 0.75
MAT_FULL_LOCK_SHARE = (0.62, 0.69)      # to the right, to the left; up to MAT_SLOW_PCT
MAT_SLOW_PCT = 7.06
# Above 7 % the motor breaks free, and on the mat not evenly: later at full lock than straight on, to the right
# (the tighter circle) last. Measured in Manual on 2026-12-24, the camera's yaw without the first second:
# - 8 % (the car gets the same throttle byte for 8.0-8.8 %, so it stands at their middle; and so does 10 %), full
#   circles (car_20261224_220302, _220408): right 22 and 26 deg/s (252 and 336 deg turned), left 33 deg/s
#   (720 deg): 4.9 and 9.4 cm/s. Uneven: 13-52 deg/s over 2 s to the right, 11-48 to the left. (Straight on it was
#   not measured; the tiles' 0.75 is taken.)
# - 10 % (car_20261224_225015): right 62 deg/s (709 deg turned), left 52 and 60 deg/s (129 and 430 deg), on the same
#   circles (the phone's video): 12.8 and 17.1 cm/s; straight on 22 cm/s, by the phone and by the dashes.
MAT_SPEED_SHARES = ((8.4, MAT_SPEED_SHARE), (10.08, 1.05))  # %, share of SPEED_TABLE (a straight line between them)
MAT_LOCK_TABLE = ((8.4, (4.9, 9.4)), (10.08, (12.8, 17.1)))  # %, cm/s at full lock to the right and to the left
# Its full-lock circles on the mat are 6 % wider than on the tiles (19 locks of the same drives, the
# camera's yaw rate and the phone's speed: 11.9 cm to the right and 16.4 cm to the left at the car's
# middle, 11.8 and 16.3 cm at the rear axle).
MAT_STEER_SHARE = 0.94
SURFACES = ("tiles", "mat")


def speed_cm_s(pct: float, surface: str = "tiles") -> float:
    """The car's speed for a speed command (straight lines between the table's points;
    a negative command is reverse, read by its size; above the table's top, its top), on
    one of SURFACES."""
    if surface not in SURFACES:
        raise ValueError(f"unknown surface {surface!r}; use one of: {', '.join(SURFACES)}")
    size = min(abs(float(pct)), 100.0)
    v = float(np.interp(size, [p for p, _ in SPEED_TABLE], [s for _, s in SPEED_TABLE]))
    if surface == "mat":
        v *= float(np.interp(size, [p for p, _ in MAT_SPEED_SHARES], [share for _, share in MAT_SPEED_SHARES]))
    return -v if pct < 0 else v


MAX_SPEED_CM_S = speed_cm_s(100.0)   # at speed 100 %


def steer_deg(wheel: float, max_right: float = MAX_STEER_DEG, max_left: float = MAX_STEER_LEFT_DEG) -> float:
    """Front-wheel angle (degrees, + right) for a wheel command 0..100 (50 = straight):
    a straight line on each side, to max_left at 0 and max_right at 100."""
    share = (float(wheel) - 50.0) / 50.0
    return share * (max_right if share > 0 else max_left)


def _mat_lock_cm_s(pct: float, side: int) -> float:
    """The speed on the mat at full lock to the right (side 0) or to the left (1): MAT_FULL_LOCK_SHARE of the
    straight speed up to MAT_SLOW_PCT, from there MAT_LOCK_TABLE, and above it the share it ends with."""
    top = MAT_LOCK_TABLE[-1][0]
    slow = speed_cm_s(min(pct, MAT_SLOW_PCT), "mat") * MAT_FULL_LOCK_SHARE[side]
    points = [(MAT_SLOW_PCT, slow)] + [(p, speeds[side]) for p, speeds in MAT_LOCK_TABLE]
    v = float(np.interp(pct, [p for p, _ in points], [s for _, s in points]))
    return v * speed_cm_s(max(pct, top), "mat") / speed_cm_s(top, "mat")


def turn_speed_cm_s(pct: float, steer: float, max_right: float = MAX_STEER_DEG,
                    max_left: float = MAX_STEER_LEFT_DEG, surface: str = "tiles") -> float:
    """The car's speed for a speed command with the front wheels at steer degrees (+ right).
    At full lock: the measured turn rate (FULL_LOCK_RATE_DEG_S, read between 6 and 10 %,
    clamped to those ends) times the rear axle's radius on that side, as a share of the
    straight speed (never above 1); between straight and full lock the share goes along a
    straight line with the share of the lock. On the mat the share at full lock was measured
    itself (_mat_lock_cm_s)."""
    v = speed_cm_s(pct, surface)
    lock = max_right if steer > 0 else max_left
    if steer == 0 or v == 0 or lock <= 0:
        return v
    if surface == "mat":
        full = _mat_lock_cm_s(abs(float(pct)), 0 if steer > 0 else 1) / abs(v)
    else:
        at = min(max(abs(float(pct)), FULL_LOCK_RATE_DEG_S[0][0]), FULL_LOCK_RATE_DEG_S[-1][0])
        rate = math.radians(float(np.interp(at, [p for p, _ in FULL_LOCK_RATE_DEG_S],
                                            [r for _, r in FULL_LOCK_RATE_DEG_S])))
        full = min(1.0, rate * WHEELBASE_CM / math.tan(math.radians(lock)) / speed_cm_s(at))
    share = min(1.0, abs(steer) / lock)
    return v * (1.0 - (1.0 - full) * share)

MIN_TURN_RADIUS_CM = WHEELBASE_CM / math.tan(math.radians(MAX_STEER_DEG))   # rear axle, ~11 cm
TRACK_MARGIN = 1.25
TIGHTEST_TURN_CM = TRACK_MARGIN * MIN_TURN_RADIUS_CM   # center line of the tightest simulated turn
