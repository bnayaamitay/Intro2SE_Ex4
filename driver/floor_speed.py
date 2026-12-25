"""The way driven between two frames, from strips of floor along the way (issue #55).

The turn is known (the camera's yaw), so one number is unknown: the way forward. The bird's-eye
view is shrunk to strips 0.5 cm wide that run along the way, and each keeps only what CROSSES it
(the ends of the dashes, a corner's line, marks): a line driven along says nothing about the way,
and a slanted one turns 0.1 deg of yaw error into 0.07 cm. A frame is compared with a KEY frame a
little way back: both are turned about the rear axle to the heading half way between them, where
the drive along an arc is a plain shift along the strips. All strips share that shift: it is the
peak of their summed normalized correlation (so a strip weighs by its contrast), refined by a
parabola. The answer is the way since the key minus that at the last call: errors do not add up
while a key lasts, and a standing car reads 0."""
from __future__ import annotations

import math

import cv2
import numpy as np

# Measured on the eight data sets of 2026-12-24. No constant is sharp: KEY_CM 0.8-2, SMOOTH_CM
# 0.4-0.7, HIGH_CM 2-5 or STRIP_PX 2 change the simulated error by up to 0.1 cm/s and a real lap by about 1 cm.
STRIP_PX = 4        # a strip's width: 0.5 cm, a line's thickness
FAR_CM = 20.0       # looks this far ahead: farther is blurred, and the camera's nodding shifts it more
SMOOTH_CM = 0.4     # along the strip: below it is the JPEG's noise...
HIGH_CM = 4.0       # ...and above it the light (a dash and its gap are 4-6 cm)
FLAT = 0.05         # brightness steps (squared, per px) below this have no direction: noise
KEY_CM = 1.2        # a key serves while the next way from it stays under this: half a dash period is 2-3 cm
KEY_DEG = 8.0       # ...and the turn under this (the road leaves the view)
MIN_CORR = 0.4      # frames of one floor correlate 0.8 (median); a blurred or shaken one falls below this
PRIOR = 0.03        # correlation lost at 1 cm from the expected way, growing with its square: at a dash
                    # period (4-6 cm) 0.5-1, at a wrong expectation's 0.5 cm under 0.01
TOP_CM_S = 28.0     # sought at least up to this speed whatever is expected (22-25 cm/s is the fastest driven), plus
                    # 1 cm: a frame that came 2 ms after the last still carries a whole frame's way
MAX_GAP_S = 0.25    # after a longer gap the floor in view is another


class FloorSpeed:
    def __init__(self, params, px_per_cm: float, near_cm: float):
        self.ppc = px_per_cm
        self.rows = int(round((FAR_CM - near_cm) * px_per_cm))
        self.axle_px = (near_cm + params.camera_to_rear_axle_cm) * px_per_cm     # below the bottom row
        self.smooth, self.high = ((1, 2 * int(cm * px_per_cm / 2) + 1) for cm in (SMOOTH_CM, HIGH_CM))
        ahead_cm = near_cm + (self.rows - np.arange(self.rows, dtype=np.float32)[:, None]) / px_per_cm
        self.weight = near_cm / ahead_cm            # near is sharp: a camera pixel's length grows with distance
        self.mask = None
        self.reset()

    def reset(self) -> None:
        self.key, self.way, self.yaw, self.last_yaw = None, 0.0, 0.0, 0.0

    def _set_mask(self, valid) -> None:
        """Where the strips are floor: 4 px off the view's black corners, which stand still."""
        v = cv2.erode(np.pad(valid[-self.rows:].astype(np.uint8), 1), np.ones((9, 9), np.uint8))[1:-1, 1:-1]
        self.mask = cv2.resize(v, (v.shape[1] // STRIP_PX, self.rows), interpolation=cv2.INTER_NEAREST).astype(np.float32)
        self.around = np.maximum(cv2.blur(self.mask, self.high), 1e-3)

    def _strips(self, bev) -> np.ndarray:
        """The brightness steps along each strip, weak where the step is mostly sideways."""
        g = cv2.resize(cv2.cvtColor(bev[-self.rows:], cv2.COLOR_BGR2GRAY), self.mask.shape[::-1], interpolation=cv2.INTER_AREA)
        g = g * self.mask
        high = cv2.blur((g - cv2.blur(g, self.high) / self.around) * self.mask, self.smooth)
        along = cv2.Sobel(high, cv2.CV_32F, 0, 1, scale=1 / 8)
        side = cv2.Sobel(g, cv2.CV_32F, 1, 0, scale=1 / 8 / STRIP_PX)
        along2 = along * along
        return along * along2 / (along2 + side * side + FLAT) * self.mask * self.weight

    def _turned(self, img, deg: float) -> np.ndarray:
        """The strips as seen after the car turned by deg (+ = right) about its rear axle."""
        c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
        k, cx, cy = STRIP_PX, img.shape[1] / 2 - 0.5, self.rows - 0.5 + self.axle_px
        back = np.float32([[c, -s / k, cx - c * cx + s / k * cy], [s * k, c, cy - s * k * cx - c * cy]])
        return cv2.warpAffine(img, back, img.shape[::-1], flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)

    def _shift(self, now, lo_cm: float, hi_cm: float, guess_cm: float):
        """(the way since the key in cm, its correlation), sought in lo..hi; None when it is not inside."""
        a, b = self._turned(self.key, self.yaw / 2), self._turned(now, -self.yaw / 2)
        ma, mb = (np.float32(self._turned(self.mask, h) > 0.99) for h in (self.yaw / 2, -self.yaw / 2))
        a, b = a * ma, b * mb
        a2, b2, n = a * a, b * b, self.rows
        shifts = np.arange(math.floor(lo_cm * self.ppc), math.ceil(hi_cm * self.ppc) + 1)
        corr = np.empty(len(shifts))
        for i, s in enumerate(shifts):              # the floor moves down: the key's row r is now row r + s
            A, B = slice(max(0, -s), n - max(0, s)), slice(max(0, s), n + min(0, s))
            corr[i] = np.vdot(a[A], b[B]) / math.sqrt(float(np.vdot(a2[A], mb[B])) * float(np.vdot(b2[B], ma[A])) + 1e-6)
        i = int(np.argmax(corr - PRIOR * (shifts / self.ppc - guess_cm) ** 2))
        if not 0 < i < len(corr) - 1:
            return None, 0.0
        left, top, right = corr[i - 1:i + 2]
        bend = left - 2 * top + right
        sub = float(np.clip(0.5 * (left - right) / bend, -1, 1)) if bend < 0 else 0.0
        return (shifts[i] + sub) / self.ppc, top

    def _set_key(self, now) -> None:
        self.key, self.way, self.yaw = now, 0.0, 0.0

    def update(self, bev, valid, dt, yaw_deg, wheel, expected_cm):
        """The way (cm, + = forward) since the last call; None when the picture does not say."""
        if self.mask is None:
            self._set_mask(valid)
        now = self._strips(bev)
        self.last_yaw = self.last_yaw if yaw_deg is None else yaw_deg      # a missed frame turned like the last
        if self.key is None or dt is None or dt > MAX_GAP_S:
            self._set_key(now)
            return None
        self.yaw += self.last_yaw
        step = max(expected_cm or 0.0, 0.0)
        ahead = min(max(2.5 * step + 0.6, 1.0 + TOP_CM_S * dt), TOP_CM_S * MAX_GAP_S)
        way, corr = self._shift(now, self.way - 0.8, self.way + ahead, self.way + step)
        if way is None or corr < MIN_CORR:
            self._set_key(now)
            return None
        moved, self.way = way - self.way, way
        if abs(way) + step > KEY_CM or abs(self.yaw) > KEY_DEG:
            self._set_key(now)
        return float(moved)
