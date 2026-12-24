"""
The simulated FPV camera: what the car's camera sees at a given pose.

The floor is drawn through the same flat-floor pinhole model the driver uses
(driver.params._estimated_calibration): a pixel in row v (below the horizon)
and column u sees the floor point

    forward Z = f * h / (v - horizon),   lateral X = (u - 320) * Z / f

from the camera's ground point. Above the horizon is a drawn stadium scene
(sim/backdrop.py), or with backdrop="hall" a photo of the lecture hall
(sim/assets/backdrop.jpg, cut from a real FPV frame), turning with the car.

With SimParams.lens the picture is the real car's: every pixel is first undistorted through the
measured lens (core/lens.py), and the camera may look a little to the side (cam_yaw_deg) and lean
(cam_roll_deg), as driver/camera.py models it.

render() adds what makes real frames messy: the camera bounces (smoothly, more
at speed, not at all when stopped), blurs at speed, the light changes, the corners are darker, and the video is noisy and
JPEG-compressed. clean() is the same picture without any of that.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Optional, Tuple

import cv2
import numpy as np

from core.controls import FRAME_HEIGHT, FRAME_WIDTH
from core.lens import load_lens
from driver.camera import pinhole
from sim.backdrop import Stadium
from sim.car import CarState
from sim.draw import Texture
from sim.lamps import lamp_strength
from sim.params import SimParams

BACKDROP_PATH = Path(__file__).parent / "assets" / "backdrop.jpg"
MAX_FORWARD_CM = 600.0
BLEND_ROWS = 3
MIP_LEVELS = 6
NOISE_FRAMES = 8
GLARE_BGR = (220, 220, 220)     # what a reflection turns the ink into where the paper's colour is unknown
INK_DIFF = 24                   # a floor pixel this far (B + G + R) from the paper's colour is not paper


def _load_backdrop() -> np.ndarray:
    return cv2.imdecode(np.fromfile(str(BACKDROP_PATH), np.uint8), cv2.IMREAD_COLOR)


class Camera:
    def __init__(self, sim: SimParams, texture: Texture, rng: np.random.Generator,
                 backdrop: Optional[np.ndarray] = None):
        self.p = sim
        self.tex = texture
        self.rng = rng
        self.prev: Optional[np.ndarray] = None
        self.pitch = self.roll = 0.0                     # current bounce, degrees
        self.brightness = float(rng.uniform(1 - sim.brightness_jitter, 1 + sim.brightness_jitter))
        self._build_floor_rays()
        self._build_mipmaps()
        self._build_backdrop(backdrop)
        self._build_vignette()
        self._build_noise()

    # --- set-up -----------------------------------------------------------------

    def _build_floor_rays(self) -> None:
        p = self.p
        self.first_row = int(math.floor(p.horizon_row + 0.5)) + 1
        self.lens_center = pinhole(load_lens() if p.lens else None)[2:]
        if p.lens or p.cam_yaw_deg:
            self._build_lens_rays()
            return
        self.sky_az_deg = np.degrees(np.arctan((np.arange(FRAME_WIDTH) - FRAME_WIDTH / 2) / p.focal_px))
        v = np.arange(self.first_row, FRAME_HEIGHT, dtype=np.float64)
        u = np.arange(FRAME_WIDTH, dtype=np.float64)
        z = np.minimum(p.focal_px * p.cam_height_cm / (v - p.horizon_row), MAX_FORWARD_CM)
        self.z = np.repeat(z[:, None], FRAME_WIDTH, axis=1).astype(np.float32)
        self.x = ((u[None, :] - FRAME_WIDTH / 2) * self.z / p.focal_px).astype(np.float32)
        self._choose_blur(z, p.focal_px)

    def _build_lens_rays(self) -> None:
        """The same rays through the car's lens and mount: a raw pixel is undistorted, then seen as
        driver.camera.floor_to_pixel sees it, turned back."""
        p, lens = self.p, load_lens() if self.p.lens else None
        fx, fy, cx, _ = pinhole(lens) if lens is not None else (p.focal_px, p.focal_px, FRAME_WIDTH / 2, 0.0)
        v, u = np.mgrid[self.first_row:FRAME_HEIGHT, 0:FRAME_WIDTH].astype(np.float64)
        sky_u = np.arange(FRAME_WIDTH, dtype=np.float64)
        if lens is not None:
            small = lens.scaled(FRAME_WIDTH, FRAME_HEIGHT)
            flat = small.undistort(np.stack([u.ravel(), v.ravel()], axis=1))
            u, v = flat[:, 0].reshape(u.shape), flat[:, 1].reshape(v.shape)
            sky_u = small.undistort(np.stack([sky_u, np.full(FRAME_WIDTH, p.horizon_row)], axis=1))[:, 0]
        ahead = np.minimum(fy * p.cam_height_cm / np.maximum(v - p.horizon_row, 0.1), MAX_FORWARD_CM)
        side = (u - cx) * ahead / fx
        a = math.radians(p.cam_yaw_deg)
        self.z = (ahead * math.cos(a) - side * math.sin(a)).astype(np.float32)
        self.x = (ahead * math.sin(a) + side * math.cos(a)).astype(np.float32)
        self.sky_az_deg = np.degrees(np.arctan((sky_u - cx) / fx)) + p.cam_yaw_deg
        self._choose_blur(np.median(ahead, axis=1), fy)

    def _choose_blur(self, z: np.ndarray, focal_px: float) -> None:
        """For each row (seeing z cm ahead): how many texture pixels one frame pixel covers, as a
        blur level."""
        lateral = z / focal_px
        depth = z ** 2 / (focal_px * self.p.cam_height_cm)
        footprint = np.sqrt(lateral * depth) * self.tex.ppc
        self.row_level = np.clip(np.floor(np.log2(np.maximum(footprint, 1.0))), 0, MIP_LEVELS - 1).astype(int)

    def _shiny(self, image: np.ndarray) -> np.ndarray:
        """The floor's picture with the sheet's ink lightened by ink_shine: the glossy marker mirrors the
        whole lit room a little, wherever the car stands."""
        shine, tex = self.p.ink_shine, self.tex
        if shine <= 0 or tex.sheet_bgr is None or tex.sheet_cm is None:
            return image
        (x0, y0), (x1, y1) = np.round(tex.world_to_px(np.array([(0.0, 0.0), tex.sheet_cm]))).astype(int)
        out = image.copy()
        part = out[y0:y1, x0:x1]                         # a view: written back into out
        for c, paper in enumerate(tex.sheet_bgr):
            level = np.arange(256, dtype=np.float32)
            level += shine * np.maximum(paper - level, 0)
            part[..., c] = np.round(level).astype(np.uint8)[part[..., c]]
        return out

    def _build_mipmaps(self) -> None:
        self.mips = [self._shiny(self.tex.image)]
        for _ in range(MIP_LEVELS - 1):
            self.mips.append(cv2.pyrDown(self.mips[-1]))

    def _build_backdrop(self, tile: Optional[np.ndarray]) -> None:
        hfov = 2 * math.degrees(math.atan(FRAME_WIDTH / 2 / self.p.focal_px))
        width = int(round(360 / hfov * FRAME_WIDTH))
        # each column's azimuth through the pinhole (as the floor's rays): the scene turns with the
        # car as a camera sees it, so the camera's own yaw (driver/yaw.py) reads the car's turn
        # (slid evenly across the view it read 1.2-1.25x the turn); see _build_floor_rays
        rows = self.first_row + BLEND_ROWS
        self.scene = Stadium(width, rows) if tile is None and self.p.backdrop == "stadium" else None
        if self.scene is not None:
            self.strip_width = width
            return
        tile = cv2.resize(_load_backdrop() if tile is None else tile, (FRAME_WIDTH, rows), interpolation=cv2.INTER_AREA)
        reps = [tile if k % 2 == 0 else tile[:, ::-1] for k in range(width // FRAME_WIDTH + 2)]
        self.strip = np.hstack(reps)[:, :width]
        self.strip_width = width

    def _build_vignette(self) -> None:
        yy, xx = np.mgrid[0:FRAME_HEIGHT, 0:FRAME_WIDTH].astype(np.float32)
        r2 = ((xx - FRAME_WIDTH / 2) / (FRAME_WIDTH / 2)) ** 2 + ((yy - FRAME_HEIGHT / 2) / (FRAME_HEIGHT / 2)) ** 2
        light = (1 - self.p.vignette * r2 / 2) * self.brightness * self.p.exposure   # darker corners, this race's light
        self.light = cv2.merge([light, light, light])

    def _build_noise(self) -> None:
        """A few noise pictures made once from the seeded generator; each frame uses one."""
        shape = (NOISE_FRAMES, FRAME_HEIGHT, FRAME_WIDTH, 3)
        self.noise = np.round(self.rng.normal(0, self.p.noise_std, shape)).astype(np.int16)

    # --- drawing ----------------------------------------------------------------

    def clean(self, state: CarState, t: float = 0.0) -> np.ndarray:
        """The camera picture at this pose (t: race time, for the moving scene), without
        any realism effects."""
        frame = self._level(state, t)
        return self._leaned(frame) if self.p.cam_roll_deg else frame

    def _leaned(self, frame: np.ndarray, pitch: float = 0.0, roll: float = 0.0) -> np.ndarray:
        """A level camera's picture as the car's camera has it: turned by the lean of its mount
        (cam_roll_deg) about the lens's centre, where the lens bends nothing, so that the floor is where
        driver.camera.floor_to_pixel has it; and by the bounce (degrees), about the frame's middle."""
        p, center = self.p, (FRAME_WIDTH / 2, FRAME_HEIGHT / 2)
        m = np.vstack([cv2.getRotationMatrix2D(center, roll, 1.0), (0.0, 0.0, 1.0)])
        m[1, 2] += p.focal_px * math.tan(math.radians(pitch))
        if p.cam_roll_deg:
            lean = cv2.getRotationMatrix2D(self.lens_center, -p.cam_roll_deg, 1.0)
            m = m @ np.vstack([lean, (0.0, 0.0, 1.0)])
        return cv2.warpAffine(frame, m[:2], (FRAME_WIDTH, FRAME_HEIGHT), borderMode=cv2.BORDER_REFLECT)

    def _level(self, state: CarState, t: float) -> np.ndarray:
        """clean() of a camera that does not lean."""
        p = self.p
        fwd = np.array([math.cos(state.heading), math.sin(state.heading)])
        right = np.array([-fwd[1], fwd[0]])
        cam = np.array([state.x, state.y]) + fwd * p.camera_to_rear_axle_cm
        ppc = self.tex.ppc
        c0 = np.float32((cam[0] - self.tex.origin_cm[0]) * ppc)
        r0 = np.float32((cam[1] - self.tex.origin_cm[1]) * ppc)
        col = c0 + self.z * np.float32(fwd[0] * ppc) + self.x * np.float32(right[0] * ppc)
        row = r0 + self.z * np.float32(fwd[1] * ppc) + self.x * np.float32(right[1] * ppc)

        frame = np.empty((FRAME_HEIGHT, FRAME_WIDTH, 3), np.uint8)
        floor = np.empty((FRAME_HEIGHT - self.first_row, FRAME_WIDTH, 3), np.uint8)
        for level in np.unique(self.row_level):
            rows = np.flatnonzero(self.row_level == level)
            scale = np.float32(1.0 / (2 ** int(level)))
            floor[rows] = cv2.remap(self.mips[level], col[rows] * scale, row[rows] * scale, cv2.INTER_LINEAR,
                                    borderMode=cv2.BORDER_CONSTANT, borderValue=self.tex.floor_bgr)
        if p.lamp_glare > 0:
            self._mirror_lamps(floor, cam, fwd, right)
        frame[self.first_row:] = floor

        cols = np.round((math.degrees(state.heading) + self.sky_az_deg) / 360 * self.strip_width).astype(np.int64)
        if self.scene is not None:                       # the scene draws consecutive columns: take ours from them
            first = int(cols[0])
            block = self.scene.view((np.arange(int(cols[-1]) - first + 1) + first) % self.strip_width, t)
            sky = block[:, cols - first]
        else:
            sky = self.strip[:, cols % self.strip_width]
        frame[:self.first_row] = sky[:self.first_row]
        a = np.linspace(1, 0, BLEND_ROWS + 2)[1:-1, None, None]     # soft horizon
        band = slice(self.first_row, self.first_row + BLEND_ROWS)
        frame[band] = (a * sky[band] + (1 - a) * frame[band]).astype(np.uint8)
        return frame

    def _mirror_lamps(self, floor: np.ndarray, cam: np.ndarray, fwd: np.ndarray, right: np.ndarray) -> None:
        """Where a ceiling lamp mirrors in the sheet, move the ink towards the paper's colour (the
        paper itself would stay as it is, and is left out)."""
        colour, pixels = np.float32(self.tex.sheet_bgr or GLARE_BGR), floor.reshape(-1, 3)
        paper = [float(v) for v in colour] + [0.0]
        off = cv2.transform(cv2.absdiff(floor, tuple(paper)), np.ones((1, 3), np.float32))
        at = np.flatnonzero(off > INK_DIFF)
        z, side = self.z.ravel()[at], self.x.ravel()[at]
        x = np.float32(cam[0]) + z * np.float32(fwd[0]) + side * np.float32(right[0])
        y = np.float32(cam[1]) + z * np.float32(fwd[1]) + side * np.float32(right[1])
        sheet = self.tex.sheet_cm
        if sheet:
            on = (x >= 0) & (x <= sheet[0]) & (y >= 0) & (y <= sheet[1])
            at, x, y = at[on], x[on], y[on]
        # one lamp of each row is abreast of the sheet's middle (world (0, 0) if the size is unknown)
        origin = (sheet[0] / 2, sheet[1] / 2) if sheet else (0.0, 0.0)
        share = np.float32(self.p.lamp_glare) * lamp_strength(x, y, cam, self.p.cam_height_cm, self.p, origin)[:, None]
        old = pixels.take(at, axis=0).astype(np.float32)
        pixels[at] = (old + share * (colour - old) + np.float32(0.5)).astype(np.uint8)

    def bounce(self, speed_cm_s: float) -> Tuple[float, float]:
        """Advance the camera bounce by one frame and return (pitch, roll) in degrees.

        Like a camera on a sprung car: each frame moves on smoothly from the last one
        (time constant bounce_smooth_s), its size grows with the speed, and a car that
        stands still does not shake."""
        p = self.p
        keep = math.exp(-1.0 / (p.fps * p.bounce_smooth_s))
        size = min(1.0, abs(speed_cm_s) / p.max_speed_cm_s) * math.sqrt(1 - keep * keep)
        kick = self.rng.normal(0, 1, 2)
        self.pitch = keep * self.pitch + size * p.bounce_pitch_deg * float(kick[0])
        self.roll = keep * self.roll + size * p.bounce_roll_deg * float(kick[1])
        return self.pitch, self.roll

    def render(self, state: CarState, t: float = 0.0) -> np.ndarray:
        """The camera picture with bounce, blur, light, vignette, noise and JPEG."""
        p = self.p
        if not p.effects:
            return self.clean(state, t)
        speed_frac = min(1.0, abs(state.speed) / p.max_speed_cm_s)
        frame = self._level(state, t)
        frame = self._leaned(frame, *self.bounce(state.speed))

        if self.prev is not None and p.motion_blur > 0:
            w = p.motion_blur * speed_frac
            blurred = cv2.addWeighted(frame, 1 - w, self.prev, w, 0)
            self.prev = frame
            frame = blurred
        else:
            self.prev = frame
        out = cv2.multiply(frame, self.light, dtype=cv2.CV_16S)
        if p.noise_std > 0:
            out = cv2.add(out, self.noise[int(self.rng.integers(NOISE_FRAMES))], dtype=cv2.CV_16S)
        out = np.clip(out, 0, 255).astype(np.uint8)
        ok, buf = cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, p.jpeg_quality])
        return cv2.imdecode(buf, cv2.IMREAD_COLOR)
