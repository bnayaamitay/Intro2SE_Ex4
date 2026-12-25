"""How far the floor came nearer between two frames (driver/floor_speed.py), on a floor that is moved a known way."""
import dataclasses
import math

import cv2
import numpy as np
import pytest

from driver.floor_speed import MAX_GAP_S, FloorSpeed
from driver.params import Params

P = dataclasses.replace(Params(), on_mat=True)
PPC, NEAR = P.bev_px_per_cm, P.bev_near_cm
W, H = round(P.bev_width_cm * PPC), round(P.bev_length_cm * PPC)
VALID = np.ones((H, W), bool)
DT = 0.04
FLOOR_CM = 160.0            # the floor is a square of this side, the drives start in the middle of its lower part


def floor(marks: bool = True) -> np.ndarray:
    """A pink sheet with one straight road up its middle: two edge lines, and the dashes between them."""
    n = int(FLOOR_CM * PPC)
    img = np.full((n, n, 3), (190, 160, 230), np.uint8)
    line = lambda x0, y0, x1, y1: cv2.rectangle(img, tuple(int(v * PPC) for v in (x0, y0)), tuple(int(v * PPC) for v in (x1, y1)),
                                                (60, 50, 50), -1)
    for x in (74.0, 86.0):
        line(x - 0.3, 0, x + 0.3, FLOOR_CM)
    if marks:
        for y in np.arange(0, FLOOR_CM, 4.5):
            line(79.7, y, 80.3, y + 2.0)
    return img


def view(img: np.ndarray, x: float, y: float, heading: float) -> np.ndarray:
    """The bird's-eye view of a car whose rear axle stands at (x, y) cm of the floor (y down), its nose turned
    `heading` rad to the right of straight up."""
    c, s = math.cos(heading), math.sin(heading)
    axle = P.camera_to_rear_axle_cm
    # a view pixel (u, v) shows lateral = (u - W/2) / PPC, ahead of the axle = axle + NEAR + (H - v) / PPC
    ahead0 = axle + NEAR + H / PPC
    m = np.float64([[c, -s, PPC * x - c * W / 2 + s * PPC * ahead0],
                    [s, c, PPC * y - s * W / 2 - c * PPC * ahead0]])
    return cv2.warpAffine(img, m, (W, H), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)


def drive(img, way_cm, yaw_deg, frames, expected_cm=0.5, start=(80.0, 150.0), noise=0.0):
    """The ways read over a drive of way_cm and yaw_deg (+ right) a frame, by a camera with a little noise."""
    speed, (x, y), heading, out = FloorSpeed(P, PPC, NEAR), start, 0.0, []
    rng = np.random.default_rng(3)
    seen = lambda: np.clip(view(img, x, y, heading) + rng.normal(0, 2.0, (H, W, 3)), 0, 255).astype(np.uint8)
    speed.update(seen(), VALID, None, 0.0, 50.0, expected_cm)
    for _ in range(frames):
        middle = heading + math.radians(yaw_deg) / 2
        x, y, heading = x + way_cm * math.sin(middle), y - way_cm * math.cos(middle), heading + math.radians(yaw_deg)
        out.append(speed.update(seen(), VALID, DT, yaw_deg + rng.normal(0, noise), 50.0, expected_cm))
    return out


@pytest.mark.parametrize("way", [0.1, 0.3, 0.6, 1.0])       # 2.5 to 25 cm/s
def test_it_reads_how_far_the_car_drove(way):
    ways = drive(floor(), way, 0.0, 40)
    assert None not in ways
    assert sum(ways) == pytest.approx(40 * way, rel=0.02)
    assert max(abs(w - way) for w in ways) < 0.1


@pytest.mark.parametrize("yaw", [-1.2, 1.2])                 # 30 deg/s
def test_it_reads_the_way_of_a_turning_car(yaw):
    ways = drive(floor(), 0.4, yaw, 25)
    assert None not in ways
    assert sum(ways) == pytest.approx(25 * 0.4, rel=0.04)


def test_an_error_of_the_yaw_is_not_a_way():
    ways = drive(floor(), 0.4, 0.0, 40, noise=0.1)
    assert sum(ways) == pytest.approx(40 * 0.4, rel=0.04)


def test_a_standing_car_drove_nothing_whatever_was_expected():
    ways = drive(floor(), 0.0, 0.0, 40, expected_cm=0.6)
    assert max(abs(w) for w in ways) < 0.03


@pytest.mark.parametrize("expected", [0.0, 1.5])
def test_a_wrong_expectation_does_not_move_it(expected):
    ways = drive(floor(), 0.6, 0.0, 40, expected_cm=expected)
    assert sum(ways) == pytest.approx(40 * 0.6, rel=0.02)


def test_lines_along_the_way_alone_say_nothing():
    ways = drive(floor(marks=False), 0.6, 0.0, 20)
    assert sum(w is None for w in ways) >= 18


def test_after_a_gap_in_the_video_it_starts_anew():
    img, speed = floor(), FloorSpeed(P, PPC, NEAR)
    assert speed.update(view(img, 80.0, 150.0, 0.0), VALID, None, 0.0, 50.0, 0.5) is None
    assert speed.update(view(img, 80.0, 149.5, 0.0), VALID, DT, 0.0, 50.0, 0.5) == pytest.approx(0.5, abs=0.05)
    assert speed.update(view(img, 80.0, 140.0, 0.0), VALID, MAX_GAP_S + 0.1, 0.0, 50.0, 0.5) is None
    assert speed.update(view(img, 80.0, 139.5, 0.0), VALID, DT, 0.0, 50.0, 0.5) == pytest.approx(0.5, abs=0.05)
