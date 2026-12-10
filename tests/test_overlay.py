import numpy as np

from core.controls import Command
from driver.driver import DriveResult
from driver.lane import Confidence, LaneEstimate
from driver.overlay import draw, draw_center


def result():
    center = np.array([[320.0, 350.0], [325.0, 260.0], [340.0, 190.0]])
    lane = LaneEstimate(np.zeros((0, 2)), Confidence.DASHES, 0.0, (0.0, 20.0), 0.0, 30.0)
    return DriveResult(Command(55, 60), center, 0.0, Confidence.DASHES, np.zeros((10, 10, 3), np.uint8), lane)


def near(img, bgr, tol=40):
    return (np.abs(img.astype(int) - np.array(bgr)) <= tol).all(axis=2)


def test_draw_center_draws_only_the_yellow_line():
    out = draw_center(np.zeros((360, 640, 3), np.uint8), result())
    assert near(out, (0, 255, 255))[190:350, 300:360].any()
    assert not near(out, (80, 230, 80)).any()


def test_draw_is_the_line_plus_the_text():
    frame = np.zeros((360, 640, 3), np.uint8)
    line, full = draw_center(frame, result()), draw(frame, result())
    differs = (line != full).any(axis=2)
    assert differs.any() and not differs[:, :320].any() and not differs[:180].any()


def test_draw_center_draws_the_steering_dot():
    from dataclasses import replace
    out = draw_center(np.zeros((360, 640, 3), np.uint8), replace(result(), target_image=(330.0, 250.0)))
    assert near(out, (58, 54, 216), tol=20)[250, 330]
    assert near(out, (255, 255, 255), tol=30)[238:263, 318:343].any()


def test_no_dot_without_a_target():
    out = draw_center(np.zeros((360, 640, 3), np.uint8), result())
    assert not near(out, (58, 54, 216), tol=20).any()


def test_draw_center_scales_the_line():
    out = draw_center(np.zeros((720, 1280, 3), np.uint8), result(), scale=2.0)
    yellow = near(out, (0, 255, 255))
    assert yellow[500:700, 600:720].any()
    assert not yellow[:300].any()


def test_draw_center_scales_x_and_y_apart():
    from dataclasses import replace
    r = replace(result(), target_image=(330.0, 250.0))
    out = draw_center(np.zeros((720, 1280, 3), np.uint8), r, scale=(2.0, 1.5))
    yellow = near(out, (0, 255, 255))
    assert yellow[290:520, 620:700].any()          # (320..340, 190..350) x (2, 1.5)
    assert not yellow[560:].any()                   # one scale for both would reach row 700
    assert near(out, (58, 54, 216), tol=20)[375, 660]      # the dot at (330 x 2, 250 x 1.5)
