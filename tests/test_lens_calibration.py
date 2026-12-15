"""The lens measurement: a chessboard on the screen, views picked, the lens computed."""

import cv2
import numpy as np
import pytest

from tools.lens_calibration import PATTERN, ViewPicker, calibrate, chessboard_image

SIZE = (1280, 720)
K = np.array([[600.0, 0.0, 640.0], [0.0, 600.0, 360.0], [0.0, 0.0, 1.0]])
DIST = np.array([-0.3, 0.1, 0.0, 0.0, 0.0])


def board_points():
    cols, rows = PATTERN
    g = np.zeros((cols * rows, 3), np.float32)
    g[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2)
    return g


def synthetic_views(n=15, seed=1):
    """n views of the board through the known lens, tilted up to 30 degrees, spread over
    the frame (the board's corners all inside it)."""
    rng = np.random.default_rng(seed)
    obj = board_points() - np.array([(PATTERN[0] - 1) / 2, (PATTERN[1] - 1) / 2, 0], np.float32)
    views = []
    while len(views) < n:
        rvec = np.radians(rng.uniform(-30, 30, 3)) * np.array([1, 1, 0.3])
        z = rng.uniform(9, 16)
        x, y = rng.uniform(-0.55, 0.55) * z, rng.uniform(-0.4, 0.4) * z
        px, _ = cv2.projectPoints(obj, rvec, np.array([x, y, z]), K, DIST)
        px = px.reshape(-1, 2)
        if (px > 5).all() and (px[:, 0] < SIZE[0] - 5).all() and (px[:, 1] < SIZE[1] - 5).all():
            views.append(px.astype(np.float32))
    return views


def test_the_board_is_found_in_its_own_image():
    img = chessboard_image(*SIZE)
    found, corners = cv2.findChessboardCorners(img, PATTERN)
    assert found and len(corners) == PATTERN[0] * PATTERN[1]


def test_a_view_like_a_kept_one_is_not_kept():
    v = synthetic_views(1)[0]
    p = ViewPicker(SIZE)
    assert p.add(v)
    assert not p.add(v + 5)
    assert p.add(v + np.array([0.2 * SIZE[0], 0], np.float32)) or p.add(v - np.array([0.2 * SIZE[0], 0], np.float32))


def test_a_view_of_another_size_is_kept():
    v = synthetic_views(1)[0]
    c = v.mean(axis=0)
    p = ViewPicker(SIZE)
    assert p.add(v)
    assert p.add((v - c) * 1.3 + c)


def test_coverage_marks_the_cells_touched():
    p = ViewPicker(SIZE)
    small = np.array([[10, 10], [100, 10], [10, 100], [100, 100]], np.float32)   # top-left only
    p.add(small)
    assert p.covered.shape == (3, 4)
    assert p.covered[0, 0] and p.covered.sum() == 1


def test_calibrate_recovers_a_known_lens():
    lens = calibrate(synthetic_views(15), SIZE)
    assert lens.size == SIZE
    assert lens.K[0, 0] == pytest.approx(600, rel=0.01) and lens.K[1, 1] == pytest.approx(600, rel=0.01)
    assert lens.dist[0] == pytest.approx(-0.3, abs=0.03)
    assert lens.rms_px < 0.5


def test_a_tilted_board_is_found_and_refined():
    from tools.lens_calibration import find_board
    board = chessboard_image(1920, 1080)
    src = np.float32([[0, 0], [1920, 0], [1920, 1080], [0, 1080]])
    dst = np.float32([[300, 120], [1000, 180], [980, 600], [320, 640]])
    H = cv2.getPerspectiveTransform(src, dst)
    frame = cv2.warpPerspective(board, H, SIZE, borderValue=90)
    frame = cv2.GaussianBlur(frame, (3, 3), 0)
    corners = find_board(frame)
    assert corners is not None and corners.shape == (PATTERN[0] * PATTERN[1], 2)
    found, ref = cv2.findChessboardCorners(board, PATTERN)
    truth = cv2.perspectiveTransform(ref.reshape(-1, 1, 2), H).reshape(-1, 2)
    d = np.hypot(*(corners[:, None, :] - truth[None, :, :]).T)
    assert d.min(axis=0).max() < 1.0      # each true corner has a found corner within 1 px


def test_no_board_no_corners():
    from tools.lens_calibration import find_board
    assert find_board(np.full((720, 1280), 128, np.uint8)) is None


def test_corners_covered_needs_all_four():
    p = ViewPicker(SIZE)
    for x, y in ((10, 10), (1200, 10), (10, 650)):
        p.add(np.array([[x, y], [x + 30, y], [x, y + 30], [x + 30, y + 30]], np.float32))
    assert not p.corners_covered
    p.add(np.array([[1200, 650], [1230, 650], [1200, 680], [1230, 680]], np.float32))
    assert p.corners_covered


def test_not_saved_without_the_corners_or_with_a_bad_lens():
    from core.lens import Lens
    from tools.lens_calibration import save_problem
    good = Lens(SIZE, K.copy(), DIST.copy(), 0.4)
    folding = Lens(SIZE, np.array([[300.0, 0, 640], [0, 300.0, 360], [0, 0, 1]]),
                   np.array([-0.35, 0.15, 0, 0, -0.03]), 0.4)
    p = ViewPicker(SIZE)
    assert "corner" in save_problem(good, p)
    p.covered[:] = True
    assert save_problem(good, p) is None
    assert "turns back" in save_problem(folding, p)
    assert "error" in save_problem(Lens(SIZE, K.copy(), DIST.copy(), 1.5), p)
