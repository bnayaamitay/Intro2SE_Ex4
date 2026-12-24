"""The car's path on the mat from a phone video taken from above, on a made-up mat and phone."""

import math

import cv2
import numpy as np
import pytest

from sim.draw import render_texture
from sim.track import load_track
from tools import phone_path as pp

SIZE = (624, 352)                   # width, height of a WhatsApp video
SHEET = (100.0, 70.0)
FOCAL = pp.FOCAL_PER_SIDE * max(SIZE)


@pytest.fixture(scope="module")
def texture():
    return render_texture(load_track("real_mat"), ppc=10.0)


def _camera(eye, look, roll_deg=0.0):
    """(R, t) of a phone at eye (x, y, height) cm looking at the mat point look.
    Mat frame: x right, y down the sheet, z into the table (so the phone is at z < 0)."""
    centre = np.array([eye[0], eye[1], -eye[2]], float)
    forward = np.array([look[0], look[1], 0.0]) - centre
    forward /= np.linalg.norm(forward)
    r = math.radians(roll_deg)
    down_guess = np.array([-math.sin(r), math.cos(r), 0.0])
    right = np.cross(down_guess, forward)
    right /= np.linalg.norm(right)
    R = np.stack([right, np.cross(forward, right), forward])
    return R, -R @ centre


def _project(points_cm, height_cm, pose):
    R, t = pose
    p = np.c_[points_cm, np.full(len(points_cm), -height_cm)] @ R.T + t
    return p[:, :2] / p[:, 2:] * FOCAL + np.array(SIZE) / 2


def _view(texture, pose, car=None):
    """What the phone sees: the floor and mat, and the car (x, y, heading) 2 cm above them."""
    R, t = pose
    K = np.array([[FOCAL, 0, SIZE[0] / 2], [0, FOCAL, SIZE[1] / 2], [0, 0, 1.0]])
    cm_of_px = np.array([[1 / texture.ppc, 0, texture.origin_cm[0]], [0, 1 / texture.ppc, texture.origin_cm[1]],
                         [0, 0, 1.0]])
    H = K @ np.column_stack([R[:, 0], R[:, 1], t]) @ cm_of_px
    frame = cv2.warpPerspective(texture.image, H, SIZE, flags=cv2.INTER_LINEAR)
    if car is not None:
        x, y, heading = car
        c, s = math.cos(heading), math.sin(heading)
        rot = np.array([[c, -s], [s, c]])
        for (x0, x1), colour in (((-2.5, 0.0), (30, 30, 30)), ((0.0, 2.5), (20, 200, 240))):
            box = np.array([[x0, -1.3], [x1, -1.3], [x1, 1.3], [x0, 1.3]]) @ rot.T + (x, y)
            cv2.fillConvexPoly(frame, np.round(_project(box, pp.CAR_HEIGHT_CM, pose) * 16).astype(np.int32),
                               colour, cv2.LINE_AA, 4)
    return frame


def _hand(i):
    """A hand-held phone: it drifts, turns and changes height."""
    return _camera((50 + 8 * math.sin(i / 9), 45 + 6 * math.cos(i / 13), 105 + 5 * math.sin(i / 17)),
                   (50 + 2 * math.sin(i / 7), 35 + 1.5 * math.cos(i / 5)), 3 * math.sin(i / 11))


def _corners(pose):
    w, h = SHEET
    return _project(np.array([[0, 0], [w, 0], [w, h], [0, h]], float), 0.0, pose)


def test_the_sheet_is_found_by_its_colour(texture):
    pose = _hand(3)
    got = pp.find_sheet(_view(texture, pose))
    assert np.abs(got - _corners(pose)).max() < 2.0


def test_a_sheet_that_leaves_the_frame_is_not_taken(texture):
    assert pp.find_sheet(_view(texture, _camera((20, 35, 70), (15, 35)))) is None
    assert pp.find_sheet(np.zeros((SIZE[1], SIZE[0], 3), np.uint8)) is None


def test_the_long_side_is_x_also_when_the_phone_stands_and_flip_turns_it(texture):
    corners = np.float32([[50, 20], [190, 20], [190, 220], [50, 220]])     # a sheet seen upright
    H = pp.sheet_homography(corners, SHEET)
    at = lambda p, H=H: cv2.perspectiveTransform(np.float32([[p]]), H)[0, 0] / pp.PPC
    assert at((190, 20)) == pytest.approx((0, 0), abs=0.01)
    assert at((190, 220)) == pytest.approx((100, 0), abs=0.01)
    flipped = pp.sheet_homography(corners, SHEET, flip=True)
    assert at((190, 20), flipped) == pytest.approx((100, 70), abs=0.01)


def test_the_path_and_speed_are_recovered_from_a_moving_phone(texture):
    radius, speed, centre = 15.0, 3.0, np.array([50.0, 30.0])

    def truth(t):
        a = speed * t / radius - math.pi / 2
        return centre + radius * np.array([math.cos(a), math.sin(a)]), a + math.pi / 2

    frames = []
    for i in range(120):
        p, heading = truth(i / 10)
        frames.append((i / 10, _view(texture, _hand(i), (p[0], p[1], heading))))
    ref = pp.choose_reference(frames[::15])
    mat = pp.Mat(ref[1], ref[2], SHEET)
    track = pp.make_track(np.array([mat.observe(t, f) for t, f in frames]))
    inner = (track.t > 1) & (track.t < 11)
    want = np.array([truth(t)[0] for t in track.t[inner]])
    error = np.hypot(track.x[inner] - want[:, 0], track.y[inner] - want[:, 1])
    assert error.max() < 0.6 and np.median(error) < 0.35
    assert np.median(track.speed[inner]) == pytest.approx(speed, rel=0.05)


def test_the_height_correction_pulls_toward_the_phone():
    # phone 100 cm up over (50, 35): a car 2 cm up is seen 2 % too far from that point
    x, y = pp.correct_height(np.array([60.0]), np.array([40.0]), np.array([50.0]), np.array([35.0]), 100.0, 2.0)
    assert (x[0], y[0]) == pytest.approx((59.8, 39.9))


def test_jumps_are_dropped():
    t = np.arange(0, 10, 0.1)
    obs = np.c_[t, 10 + 3 * t, np.full(len(t), 20.0), np.full(len(t), 12.0), np.full(len(t), 50.0),
                np.full(len(t), 35.0), np.full(len(t), 100.0)]
    obs[50, 1:3] = (90, 60)
    track = pp.make_track(obs, car_height_cm=0.0)
    assert np.nanmax(np.abs(track.y - 20)) < 0.01


def test_a_car_seen_only_now_and_then_is_said_so():
    t = np.arange(0, 60, 0.4)
    obs = np.c_[t, 10 + 0.5 * t, np.full(len(t), 20.0), np.full(len(t), 12.0), np.full(len(t), 50.0),
                np.full(len(t), 35.0), np.full(len(t), 100.0)]
    with pytest.raises(ValueError, match="not found in enough frames"):
        pp.make_track(obs, car_height_cm=0.0)


def _commands():
    """A recording: straight at 6 %, a right lock, straight at 7 %, a left lock."""
    T = np.arange(20.0, 80.0, 0.05)
    W = np.full(len(T), 50.0)
    W[(T >= 30) & (T < 42)] = 100
    W[(T >= 55) & (T < 63)] = 0
    V = np.where(T < 48, 6.05, 7.06)
    V[T < 22] = 0
    return T, W, V


def _driven(T, W, V, radius=10.0):
    """The path of a car that obeys them at once: 2.5 cm/s at 6 %, 4 cm/s at 7 %."""
    speed = np.where(V > 6.5, 4.0, np.where(V > 0, 2.5, 0.0))
    turn = np.where(W >= 99, 1, np.where(W <= 1, -1, 0)) * speed / radius
    head = np.cumsum(turn) * 0.05
    return pp.Track(T, np.cumsum(speed * np.cos(head)) * 0.05, np.cumsum(speed * np.sin(head)) * 0.05,
                    speed, head, turn)


def test_the_time_between_the_phone_and_the_recording():
    T, W, V = _commands()
    car = _driven(T, W, V)
    phone = car.shifted(pp.TURN_LAG_S - 34.2)    # recording time = video time + 34.2, the car turning late
    offset, likeness = pp.time_offset(phone, T, W)
    assert offset == pytest.approx(34.2, abs=0.11)
    assert likeness > 0.9


def test_the_full_locks_table():
    T, W, V = _commands()
    right, left = pp.lock_table(_driven(T, W, V), T, W, V)
    assert (right.side, left.side) == ("right", "left")
    assert (right.start, right.end) == pytest.approx((30.0, 42.0), abs=0.1)
    assert right.turned_deg == pytest.approx(math.degrees(2.5 * 12 / 10), rel=0.02)
    assert right.speed == pytest.approx(2.5, rel=0.01)
    assert right.deg_s == pytest.approx(math.degrees(0.25), rel=0.02)
    assert right.radius_cm == pytest.approx(10.0, rel=0.02)
    assert left.radius_cm == pytest.approx(10.0, rel=0.02)
    assert left.turned_deg < 0


def test_the_steady_speeds_nearly_straight():
    T, W, V = _commands()
    got = pp.steady_speeds(_driven(T, W, V), T, W, V)
    assert got[6][0] == pytest.approx(2.5, rel=0.01)
    assert got[7][0] == pytest.approx(4.0, rel=0.01)
    assert set(got) == {6, 7}


def test_no_frame_with_the_whole_sheet_is_said_in_a_sentence(monkeypatch, capsys, tmp_path):
    black = np.zeros((SIZE[1], SIZE[0], 3), np.uint8)
    monkeypatch.setattr(pp, "sample_frames", lambda video, every_s: iter([(0.5, black), (2.0, black)]))
    assert pp.main(["--video", "clip.mp4", "--out", str(tmp_path)]) != 0
    said = capsys.readouterr()
    assert "whole sheet" in said.err and "Traceback" not in said.err
    assert not list(tmp_path.iterdir())


def test_the_picture_and_table_are_written(tmp_path):
    T, W, V = _commands()
    pp.write_results(tmp_path, "my drive", np.zeros((700, 1000, 3), np.uint8), _driven(T, W, V))
    rows = (tmp_path / "my drive_path.csv").read_text(encoding="utf-8").splitlines()
    assert rows[0] == "time,x_cm,y_cm,heading_deg,speed_cm_s" and len(rows) == len(T) + 1
    assert (tmp_path / "my drive_path.png").stat().st_size > 1000
