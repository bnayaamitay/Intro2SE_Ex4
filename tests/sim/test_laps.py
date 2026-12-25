"""The real car's place on its board (sim/place.py) and its laps (sim/laps.py), on pictures drawn from the boards."""

import math
import time

import cv2
import numpy as np
import pytest

from driver.birdseye import BirdsEye
from driver.camera import car_calibration
from driver.params import Params
from sim.car_session import UNMEASURED
from sim.laps import STOPPED_S, UNPLACED_S, LapCounter, LapState, LapWatch
from sim.place import Board, LapTimes, Placer

FLOOR, PINK, WHITE_PAPER, LINE = (150, 155, 160), (165, 150, 215), (235, 235, 235), (40, 40, 40)
CALIBRATION = car_calibration(UNMEASURED, None)
EYE = BirdsEye(Params(), CALIBRATION)
MAT, MAT2, WHITE = (Board(name) for name in ("real_mat", "real_mat2", "real_board"))


def picture(board, x, y, heading):
    """What the bird's-eye view shows from this place on the board (scale 1: the map's own cm)."""
    h, w = EYE.valid.shape
    c, s = math.cos(heading), math.sin(heading)

    def px(points):
        d = np.asarray(points, float) - (x, y)
        ahead, right = d @ (c, s), d @ (-s, c)
        return np.round(np.c_[w / 2 + right * EYE.px_per_cm, h - (ahead - EYE.near_cm) * EYE.px_per_cm] * 16).astype(np.int32)

    img = np.full((h, w, 3), FLOOR, np.uint8)
    sw, sh = board.track.sheet_cm
    cv2.fillPoly(img, [px([(0, 0), (sw, 0), (sw, sh), (0, sh)])], PINK if board.pink else WHITE_PAPER, cv2.LINE_AA, 4)
    for line in (board.track.left_line, board.track.right_line):
        cv2.polylines(img, [px(line)], True, LINE, 4, cv2.LINE_AA, 4)
    for dash in board.track.dashes or []:
        cv2.fillPoly(img, [px(dash)], LINE, cv2.LINE_AA, 4)
    img[~EYE.valid] = 0
    return img


def on_road(board, s):
    """(x, y, heading) of the center line at s."""
    i = int(np.searchsorted(board.s, s % board.length)) % len(board.s)
    return (*board.points[i], board.headings[i])


class Drive:
    """A car on the center line of a board, seen by a counter (or a placer)."""

    def __init__(self, board, counter, s=0.0, fps=12.0):
        self.board, self.counter, self.s, self.dt, self.t = board, counter, s, 1.0 / fps, 0.0
        self.heading = on_road(board, s)[2]

    def go(self, cm, cm_s=20.0, hidden=False, driving=True):
        for _ in range(max(1, round(cm / cm_s / self.dt))):
            self.frame(cm_s * self.dt, hidden, driving)
        return self.counter.state

    def stand(self, seconds, **how):
        for _ in range(round(seconds / self.dt)):
            self.frame(0.0, driving=False, **how)
        return self.counter.state

    def frame(self, cm, hidden=False, driving=True):
        self.s += cm
        self.t += self.dt
        x, y, heading = on_road(self.board, self.s)
        turned = (heading - self.heading + math.pi) % (2 * math.pi) - math.pi
        self.heading = heading
        view = np.full((*EYE.valid.shape, 3), FLOOR, np.uint8) if hidden else picture(self.board, x, y, heading)
        self.counter.feed(self.t, view, turned, cm, driving)


def counter(*boards):
    return LapCounter(boards or (MAT, MAT2, WHITE), EYE, scale=1.0)


# --- the place ----------------------------------------------------------------------------

@pytest.mark.parametrize("board, s", [(MAT, 40.0), (MAT, 150.0), (MAT2, 100.0), (WHITE, 200.0)])
def test_the_car_is_found_and_followed_on_its_own_board(board, s):
    placer = Placer((MAT, MAT2, WHITE), EYE, scale=1.0)
    heading = on_road(board, s)[2]
    for i in range(40):                                     # 1.5 cm a frame
        x, y, now = on_road(board, s + 1.5 * i)
        best = placer.feed(0.08 * i, picture(board, x, y, now), (now - heading + math.pi) % (2 * math.pi) - math.pi, 1.5)
        heading = now
    assert placer.sure and best.board is board
    assert math.hypot(best.p[0] - x, best.p[1] - y) < 0.5
    assert best.way == pytest.approx(1.5 * 39, abs=2.5)


def test_beside_another_road_the_place_is_on_the_one_that_goes_the_cars_way():
    """At a U-turn two roads lie side by side, 12 cm apart: a car near the line between them drives on its own."""
    x, y, heading = on_road(MAT, 60.0)
    assert MAT.along(x, y, heading) == pytest.approx(60.0, abs=1.0)
    assert abs(MAT.along(x, y, heading + math.pi) - 60.0) > 5.0


# --- the laps ----------------------------------------------------------------------------

def test_the_laps_are_counted_and_timed():
    laps = counter()
    drive = Drive(MAT, laps, s=10.0)
    drive.stand(2.0)
    assert laps.state == LapState()
    drive.go(MAT.length - 20.0)
    assert laps.state.laps == 0 and laps.state.board == "real_mat"
    drive.go(30.0)
    assert laps.state.laps == 1
    assert laps.state.last_s == pytest.approx(MAT.length / 20.0, abs=0.3)
    drive.go(MAT.length, cm_s=25.0)
    assert laps.state.laps == 2
    assert laps.state.last_s == pytest.approx(MAT.length / 25.0, abs=0.5)
    assert laps.state.best_s == laps.state.last_s


def test_a_lap_counts_although_the_car_was_lost_at_its_end():
    laps = counter()
    drive = Drive(MAT, laps)
    drive.stand(2.0)
    drive.go(MAT.length - 30.0)
    drive.go(40.0, hidden=True)             # 2 s without a line in the picture
    state = drive.go(60.0)
    assert state.laps == 1 and state.board == "real_mat"
    assert state.last_s == pytest.approx(MAT.length / 20.0, abs=1.0)


def test_a_car_that_stood_begins_at_no_laps_and_keeps_the_best_one():
    laps = counter()
    drive = Drive(WHITE, laps)
    drive.stand(1.0)
    state = drive.go(WHITE.length + 10.0)
    assert state.laps == 1
    assert drive.stand(STOPPED_S + 0.5).laps == 1       # it still says how many there were
    drive.s = 100.0                                     # carried elsewhere
    drive.stand(2.0)
    again = drive.go(WHITE.length - 40.0, cm_s=30.0)
    assert again.laps == 0 and again.last_s is None and again.best_s == state.best_s
    assert drive.go(50.0).laps == 1


@pytest.mark.parametrize("board, share, put", [(MAT, 0.6, 20.0), (MAT, 0.8, 20.0), (WHITE, 0.8, 70.0)])
def test_a_car_that_is_carried_back_did_not_drive_a_lap(board, share, put):
    """Stopped late in a lap, the shorter way back to the start leads on over the lap's end: it counted as a lap, and
    its time as the best one."""
    laps = counter()
    drive = Drive(board, laps)
    drive.stand(1.0)
    before = drive.go((1.0 + share) * board.length)
    assert before.laps == 1 and before.last_s == before.best_s
    drive.stand(1.5, hidden=True)                       # in the hand
    drive.s, drive.heading = put, on_road(board, put)[2]
    assert drive.stand(8.0) == before
    after = drive.go(board.length + 10.0, cm_s=15.0)
    assert after.laps == 1 and after.last_s == pytest.approx(board.length / 15.0, abs=1.0)
    assert after.best_s == before.best_s


def test_the_best_lap_is_kept_while_the_car_is_not_found():
    laps = counter()
    drive = Drive(MAT, laps)
    drive.stand(1.0)
    best = drive.go(MAT.length + 10.0).best_s
    drive.stand(STOPPED_S + 1.0, hidden=True)
    unseen = drive.go(130.0, hidden=True)               # 6.5 s: counted by the turning, as on an unknown board
    assert unseen.board is None and unseen.best_s is None
    found = drive.go(100.0)
    assert found.board == "real_mat" and found.best_s == best


def test_on_another_board_the_best_lap_is_another_one():
    laps = counter()
    drive = Drive(MAT, laps)
    drive.stand(1.0)
    best = drive.go(MAT.length + 10.0).best_s
    drive.stand(STOPPED_S + 1.0, hidden=True)
    drive.board, drive.s, drive.heading = WHITE, 0.0, on_road(WHITE, 0.0)[2]
    state = drive.go(300.0)
    assert best is not None and state == LapState(board="real_board")
    white = drive.go(300.0, cm_s=30.0)
    assert white.laps == 1 and white.best_s == white.last_s < best
    drive.stand(STOPPED_S + 1.0, hidden=True)
    drive.board, drive.s, drive.heading = MAT, 0.0, on_road(MAT, 0.0)[2]
    assert drive.go(200.0, cm_s=30.0) == LapState(best_s=best, board="real_mat")        # each keeps its own


def test_with_a_new_view_of_the_camera_the_car_is_looked_for_again():
    laps = counter()
    drive = Drive(MAT, laps)
    drive.go(60.0)
    assert laps.placer.sure
    laps.set_view(EYE)
    assert not laps.placer.guesses
    assert drive.go(40.0).board == "real_mat" and laps.placer.sure


def test_a_short_stop_belongs_to_the_lap():
    laps = counter()
    drive = Drive(MAT, laps)
    drive.stand(1.0)
    drive.go(150.0)
    drive.stand(STOPPED_S - 1.0)
    assert drive.go(MAT.length - 140.0).laps == 1


def test_on_an_unknown_board_the_turning_counts():
    laps = counter(MAT2)                                # MAT is not among the known ones
    drive = Drive(WHITE, laps)
    drive.go(WHITE.length * 0.8)
    assert laps.state.laps == 0
    state = drive.go(WHITE.length * 0.25)
    assert state.laps == 1 and state.board is None
    assert WHITE.length * 0.8 / 20.0 > UNPLACED_S


def test_restart_forgets_everything():
    laps = counter()
    drive = Drive(MAT, laps)
    drive.go(MAT.length + 10.0)
    assert laps.state.laps == 1
    laps.reset()
    assert laps.state == LapState()


def test_lap_times_are_between_the_same_places():
    times = LapTimes(5.0, 100.0, length=200.0, early=10.0)
    for i in range(1, 101):                             # 10 cm/s, a frame a second
        times.drive(100.0 + i, 5.0 + 10.0 * i)
    assert times.took() == pytest.approx([20.0] * 5)
    copied = times.copy()
    copied.drive(300.0, 5.0 + 1200.0)
    assert len(copied.took()) == 6 and len(times.took()) == 5


# --- in a process of its own ------------------------------------------------------------------

def until(ready, seconds=20.0):
    end = time.monotonic() + seconds
    while not ready():
        assert time.monotonic() < end, "waited too long"
        time.sleep(0.01)


def test_the_watch_counts_in_its_own_process():
    watch = LapWatch(Params(), CALIBRATION, ("real_mat",), scale=1.0)
    try:
        for i in range(30):
            x, y, heading = on_road(MAT, 40.0 + 1.5 * i)
            view = picture(MAT, x, y, heading)
            watch.offer(0.08 * i, view, 0.0, 1.5, True)
            until(lambda: (watch._listen(), watch._waiting == 0)[1])        # every frame is counted, for the test
        assert watch.error is None and watch.state == LapState(board="real_mat")
        watch.offer(2.5, view, 0.0, 0.0, True)
        until(watch._pipe.poll)
        watch.reset()                                       # with an answer from before it still on its way
        watch._listen()
        assert watch.state == LapState() and watch._waiting == 0
        watch.offer(2.6, view, 0.0, 0.0, False)             # ...and the next one counts again
        watch.state = LapState(7)
        until(lambda: (watch._listen(), watch._waiting == 0)[1])
        assert watch.state == LapState()
    finally:
        watch.close()
    assert not watch._process.is_alive()
    watch.offer(9.0, view, 0.0, 0.0, True)                   # after the end: nothing happens
    watch.close()


def test_a_dead_counter_only_ends_the_count():
    watch = LapWatch(Params(), CALIBRATION, ("real_mat",))
    view = np.zeros((*EYE.valid.shape, 3), np.uint8)
    try:
        watch._process.terminate()
        watch._process.join(10.0)
        for i in range(5):
            watch.offer(0.1 * i, view, 0.0, 0.0, True)
        assert watch.error is not None
    finally:
        watch.close()


def test_offering_a_picture_never_waits():
    watch = LapWatch(Params(), CALIBRATION, ("real_mat",))
    view = np.zeros((*EYE.valid.shape, 3), np.uint8)
    try:
        watch.offer(0.0, view, 0.0, None, True)
        began = time.perf_counter()
        for i in range(1, 50):                          # the process has not even started
            watch.offer(0.04 * i, view, 0.5, 0.4, True)
        assert (time.perf_counter() - began) / 49 < 0.01
        assert watch._waiting <= 2
    finally:
        watch.close()
