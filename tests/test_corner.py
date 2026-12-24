"""A sharp 90 degree corner: the line across the road ahead, the side the road goes on,
and the full-lock turn at the right distance."""
import dataclasses

import cv2
import numpy as np
import pytest

from driver.lane import Confidence, LaneFinder
from driver.params import Params
from tests.synth import STYLES, make_bev
from tests.traced_world import traced_params

ON = traced_params(corner=True, corner_max_cm=80.0)
OFF = traced_params(corner_max_cm=80.0)
SURFACE, LINE, OUTSIDE = STYLES["white"]
W_CM, LINE_CM = 30.0, 1.5
REAL = dataclasses.replace(Params(), corner=True)     # the real car's view, for a road of the real size:
REAL_W_CM, REAL_LINE_CM = 12.0, 0.6


def corner_view(p, side=-1, across_cm=50.0, both_ways=False, floor=OUTSIDE, round_cm=0.0,
                w_cm=W_CM, line_cm=LINE_CM):
    """A road going straight ahead into a sharp corner to `side` (-1 left, +1 right): the
    line across the road `across_cm` ahead is the far edge of the road after the turn.
    floor: the color beyond the road (SURFACE: a mat, the road color past the lines).
    round_cm: the outer corner is an arc of this radius (the line across curves into the outer edge)."""
    ppc, near = p.bev_px_per_cm, p.bev_near_cm
    w, h = round(p.bev_width_cm * ppc), round(p.bev_length_cm * ppc)
    img = np.zeros((h, w, 3), np.uint8)
    img[:] = floor

    def px(lat, fwd):
        return int(round(w / 2 + lat * ppc)), int(round(h - (fwd - near) * ppc))

    half, far = w_cm / 2, p.bev_width_cm
    s = side
    near_edge = across_cm - w_cm                      # the near edge of the road after the turn
    cv2.rectangle(img, px(-half, near - 2), px(half, across_cm), SURFACE, -1)        # straight part
    lo, hi = (-far, half) if s < 0 else (-half, far)
    if both_ways:
        lo, hi = -far, far
    cv2.rectangle(img, px(lo, near_edge), px(hi, across_cm), SURFACE, -1)            # after the turn
    t = max(1, round(line_cm * ppc))
    outer, inner = -s * half, s * half                # outer edge goes on to the line across
    r = round_cm
    a, b = (lo, hi - r) if s < 0 else (lo + r, hi)
    cv2.line(img, px(a, across_cm), px(b, across_cm), LINE, t)                         # line across
    if not both_ways:
        cv2.line(img, px(outer, near - 2), px(outer, across_cm - r), LINE, t)
        if r > 0:                                     # the rounded outer corner
            cx, cy = px(outer + s * r, across_cm - r)
            rp = round(r * ppc)
            cv2.ellipse(img, (cx, cy), (rp, rp), 0, -90 if s < 0 else 180, 0 if s < 0 else 270, LINE, t)
    ends = [inner] if not both_ways else [-half, half]
    for e in ends:
        cv2.line(img, px(e, near - 2), px(e, near_edge), LINE, t)                     # stops at the inner corner
        cv2.line(img, px(e, near_edge), px(np.sign(e) * far, near_edge), LINE, t)
    f = near
    while f < across_cm - w_cm / 2:                   # dashes up the middle
        cv2.line(img, px(0, f), px(0, min(f + 6, across_cm - w_cm / 2)), LINE, t)
        f += 12
    return img


def find(p, img, frames=3):
    f = LaneFinder(p, p.bev_px_per_cm, p.bev_near_cm)
    valid = np.ones(img.shape[:2], bool)
    for _ in range(frames):
        est = f.find(img, valid)
    return est


def test_left_corner_is_found():
    est = find(ON, corner_view(ON, side=-1))
    assert est.corner_side == -1 and est.corner_cm == pytest.approx(50.0, abs=2.0)


def test_right_corner_is_found():
    est = find(ON, corner_view(ON, side=+1))
    assert est.corner_side == 1 and est.corner_cm == pytest.approx(50.0, abs=2.0)


def test_straight_road_has_no_corner():
    est = find(ON, make_bev(ON, style="white"))
    assert est.corner_cm is None and est.corner_side == 0


def test_line_across_with_road_both_ways_has_no_side():
    est = find(ON, corner_view(ON, side=-1, both_ways=True))
    assert est.corner_side == 0


def mat_corner(p, side, deg, across_cm=40.0, **size):
    """A corner on a mat (road color past the lines), seen from a car turned `deg` degrees
    at the lens: + turns the view counterclockwise, so the line across comes nearer on the left.
    The line is near (as when the turn starts): the road after the turn begins below the view."""
    img = corner_view(p, side=side, across_cm=across_cm, floor=SURFACE, **size)
    h, w = img.shape[:2]
    lens = (w / 2, h + p.bev_near_cm * p.bev_px_per_cm)
    m = cv2.getRotationMatrix2D(lens, deg, 1.0)
    return cv2.warpAffine(img, m, (w, h), flags=cv2.INTER_NEAREST, borderValue=tuple(int(v) for v in SURFACE))


def test_side_holds_when_the_line_goes_away_on_that_side():
    # a car already turning into the corner: the line across slants away on the corner's side
    for deg in (0.0, -10.0, -20.0):
        assert find(ON, mat_corner(ON, -1, deg)).corner_side == -1, deg
        assert find(ON, mat_corner(ON, +1, -deg)).corner_side == 1, deg


@pytest.mark.parametrize("side", [-1, 1])
def test_side_holds_when_the_line_comes_toward_the_car(side):
    # a corner of more than 90 degrees as the car stands: the line comes toward it on the open
    # side, and the road's own outer edge closes the other. Run 20261223_191311, 17.0 s: a right
    # corner's line came 16-26 degrees toward the car and gave no side in all 28 frames; the far
    # point (led off the mat by a joint between floor tiles) said left, and the car turned left
    for deg in (15.0, 20.0, 25.0):
        est = find(REAL, mat_corner(REAL, side, -side * deg, across_cm=18.0, w_cm=REAL_W_CM, line_cm=REAL_LINE_CM))
        assert est.corner_cm is not None and est.corner_side == side, deg


def side_of_edge(side, deg, radius_cm, ahead_cm=18.0, fades=True):
    """The corner side read from only the outer edge of a bend to `side`, ahead of a car that
    heads `deg` degrees out of the bend: the edge comes toward the car on the other side, and
    fades past the lane on the bend's own side (fades=False: it goes on there too)."""
    p = REAL
    ppc, near = p.bev_px_per_cm, p.bev_near_cm
    w, h = round(p.bev_width_cm * ppc), round(p.bev_length_cm * ppc)
    img, a = np.zeros((h, w), np.uint8), np.radians(deg)
    x, y = side * radius_cm * np.sin(a), ahead_cm - radius_cm * np.cos(a)     # the bend's middle
    cv2.circle(img, (round(w / 2 + x * ppc), round(h - (y - near) * ppc)), round(radius_cm * ppc), 1,
               round(REAL_LINE_CM * ppc))
    past = round(w / 2 + side * (REAL_W_CM / 2 + 0.5) * ppc)
    if fades and side > 0:
        img[:, past:] = 0
    elif fades:
        img[:, :past] = 0
    cm, got = LaneFinder(p, ppc, near)._corner(img > 0, np.ones((h, w), bool), w / 2, REAL_W_CM * ppc)
    assert cm is not None
    return got


@pytest.mark.parametrize("side", [-1, 1])
def test_no_road_where_the_outer_edge_of_a_bend_comes_in(side):
    # the line comes toward the car and nothing closes the other side: it is the edge of the
    # road the car is on, not a road going there (run 20261214_171943: in a right bend a
    # full-lock left turn would have started)
    for deg, radius in ((10.0, 60.0), (15.0, 100.0), (20.0, 200.0)):
        assert side_of_edge(side, deg, radius) != -side, (deg, radius)


@pytest.mark.parametrize("side", [-1, 1])
def test_no_side_where_both_ends_of_the_line_come_toward_the_car(side):
    # a round outer edge seen from the middle of the turn: one end steep enough to look closed,
    # the other not. No side (run 20261223_144744, 82.5 s and the same place in the next two
    # laps: in a right turn, 60 frames would have said left)
    for deg in (8.0, 12.0, 16.0):
        assert side_of_edge(side, deg, radius_cm=14.0, ahead_cm=14.5, fades=False) == 0, deg


def test_side_of_a_rounded_corner():
    # the line across curves into the outer edge: it is not straight, but it goes on to one side
    for side in (-1, 1):
        img = corner_view(ON, side=side, across_cm=40.0, floor=SURFACE, round_cm=20.0)
        est = find(ON, img)
        assert est.corner_cm is not None and est.corner_side == side, side


def test_switch_off_finds_nothing():
    est = find(OFF, corner_view(OFF, side=-1))
    assert est.corner_cm is None and est.corner_side == 0


# --- the turn (controller) ---------------------------------------------------

from driver.controller import Controller
from driver.lane import LaneEstimate

CP = traced_params(corner=True, speed_max=40.0)
DT = 0.05


def lane(conf=Confidence.BOTH_EDGES, x_cm=0.0, heading=0.0, corner_cm=None, side=0):
    if conf == Confidence.LOST:
        return LaneEstimate(np.zeros((0, 2)), conf, None, None, 0.0, 30.0, corner_cm=corner_cm, corner_side=side)
    return LaneEstimate(np.zeros((5, 2)), conf, x_cm / 40, (x_cm, 15.0), 0.0, 30.0, heading_deg=heading,
                        corner_cm=corner_cm, corner_side=side)


def drive(c, lanes, t0=0.0):
    out = []
    for i, l in enumerate(lanes):
        out.append(c.step(l, t0 + i * DT))
    return out, t0 + len(lanes) * DT


def warm(p=CP):
    c = Controller(p)
    _, t = drive(c, [lane()] * 40)
    return c, t


def test_far_corner_does_not_turn_yet():
    c, t = warm()
    cmds, _ = drive(c, [lane(corner_cm=30.0, side=-1)] * 3, t)
    assert not c.in_corner and abs(cmds[-1].wheel - 50) < 5


def test_corner_at_the_distance_turns_full_lock_to_its_side():
    c, t = warm()
    cmds, _ = drive(c, [lane(corner_cm=13.0, side=-1)], t)
    assert c.in_corner and cmds[-1].wheel == 0.0 and 0 < cmds[-1].speed <= CP.corner_speed
    c, t = warm()
    cmds, _ = drive(c, [lane(corner_cm=13.0, side=1)], t)
    assert cmds[-1].wheel == 100.0


def test_turn_holds_through_lost_frames():
    c, t = warm()
    _, t = drive(c, [lane(corner_cm=13.0, side=-1)], t)
    cmds, _ = drive(c, [lane(Confidence.LOST)] * 30, t)
    assert c.in_corner and all(m.wheel == 0.0 and m.speed > 0 for m in cmds)


def test_turn_ends_on_a_straight_lane_after_min_time():
    c, t = warm()
    _, t = drive(c, [lane(corner_cm=13.0, side=-1)], t)
    n = int(CP.corner_min_s / DT) - 2
    drive(c, [lane(heading=5.0)] * n, t)
    assert c.in_corner                                   # too early
    drive(c, [lane(heading=5.0)] * 4, t + n * DT)
    assert not c.in_corner


def test_a_slanted_lane_or_a_line_across_keeps_turning():
    c, t = warm()
    _, t = drive(c, [lane(corner_cm=13.0, side=-1)], t)
    _, t = drive(c, [lane(heading=-50.0)] * 40, t)
    assert c.in_corner
    drive(c, [lane(heading=0.0, corner_cm=20.0)] * 5, t)
    assert c.in_corner


def test_turn_ends_after_max_time():
    c, t = warm()
    _, t = drive(c, [lane(corner_cm=13.0, side=-1)], t)
    drive(c, [lane(Confidence.LOST)] * (int(CP.corner_max_s / DT) + 3), t)
    assert not c.in_corner


def test_speed_max_caps_driving():
    c, t = warm()
    cmds, _ = drive(c, [lane()] * 200, t)
    assert max(m.speed for m in cmds) <= CP.speed_max


def test_switch_off_ignores_corners():
    p = traced_params()
    c, t = warm(p)
    cmds, _ = drive(c, [lane(corner_cm=13.0, side=-1)] * 3, t)
    assert not c.in_corner and abs(cmds[-1].wheel - 50) < 5


def test_side_seen_before_counts_when_the_line_loses_it():
    # a slanted line: the side is clear far away, then it seems to go on both ways up close
    c, t = warm()
    _, t = drive(c, [lane(corner_cm=17.0, side=-1)] * 5, t)
    assert not c.in_corner
    cmds, _ = drive(c, [lane(corner_cm=13.0, side=0)], t)
    assert c.in_corner and cmds[-1].wheel == 0.0


def test_an_old_side_is_forgotten():
    c, t = warm()
    _, t = drive(c, [lane(corner_cm=17.0, side=-1)] * 5, t)
    _, t = drive(c, [lane()] * (int(CP.corner_side_keep_s / DT) + 5), t)
    cmds, _ = drive(c, [lane(corner_cm=13.0, side=0)], t)
    assert not c.in_corner and abs(cmds[-1].wheel - 50) < 5


def test_the_newest_side_counts():
    c, t = warm()
    _, t = drive(c, [lane(corner_cm=18.0, side=-1)] * 3, t)
    _, t = drive(c, [lane(corner_cm=17.0, side=1)] * 3, t)
    cmds, _ = drive(c, [lane(corner_cm=13.0, side=0)], t)
    assert c.in_corner and cmds[-1].wheel == 100.0


def test_a_line_across_with_no_side_ever_does_not_turn():
    c, t = warm()
    cmds, _ = drive(c, [lane(corner_cm=13.0, side=0)] * 5, t)
    assert not c.in_corner


def test_turn_does_not_end_on_a_lane_off_to_the_side():
    # a single line read as a lane far to the side is not the road straight ahead
    c, t = warm()
    _, t = drive(c, [lane(corner_cm=13.0, side=1)], t)
    _, t = drive(c, [lane(Confidence.ONE_EDGE, x_cm=-14.0, heading=0.0)] * 40, t)
    assert c.in_corner


def test_turn_does_not_end_on_one_frame():
    c, t = warm()
    _, t = drive(c, [lane(corner_cm=13.0, side=1)], t)
    _, t = drive(c, [lane(Confidence.LOST)] * 30, t)
    _, t = drive(c, [lane(heading=0.0)] + [lane(Confidence.LOST)] * 5, t)
    assert c.in_corner
    drive(c, [lane(heading=0.0)] * CP.corner_done_frames, t)
    assert not c.in_corner


def test_no_new_turn_right_after_one():
    c, t = warm()
    _, t = drive(c, [lane(corner_cm=13.0, side=1)], t)
    _, t = drive(c, [lane(heading=0.0)] * int(CP.corner_min_s / DT + 5), t)
    assert not c.in_corner
    _, t = drive(c, [lane(corner_cm=13.0, side=-1)] * 3, t)
    assert not c.in_corner                               # too soon: the last turn's own lines
    _, t = drive(c, [lane()] * int(CP.corner_rest_s / DT), t)
    cmds, _ = drive(c, [lane(corner_cm=13.0, side=-1)], t)
    assert c.in_corner and cmds[-1].wheel == 0.0


def test_slows_down_when_a_line_across_is_seen():
    # a line across in sight, its side not known yet: slow to the corner speed already
    p = traced_params(corner=True, speed_max=60.0, corner_speed=30.0)
    c, t = warm(p)
    cmds, t = drive(c, [lane()] * 60, t)
    assert cmds[-1].speed > 40
    cmds, _ = drive(c, [lane(corner_cm=p.corner_slow_cm - 2.0, side=0)] * 5, t)
    assert not c.in_corner and cmds[-1].speed <= p.corner_speed


def test_a_line_across_far_away_does_not_slow():
    p = traced_params(corner=True, speed_max=60.0, corner_speed=30.0)
    c, t = warm(p)
    _, t = drive(c, [lane()] * 60, t)
    cmds, _ = drive(c, [lane(corner_cm=p.corner_slow_cm + 10.0, side=0)] * 5, t)
    assert cmds[-1].speed > 40


def test_stays_slow_through_a_frame_without_the_line():
    p = traced_params(corner=True, speed_max=60.0, corner_speed=30.0)
    c, t = warm(p)
    _, t = drive(c, [lane()] * 60, t)
    _, t = drive(c, [lane(corner_cm=p.corner_slow_cm - 2.0, side=0)] * 3, t)
    cmds, t = drive(c, [lane()] * 2, t)
    assert cmds[-1].speed <= p.corner_speed
    cmds, _ = drive(c, [lane()] * int(p.corner_side_keep_s / DT + 30), t)
    assert cmds[-1].speed > 40


def test_turn_ends_with_the_road_a_little_to_the_outer_side():
    # turned enough, but on the inner side: the road is 7 cm out (right, in a left turn)
    p = traced_params(corner=True, speed_max=40.0, corner_done_out_cm=10.0)
    c, t = warm(p)
    _, t = drive(c, [lane(corner_cm=13.0, side=-1)], t)
    _, t = drive(c, [lane(Confidence.ONE_EDGE, x_cm=7.0, heading=-15.0)] * 30, t)
    assert not c.in_corner


def test_turn_holds_with_the_road_a_little_further_in():
    p = traced_params(corner=True, speed_max=40.0, corner_done_out_cm=10.0)
    c, t = warm(p)
    _, t = drive(c, [lane(corner_cm=13.0, side=-1)], t)
    _, t = drive(c, [lane(Confidence.ONE_EDGE, x_cm=-7.0, heading=-15.0)] * 30, t)
    assert c.in_corner


def test_turn_holds_with_a_lane_far_to_the_outer_side():
    p = traced_params(corner=True, speed_max=40.0, corner_done_out_cm=10.0)
    c, t = warm(p)
    _, t = drive(c, [lane(corner_cm=13.0, side=1)], t)
    _, t = drive(c, [lane(Confidence.ONE_EDGE, x_cm=-14.0, heading=0.0)] * 40, t)
    assert c.in_corner


def test_no_end_to_the_outer_side_early_in_the_turn():
    # early in a turn the car cannot have turned enough: a lane read out there is a misreading
    p = traced_params(corner=True, speed_max=40.0, corner_done_out_cm=10.0, corner_done_out_s=3.0)
    c, t = warm(p)
    _, t = drive(c, [lane(corner_cm=13.0, side=-1)], t)
    _, t = drive(c, [lane(Confidence.ONE_EDGE, x_cm=7.0, heading=-15.0)] * 30, t)    # 1.5 s
    assert c.in_corner
    _, t = drive(c, [lane(Confidence.ONE_EDGE, x_cm=7.0, heading=-15.0)] * 40, t)    # 3.5 s
    assert not c.in_corner


def test_someone_else_driving_ends_the_turn():
    # a hand-back (manual, pause, put-back) mid-turn: the car is somewhere else now
    c, t = warm()
    _, t = drive(c, [lane(corner_cm=13.0, side=-1)], t)
    assert c.in_corner
    c.forget_motion(c.last)
    cmds, _ = drive(c, [lane(x_cm=6.0)] * 5, t)
    assert not c.in_corner and cmds[-1].wheel > 50


def test_a_doubt_from_before_the_turn_does_not_hold_it():
    # a push noticed just before the corner: during our own turn one edge line ends it as usual
    c, t = warm()
    _, t = drive(c, [lane(heading=60.0)] * 2, t)
    assert c.doubting
    _, t = drive(c, [lane(heading=60.0, corner_cm=13.0, side=-1)], t)
    assert c.in_corner
    drive(c, [lane(Confidence.ONE_EDGE)] * (int(CP.corner_min_s / DT) + 5), t)
    assert not c.in_corner


def faded_corner(p, side, round_cm=0.0):
    """A corner on a mat whose line across fades out past the lane on the corner's side (far
    and blurred on the real mat, car_20261215_150044): only the outer edge, bending into
    the line across, says which way the road goes."""
    img = corner_view(p, side=side, across_cm=40.0, floor=SURFACE, round_cm=round_cm)
    ppc, w = p.bev_px_per_cm, img.shape[1]
    x = int(round(w / 2 + side * (W_CM / 2 + 1.0) * ppc))
    if side > 0:
        img[:, x:] = SURFACE
    else:
        img[:, :x] = SURFACE
    return img


def test_side_from_the_outer_edge_when_the_line_fades_on_the_open_side():
    for side in (-1, 1):
        for r in (0.0, 10.0):
            est = find(ON, faded_corner(ON, side, round_cm=r))
            assert est.corner_cm is not None and est.corner_side == side, (side, r)
