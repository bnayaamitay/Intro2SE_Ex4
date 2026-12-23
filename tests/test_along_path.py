"""The classic driver with the path along the road (issue #50): the far point from the path,
and in a corner turn the lane the controller sees (and the overlay draws) from the path, so a road
that runs across the view is followed."""
import dataclasses
import math

import numpy as np
import pytest

from core.controls import Command
from driver.birdseye import BirdsEye
from driver.driver import Driver
from driver.params import Params
from tests.synth import STYLES, corner_chain, make_bev_chain, render_frame, straight_chain

P = Params()
ON = dataclasses.replace(P, along_path=True)
BE = BirdsEye(P, P.calibration("car"))
DT = 0.05


def frame(chain):
    img = render_frame(make_bev_chain(P, chain), BE)
    img[(img == 150).all(axis=2)] = STYLES["white"][0]        # the sheet goes on past the view
    return img


def drive(d, img, n=8, t0=0.0):
    r = None
    for i in range(n):
        r = d.step(img, t0 + i * DT)
    return r


def test_switch_off_changes_nothing():
    img = frame(corner_chain(15.0, 90.0, -1, 22.0))
    a, b = drive(Driver(P, "car"), img), drive(Driver(dataclasses.replace(P, along_path=False), "car"), img)
    assert a.command == b.command and a.lane.far_point_cm == b.lane.far_point_cm


def test_far_point_follows_the_path_into_a_left_corner():
    r = drive(Driver(ON, "car"), frame(corner_chain(12.0, 90.0, -1, 20.0)))
    assert r.lane.far_point_cm is not None
    assert r.lane.far_point_cm[0] < -3.0              # around the corner, to the left
    assert r.lane.far_side_cm < -3.0
    assert r.far_image is not None


def test_in_a_corner_turn_the_lane_follows_a_road_across_the_view():
    # deep in a left turn: the road bends hard left from under the car and runs across the view
    chain = corner_chain(12.0, 150.0, -1, 0.0, after_cm=30.0, f0=-6.0)
    d = Driver(ON, "car")
    d.controller.corner_since, d.controller.corner_side = 0.0, -1
    r = drive(d, frame(chain), n=6)
    c = r.lane.center_bev
    assert len(c) > 10
    span_x = (c[:, 0].max() - c[:, 0].min()) / BE.px_per_cm
    span_y = (c[:, 1].max() - c[:, 1].min()) / BE.px_per_cm
    assert span_x > span_y                            # the line goes off sideways, as the road does
    assert r.lane.heading_deg is not None and r.lane.heading_deg < -30
    assert r.lane.target_cm is not None and r.lane.target_cm[0] < 0
    assert math.hypot(*r.lane.target_cm) == pytest.approx(P.steer_lookahead_cm, abs=1.0)


def test_normal_driving_keeps_the_row_lane_for_steering():
    img = frame(straight_chain(1.5))
    a, b = drive(Driver(ON, "car"), img), drive(Driver(P, "car"), img)
    assert a.lane.target_cm == pytest.approx(b.lane.target_cm)


def test_forget_motion_clears_the_path_memory():
    d = Driver(ON, "car")
    drive(d, frame(straight_chain()))
    assert len(d.path_finder.memory.carried()[0]) > 0
    d.forget_motion(Command(50, 0))
    assert len(d.path_finder.memory.carried()[0]) == 0
    assert d.path_finder.surface is None


def test_ran_moves_the_path_memory_by_the_given_command():
    """A replay (and the car session) tells the driver the command that really moved the car since the
    last frame: standing, the remembered road stays; driving, it comes nearer."""
    img, blank = frame(straight_chain()), np.full((360, 640, 3), 40, np.uint8)
    far = []
    for cmd in (Command(50, 0), Command(50, 20)):
        d = Driver(ON, "car")
        drive(d, img)
        d.ran(cmd)
        d.step(blank, 8 * DT + 0.2)
        far.append(d.path_finder.memory.carried()[0][:, 1].max())
    assert far[1] < far[0] - 3.0


# --- just out of a corner turn, one edge: the path steers ---------------------------------

class _StraightPath:
    """A path along a straight road whose center is 6 cm to the left."""
    xy = np.array([[-6.0, f] for f in np.arange(0.0, 30.0, 1.0)])
    seen_any = True
    length = 30.0

    def nearest_s(self, pts):
        return np.asarray(pts, float)[:, 1]

    def heading_at(self, s):
        return 0.0


def _one_edge(conf=None):
    from driver.lane import Confidence, LaneEstimate
    return LaneEstimate(np.zeros((5, 2)), conf or Confidence.ONE_EDGE, 0.4, (16.9, 9.0), 0.0, 12.4, 0.0)


AFTER = dataclasses.replace(ON, path_after_corner_s=2.0)


def test_just_out_of_a_corner_one_edge_steers_by_the_path():
    # Run 162323, 31.5 s: just out of a left corner one edge was read on the wrong side and put
    # the road 16.9 cm to the right; the path along the road had it 6 cm to the left, as it was
    d = Driver(AFTER, "car")
    d.controller._corner_end_t, d.controller._corner_end_side = 10.0, -1
    lane = d._with_path(_one_edge(), _StraightPath(), 10.5)
    assert lane.target_cm[0] == pytest.approx(-6.0, abs=0.5)


def test_later_or_with_both_edges_the_lane_steers():
    from driver.lane import Confidence
    d = Driver(AFTER, "car")
    d.controller._corner_end_t, d.controller._corner_end_side = 10.0, -1
    assert d._with_path(_one_edge(), _StraightPath(), 12.5).target_cm == (16.9, 9.0)
    assert d._with_path(_one_edge(Confidence.BOTH_EDGES), _StraightPath(), 10.5).target_cm == (16.9, 9.0)
    off = Driver(ON, "car")
    off.controller._corner_end_t, off.controller._corner_end_side = 10.0, -1
    assert off._with_path(_one_edge(), _StraightPath(), 10.5).target_cm == (16.9, 9.0)
    # out of a right corner the road to the right is where it should be: the lane steers
    right = Driver(AFTER, "car")
    right.controller._corner_end_t, right.controller._corner_end_side = 10.0, 1
    assert right._with_path(_one_edge(), _StraightPath(), 10.5).target_cm == (16.9, 9.0)


SEEDS = dataclasses.replace(AFTER, path_seeds_lane=True)


def test_the_path_puts_the_lane_back_on_its_side():
    # Run 193052, 39.3-41.4 s: out of the right U-turn one edge was read as the other side's;
    # the path steered for path_after_corner_s, but the lane went on looking around its own
    # wrong center, was still wrong when that time was up, and the car turned full left on a
    # straight. The path also gives the lane its center for the next frame's search
    from driver.simple.path import cm_to_bev
    d = Driver(SEEDS, "car")
    d.controller._corner_end_t, d.controller._corner_end_side = 10.0, -1
    d._with_path(_one_edge(), _StraightPath(), 10.5)
    rows = np.array([d.birdseye.forward_cm_to_row(f) for f in (8.0, 15.0, 25.0)])
    want = cm_to_bev(d.birdseye, np.array([[-6.0, f] for f in (8.0, 15.0, 25.0)]))[:, 0]
    assert np.polyval(d.lane_finder.prev_coeffs, rows) == pytest.approx(want, abs=1.0)


def test_without_the_switch_or_in_a_turn_the_lane_keeps_its_memory():
    d = Driver(AFTER, "car")
    d.controller._corner_end_t, d.controller._corner_end_side = 10.0, -1
    d._with_path(_one_edge(), _StraightPath(), 10.5)
    assert d.lane_finder.prev_coeffs is None
    turning = Driver(SEEDS, "car")
    turning.controller.corner_since, turning.controller.corner_side = 10.0, -1
    turning._with_path(_one_edge(), _StraightPath(), 10.5)
    assert turning.lane_finder.prev_coeffs is None      # in the turn itself the path only steers
