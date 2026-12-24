"""Deep in a tight turn the car may cross the edge line it follows: the one line in view
is then on the far side from where the road is. Dashes seen beyond that line tell the side."""
import numpy as np

from driver.lane import Confidence, LaneFinder, _Row
from tests.traced_world import traced_params

PPC = 4.0
W = 100.0                                    # road width in px
ON = traced_params(one_edge_dash_side=True)
OFF = traced_params()


def one_edge_rows(edge_x=200.0, side="right", n=10):
    rows = []
    for k in range(n):
        r = _Row(380 - 10 * k)
        setattr(r, side, edge_x)
        r.center = edge_x - W / 2 if side == "right" else edge_x + W / 2
        r.rule = Confidence.ONE_EDGE
        rows.append(r)
    return rows


def dashes_at(x, rows_y, shape=(400, 320)):
    d = np.zeros(shape, bool)
    for y in rows_y:
        d[y, x - 1:x + 2] = True
    return d


def flip(p, rows, dash_px):
    LaneFinder(p, PPC, p.bev_near_cm)._flip_one_edge(rows, dash_px, W)
    return [r.center for r in rows]


def test_dashes_beyond_the_edge_move_the_road_there():
    rows = one_edge_rows()
    centers = flip(ON, rows, dashes_at(250, [380, 370, 360, 350]))
    assert centers[:4] == [250, 250, 250, 250]           # on the dashes
    assert centers[4:] == [250.0] * 6                    # half a road beyond the edge


def test_a_left_edge_flips_to_its_left():
    rows = one_edge_rows(edge_x=120.0, side="left")
    assert flip(ON, rows, dashes_at(70, [380, 370, 360]))[5] == 70.0


def test_a_couple_of_rows_are_not_enough():
    rows = one_edge_rows()
    assert flip(ON, rows, dashes_at(250, [380, 370]))[0] == 150.0


def test_dashes_on_the_road_side_keep_it():
    rows = one_edge_rows()
    for r in rows[:5]:
        r.rule, r.dash, r.center = Confidence.DASHES, 150.0, 150.0
    assert flip(ON, rows, dashes_at(250, [330, 320, 310]))[9] == 150.0


def test_switch_off_keeps_the_old_rule():
    rows = one_edge_rows()
    assert flip(OFF, rows, dashes_at(250, [380, 370, 360, 350]))[0] == 150.0


def test_the_move_along_the_edge_normal_keeps_the_side():
    rows = one_edge_rows()
    LaneFinder(ON, PPC, ON.bev_near_cm)._flip_one_edge(rows, dashes_at(250, [380, 370, 360, 350]), W)
    LaneFinder._normal_centers(rows, W)
    assert all(r.center > 200 for r in rows)                 # still beyond the edge line
    assert rows[0].center == 250                             # a row on a dash stays on it


def test_the_dashes_distance_does_not_bring_a_moved_row_back():
    # dash_first_rows centers a row with one edge by the dashes' distance from that edge, on the
    # edge's own side; a row whose road is beyond the line keeps its center
    rows = one_edge_rows(n=2)
    rows[0].flipped, rows[0].center = 1, 250.0
    LaneFinder(ON, PPC, ON.bev_near_cm)._use_halves(rows, {"right": 40.0})
    assert [r.center for r in rows] == [250.0, 160.0]
