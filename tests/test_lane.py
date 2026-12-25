import dataclasses, math, cv2, numpy as np, pytest
from tests.traced_world import traced_params as Params
from driver.lane import LaneFinder, Confidence
from tests.synth import make_bev

P = Params()
W_PX, PPC = 320, 4.0

def finder():
    return LaneFinder(P, PPC, P.bev_near_cm)

def run(f, img, times=1):
    valid = np.ones(img.shape[:2], bool)
    for _ in range(times):
        est = f.find(img, valid)
    return est

def offset_for(center_cm):            # expected center_offset for a lateral center in cm
    return center_cm * PPC / (W_PX / 2)

@pytest.mark.parametrize("style", ["dark", "white"])
def test_straight_road_both_styles(style):
    est = run(finder(), make_bev(P, style=style))
    assert est.confidence == Confidence.BOTH_EDGES
    assert est.center_offset == pytest.approx(0.0, abs=0.03)
    assert est.road_width_cm == pytest.approx(30.0, rel=0.1)

def test_shifted_road():
    est = run(finder(), make_bev(P, center_cm=lambda f: 6.0))
    assert est.center_offset == pytest.approx(offset_for(6.0), abs=0.03)

def test_right_curve_bends_right_and_has_curvature():
    R = 50.0                                          # radius in cm, curving right
    est = run(finder(), make_bev(P, center_cm=lambda f: R - math.sqrt(max(R * R - (f - 8) ** 2, 0))))
    assert est.center_offset > 0.02 and est.curvature == pytest.approx(1 / R, rel=0.4)

def test_missing_left_edge_uses_dashes():
    est = run(finder(), make_bev(P, edges=("right",)))
    assert est.confidence == Confidence.DASHES
    assert est.center_offset == pytest.approx(0.0, abs=0.04)

def test_one_edge_no_dashes_uses_learned_width():
    f = finder()
    run(f, make_bev(P), times=5)                      # learn the width first
    est = run(f, make_bev(P, edges=("right",), dashes=False))
    assert est.confidence == Confidence.ONE_EDGE
    assert est.center_offset == pytest.approx(0.0, abs=0.05)

@pytest.mark.parametrize("extra", ["chevrons", "checkered", "crossing"])
def test_road_markings_are_not_dashes(extra):
    est = run(finder(), make_bev(P, extras=(extra,)))
    assert est.center_offset == pytest.approx(0.0, abs=0.04)
    assert est.confidence == Confidence.BOTH_EDGES

def test_neighbor_road_is_ignored():
    est = run(finder(), make_bev(P, neighbor_offset_cm=40.0))
    assert est.center_offset == pytest.approx(0.0, abs=0.04)

@pytest.mark.parametrize("extra", [None, "chevrons"])
def test_turn_case_edges_leave_frame(extra):
    f = finder()
    run(f, make_bev(P, neighbor_offset_cm=40.0), times=3)
    img = make_bev(P, neighbor_offset_cm=40.0, edge_until_cm=20.0, extras=(extra,) if extra else ())
    est = run(f, img)
    assert est.center_offset == pytest.approx(0.0, abs=0.05)

def test_width_and_dash_size_change_along_the_road():
    img = make_bev(P, width_cm=lambda f: 24.0 + 0.2 * f, dash_len_cm=4.0)
    est = run(finder(), img)
    assert est.confidence == Confidence.BOTH_EDGES
    assert est.center_offset == pytest.approx(0.0, abs=0.04)

@pytest.mark.parametrize("width", [18.0, 40.0])
def test_same_params_work_for_narrow_and_wide_roads(width):
    est = run(finder(), make_bev(P, width_cm=width, dash_len_cm=width / 5, line_cm=width / 20))
    assert est.confidence == Confidence.BOTH_EDGES
    assert est.road_width_cm == pytest.approx(width, rel=0.15)

@pytest.mark.parametrize("fill", [0, 128, 255])
def test_no_road_is_lost_without_errors(fill):
    img = np.full((400, 320, 3), fill, np.uint8)
    est = run(finder(), img)
    assert est.confidence == Confidence.LOST and est.center_offset is None
    assert est.center_bev.shape == (0, 2) and est.curvature == 0.0

def test_everything_is_a_line_is_lost():
    img = np.full((400, 320, 3), 60, np.uint8); img[-40:, :] = (60, 50, 45)
    img[:-40, :] = 235                                # all rows above the patch differ
    assert run(finder(), img).confidence == Confidence.LOST


def camera_view(f_per_px=370.0):
    """Valid mask like the real camera: near the car it sees only a narrow strip."""
    h, w = 400, 320
    rows = np.arange(h)
    forward = P.bev_near_cm + (h - rows) / PPC
    half = forward * 320.0 / f_per_px * PPC          # visible half-width in BEV px
    cols = np.abs(np.arange(w) - w / 2)
    return cols[None, :] <= half[:, None]


@pytest.mark.parametrize("extra", ["chevrons", "checkered"])
def test_startup_ignores_markings_in_front_when_edges_are_out_of_view(extra):
    # like the real mat: a 34 cm road, so its edges come into view only ~20 cm ahead,
    # while markings right in front of the car are already visible
    img = make_bev(P, width_cm=34.0, extras=(extra,), extras_from_cm=P.bev_near_cm - 2)
    est = finder().find(img, camera_view())
    assert est.confidence == Confidence.BOTH_EDGES
    assert est.road_width_cm == pytest.approx(34.0, rel=0.1)


def test_two_lines_much_closer_than_the_known_width_are_not_the_road():
    # like the start line under a low camera: its squares join into two parallel lines
    # right in front of the car, much closer together than the road is wide
    from driver.lane import _Row
    W = 40.0 * PPC                                  # the pair is 25 cm apart
    narrow = [_Row(y, left=100.0, right=200.0, dash=150.0) for y in range(399, 370, -4)]
    road = [_Row(y, left=100.0, right=100.0 + W) for y in range(370, 340, -4)]
    widths = finder()._drop_false_pairs(narrow + road, W)
    assert all(q.left is None and q.right is None for q in narrow)
    assert all(q.center == 150.0 and q.rule == Confidence.DASHES for q in narrow)
    assert all(q.left == 100.0 and q.right == 100.0 + W for q in road)
    assert widths == pytest.approx([100.0] * len(narrow))   # still measured, for a road that narrows


@pytest.mark.parametrize("left, right, stays", [(105.0, 200.0, "left"), (160.0, 252.0, "right"),
                                                (130.0, 220.0, None),     # neither is where it was
                                                (118.0, 236.0, None)])    # both are: a road that became narrower
def test_of_two_lines_too_close_together_the_known_side_of_the_road_stays(left, right, stays):
    from driver.lane import _Row
    W = 40.0 * PPC
    f = LaneFinder(dataclasses.replace(P, pair_keep_frac=0.15), PPC, P.bev_near_cm)
    f.seed(np.array([(180.0, y) for y in range(399, 200, -4)]))     # the last frame's road: 100 to 260
    rows = [_Row(y, left=left, right=right) for y in range(399, 370, -4)]
    f._drop_false_pairs(rows, W)
    want = {"left": (left, None, left + W / 2), "right": (None, right, right - W / 2), None: (None, None, None)}[stays]
    assert all((q.left, q.right, q.center) == want for q in rows)
    assert all(q.rule == (None if stays is None else Confidence.ONE_EDGE) for q in rows)


@pytest.mark.parametrize("keep, confidence", [(0.0, Confidence.LOST), (0.15, Confidence.ONE_EDGE)])
def test_dashes_that_join_into_one_line_do_not_hide_the_road(keep, confidence):
    # a board drawn by hand: the dashes right of the road's middle, for one frame without gaps between them
    f = LaneFinder(dataclasses.replace(P, pair_keep_frac=keep), PPC, P.bev_near_cm)
    run(f, make_bev(P, dash_offset_cm=5.0), times=5)
    est = run(f, make_bev(P, dash_offset_cm=5.0, dash_gap_cm=0.0, edges=("left",)))
    assert est.confidence == confidence
    if keep:
        assert est.center_offset == pytest.approx(0.0, abs=0.04)


def test_border_of_the_camera_view_is_not_an_edge():
    # Real warps blend the last pixels inside the view with the black outside.
    valid = camera_view()
    img = make_bev(P, width_cm=34.0, extras=("chevrons",), extras_from_cm=P.bev_near_cm - 2)
    img[~valid] = 0
    inner = cv2.erode(valid.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    rim = valid & ~inner
    img[rim] = (img[rim] * 0.4).astype(np.uint8)
    est = finder().find(img, valid)
    assert est.confidence == Confidence.BOTH_EDGES
    assert est.road_width_cm == pytest.approx(34.0, rel=0.1)


def test_dashes_far_from_the_edges_midpoint_lower_confidence():
    # Review finding: the sanity check could never fire. A dashed line 0.3 W off the
    # midpoint (a neighbor's dashes, or a badly drawn line) must lower the confidence.
    est = run(finder(), make_bev(P, dash_offset_cm=9.0))
    assert est.confidence == Confidence.DASHES
    assert est.center_offset == pytest.approx(0.0, abs=0.04)       # still the edges' midpoint


def tilted(deg, around_cm=P.steer_lookahead_cm):      # turned about the steering point
    k = math.tan(math.radians(deg))
    return lambda f: k * (f - around_cm)


def test_heading_of_a_straight_lane_is_zero():
    est = run(finder(), make_bev(P))
    assert abs(est.heading_deg) < 3


@pytest.mark.parametrize("deg", [30.0, -30.0])
def test_heading_of_a_tilted_lane(deg):
    est = run(finder(), make_bev(P, center_cm=tilted(deg)))
    assert est.heading_deg == pytest.approx(deg, abs=3)


def test_heading_is_not_smoothed():
    f = finder()
    run(f, make_bev(P), times=3)
    est = run(f, make_bev(P, center_cm=tilted(20.0)))
    smoothed = math.degrees(math.atan(-np.polyfit(est.center_bev[:, 1], est.center_bev[:, 0], 1)[0]))
    assert smoothed < 13                                   # the center line is smoothed...
    assert est.heading_deg == pytest.approx(20.0, abs=3)   # ...the heading is not


def test_lost_has_no_heading():
    est = run(finder(), np.zeros((int(P.bev_length_cm * PPC), W_PX, 3), np.uint8))
    assert est.confidence == Confidence.LOST and est.heading_deg is None
