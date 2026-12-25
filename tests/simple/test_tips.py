"""A U-turn seen from its island's tip: the tips among the points, and their memory (#50)."""

import dataclasses

import cv2
import numpy as np
import pytest

from driver.birdseye import BirdsEye
from driver.params import Params
from driver.simple.params import SimpleParams
from driver.simple.path import cm_to_bev
from driver.simple.points import find_points
from tests.synth import STYLES, corner_chain, make_bev_chain, straight_chain

P = dataclasses.replace(Params(), uturn_cue=True)
SP = SimpleParams()
BE = BirdsEye(P, P.calibration("car"))
ISLAND_CM = 6.0                     # the real mat's islands (2026-12-15)


def _uturn(side, start_cm):
    """A straight, then 180 degrees around an island ISLAND_CM wide: the center line's radius is
    half the island plus half the road (12 cm)."""
    return corner_chain(ISLAND_CM / 2 + 6.0, 180.0, side, start_cm, after_cm=40.0)


def _tips(bev, params=P, valid=None):
    valid = np.ones(bev.shape[:2], bool) if valid is None else valid
    return find_points(bev, valid, params, SP, BE, None).tips


@pytest.mark.parametrize("side", [1, -1])
def test_a_u_turn_ahead_shows_its_islands_tip(side):
    tips = _tips(make_bev_chain(P, _uturn(side, 20.0)))
    assert len(tips) == 1
    assert tips[0].side == side
    # the island's tip: its apex half an island beyond where the turn starts, at the arc's center
    assert tips[0].apex[0] == pytest.approx(side * (ISLAND_CM / 2 + 6.0), abs=1.0)
    assert tips[0].apex[1] == pytest.approx(20.0 + ISLAND_CM / 2, abs=1.0)


def test_a_close_tip_cut_by_the_view_is_still_seen():
    # run 204554, 43.1 s: the tip only ~7 x 6 cm in view, too short to be an edge line
    tips = _tips(make_bev_chain(P, _uturn(1, 11.0)), valid=BE.valid.copy())
    assert [t.side for t in tips] == [1]


def _erase(bev, corners_cm):
    """Paint the road's color over a polygon (cm corners): a part of a line the view lost."""
    poly = np.rint(cm_to_bev(BE, np.array(corners_cm, float))).astype(np.int32)
    cv2.fillPoly(bev, [poly], STYLES["white"][0])
    return bev


@pytest.mark.parametrize("side", [1, -1])
def test_a_tip_whose_apex_the_view_lost_is_still_seen(side):
    # run 223430, 42.3-42.8 s: the island's apex ~20 cm ahead, a line across the view too thin
    # for the mask; its two legs ended 4.0-1.6 cm apart, and the tip showed only at 16 cm
    cx, start = side * (ISLAND_CM / 2 + 6.0), 20.0
    bev = _erase(make_bev_chain(P, _uturn(side, start)),
                 [(cx - 1.5, start + 1.0), (cx + 1.5, start + 1.0), (cx + 1.5, start + 4.0), (cx - 1.5, start + 4.0)])
    tips = _tips(bev)
    assert [t.side for t in tips] == [side]
    assert start < tips[0].apex[1] < start + ISLAND_CM / 2 + 1.0


def test_an_edge_with_a_gap_is_no_tip():
    # the two pieces of one edge: the lower one's far end meets the upper one's near end
    bev = _erase(make_bev_chain(P, straight_chain()), [(4.0, 20.0), (8.0, 20.0), (8.0, 22.5), (4.0, 22.5)])
    assert _tips(bev) == ()


def test_two_short_slanted_lines_whose_ends_meet_are_no_tip():
    # run 193052, 126.7 s, in the U-turn: two slanted pieces ~5 cm ahead each, their far ends 4 cm
    # apart, made a false tip; the island's legs reach 11-12 cm ahead (run 223430)
    bev = np.full((BE.height_px, BE.width_px, 3), STYLES["white"][0], np.uint8)
    for a, b in (((3.0, 10.0), (11.7, 15.0)), ((6.0, 8.0), (14.7, 13.0))):
        (xa, ya), (xb, yb) = np.rint(cm_to_bev(BE, np.array([a, b]))).astype(int)
        cv2.line(bev, (int(xa), int(ya)), (int(xb), int(yb)), STYLES["white"][1], int(round(0.6 * BE.px_per_cm)))
    assert _tips(bev) == ()


def test_a_ring_beside_the_road_is_no_tip():
    # the road sign drawn on the real mat, beyond the outer line (run 204554): a closed ring
    bev = make_bev_chain(P, straight_chain())
    center = tuple(int(round(v)) for v in cm_to_bev(BE, np.array([[-10.0, 20.0]]))[0])
    cv2.circle(bev, center, int(round(2.5 * BE.px_per_cm)), STYLES["white"][1], int(round(0.8 * BE.px_per_cm)))
    assert _tips(bev) == ()


@pytest.mark.parametrize("chain", [straight_chain(), corner_chain(15.0, 90.0, 1, 15.0)],
                         ids=["straight", "corner"])
def test_a_straight_road_or_a_corner_has_no_tip(chain):
    assert _tips(make_bev_chain(P, chain)) == ()


def test_a_u_that_opens_away_from_the_car_is_no_tip():
    # an island's legs running on ahead from a bend near the car: no road goes around it ahead
    a = np.linspace(np.pi, 2 * np.pi, 30)
    bend = np.stack([9.0 + 3.0 * np.cos(a), 12.0 + 3.0 * np.sin(a)], axis=1)
    legs = np.vstack([[[6.0, 25.0]], bend, [[12.0, 25.0]]])
    bev = make_bev_chain(P, straight_chain(-4.0), dashes=False)
    px = np.round(cm_to_bev(BE, legs)).astype(np.int32)
    cv2.polylines(bev, [px], False, STYLES["white"][1], int(round(0.6 * BE.px_per_cm)))
    assert _tips(bev) == ()


def test_a_far_tip_is_not_trusted():
    # beyond 30 cm the far lines blur and merge into loops (isolated frames in the recordings)
    assert _tips(make_bev_chain(P, _uturn(1, 31.0))) == ()


def test_no_tips_with_the_switch_off():
    assert _tips(make_bev_chain(P, _uturn(1, 20.0)), params=Params()) == ()


# --- the memory ----------------------------------------------------------------------------

from core.controls import Command                                       # noqa: E402
from driver.controller import travel_cm_s                               # noqa: E402
from driver.simple.memory import TIP_FRAME_MAX_S, TipMemory                              # noqa: E402
from driver.simple.points import Tip                                    # noqa: E402

AHEAD = Tip(1, (4.0, 15.0))
STRAIGHT = Command(50.0, 6.0)


def _seen(times=2, tip=AHEAD):
    m = TipMemory(P)
    for _ in range(times):
        m.advance(STRAIGHT, 0.0)
        m.see([tip])
    return m


def test_a_tip_counts_once_seen_twice():
    assert _seen(1).active() is None
    tip = _seen(2).active()
    assert tip.side == 1 and tip.apex == pytest.approx(AHEAD.apex)


def test_the_tip_counts_how_far_the_car_drove_with_it_in_view():
    m, dts = TipMemory(P), (0.04, 0.07, 0.04)
    for dt in dts:
        m.advance(STRAIGHT, dt)
        m.see([AHEAD])
    way = sum(dts[1:]) * travel_cm_s(STRAIGHT, P)          # from the first sighting on
    m.advance(STRAIGHT, 0.04)
    m.see([])                                             # remembered, not seen
    assert m.active().seen_cm == pytest.approx(way)
    m.advance(Command.stop(), 0.04)
    m.see([AHEAD])                                        # in view, but the car stands
    assert m.active().seen_cm == pytest.approx(way)


def test_a_gap_in_the_video_is_not_a_way_with_the_tip_in_view():
    m = _seen(2, tip=Tip(1, (4.0, 15.0)))
    m.advance(STRAIGHT, 0.6)
    m.see([Tip(1, m.active().apex)])
    assert m.active().seen_cm == pytest.approx(TIP_FRAME_MAX_S * travel_cm_s(STRAIGHT, P))


def test_a_tip_moves_by_the_measured_way_and_not_by_the_command():
    m = _seen()
    m.advance(STRAIGHT, 0.1, 0.0, 0.25)
    assert m.active().apex == pytest.approx((AHEAD.apex[0], AHEAD.apex[1] - 0.25))


def test_the_tip_moves_with_the_car_and_is_kept_out_of_view():
    m = _seen()
    dt = 5.0 / travel_cm_s(STRAIGHT, P)                  # 5 cm straight on, no new sighting
    m.advance(STRAIGHT, dt)
    m.see([])
    assert m.active().apex == pytest.approx((4.0, 10.0), abs=0.05)


def test_the_tip_goes_once_the_car_is_beside_it():
    m = _seen()
    m.advance(STRAIGHT, 13.0 / travel_cm_s(STRAIGHT, P))   # the apex 2 cm ahead
    assert m.active() is None


def test_the_tip_goes_after_50_cm_without_a_sighting():
    m = _seen(tip=Tip(1, (4.0, 29.0)))
    back = Command(50.0, -6.0)                            # reversing keeps it ahead, the drive counts
    m.advance(back, 51.0 / abs(travel_cm_s(back, P)))
    assert m.active() is None


def test_one_stray_sighting_does_not_replace_the_tip():
    m = _seen()
    m.advance(STRAIGHT, 0.0)
    m.see([Tip(-1, (-6.0, 20.0))])
    assert m.active().side == 1
    for _ in range(6):                                    # the stray one is forgotten
        m.advance(STRAIGHT, 0.0)
        m.see([])
    m.see([Tip(-1, (-6.0, 20.0))])
    assert m.active().side == 1


def test_clear_forgets_the_tip():
    m = _seen()
    m.clear()
    assert m.active() is None
