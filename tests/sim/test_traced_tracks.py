import math, pytest
from core import car_specs
from sim.params import SimParams
from sim.track import load_track, tightest_turn_cm
from sim.generate import check_track

def car_min_radius_cm():
    """The tightest circle the car can drive, even with its steering a little off."""
    s = SimParams()
    return s.wheelbase_cm / math.tan(math.radians(s.max_steer_deg - s.steer_offset_max_deg))

@pytest.mark.parametrize("name", ["dark_mat", "white_board"])
def test_traced_tracks_are_sized_for_the_car(name):
    t = load_track(name)
    assert t.name == name
    assert tightest_turn_cm(t) == pytest.approx(car_specs.TIGHTEST_TURN_CM, rel=0.01)
    assert tightest_turn_cm(t) > car_min_radius_cm()
    assert check_track(t, min_radius_cm=1.0, gap_cm=-4.0) == []   # sections share lines
    assert t.length > 300


def test_other_names():
    assert load_track("oval").name == "oval"
    wide = load_track("wide_oval")
    assert wide.name == "wide_oval" and check_track(wide, min_radius_cm=30.0) == []
    assert load_track("random:3").name == "random:3"
    assert load_track("long:3").name == "long:3"

@pytest.mark.parametrize("bad", ["moon", "random:", "random:abc", "long:", "long:x", "long:-1"])
def test_unknown_names_are_clear_errors(bad):
    with pytest.raises(ValueError, match="dark_mat"):
        load_track(bad)
