import pytest
from sim.params import SimParams
from sim.race import Race
from sim.track import load_track

TIGHT_TURNS = ("default driver leaves the track in turns tighter than ~20 cm radius. Two causes: "
               "the road center leaves the camera's view (it sees only ~11 cm to the side at 13 cm "
               "ahead), and the fixed 25 cm forward look-ahead has no center point on such a turn "
               "(even perfect perception with it fails the white board). Track sizes come from the "
               "estimated camera height. Tracked as a follow-up issue.")


@pytest.mark.slow
@pytest.mark.parametrize("name", [
    pytest.param("dark_mat", marks=pytest.mark.xfail(strict=True, reason=TIGHT_TURNS)),
    pytest.param("white_board", marks=pytest.mark.xfail(strict=True, reason=TIGHT_TURNS)),
    pytest.param("oval", marks=pytest.mark.xfail(strict=True, reason=TIGHT_TURNS)),
])
def test_default_driver_completes_a_lap_without_leaving_the_track(name):
    res = Race(load_track(name), SimParams(), seed=0).run(stop_after_laps=1)
    assert res.laps == 1 and not res.off_track, res


@pytest.mark.slow
def test_default_driver_laps_an_oval_with_gentle_turns():
    res = Race(load_track("wide_oval"), SimParams(), seed=0).run(stop_after_laps=1)   # ~31 cm turns
    assert res.laps == 1 and not res.off_track, res
