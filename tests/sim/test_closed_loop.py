import pytest
from sim.params import SimParams
from sim.race import Race
from sim.track import load_track, oval_track

TIGHT_TURNS = ("default driver steers too little in turns tighter than ~20 cm radius: the road "
               "center leaves the camera's view (it sees only ~11 cm to the side at 13 cm ahead); "
               "these tracks have 12-19 cm turns. Tracked as a follow-up issue.")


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
    track = oval_track(sheet_cm=(120.0, 160.0), width_cm=18.0)      # tightest turn ~31 cm radius
    res = Race(track, SimParams(), seed=0).run(stop_after_laps=1)
    assert res.laps == 1 and not res.off_track, res
