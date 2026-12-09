import pytest
from sim.params import SimParams
from sim.race import Race
from sim.track import load_track


@pytest.mark.slow
@pytest.mark.parametrize("name", [
    "dark_mat",
    "white_board",
    "oval",
])
def test_default_driver_completes_a_lap_without_leaving_the_track(name):
    res = Race(load_track(name), SimParams(), seed=0).run(stop_after_laps=1)
    assert res.laps == 1 and not res.off_track, res


@pytest.mark.slow
def test_default_driver_laps_an_oval_with_gentle_turns():
    res = Race(load_track("wide_oval"), SimParams(), seed=0).run(stop_after_laps=1)   # ~31 cm turns
    assert res.laps == 1 and not res.off_track, res
