import pytest
from sim.params import SimParams
from sim.race import Race
from sim.track import load_track

WHITE_BOARD = ("with the realistic camera bounce the driver laps the white board on about half of the "
               "seeds (13 of 20), and seed 0 is one of the failures: the S into the 13 cm hairpin. "
               "Issue #10.")


@pytest.mark.slow
@pytest.mark.parametrize("name", [
    "dark_mat",
    pytest.param("white_board", marks=pytest.mark.xfail(strict=True, reason=WHITE_BOARD)),
    "oval",
])
def test_default_driver_completes_a_lap_without_leaving_the_track(name):
    res = Race(load_track(name), SimParams(), seed=0).run(stop_after_laps=1)
    assert res.laps == 1 and not res.off_track, res


@pytest.mark.slow
def test_default_driver_laps_an_oval_with_gentle_turns():
    res = Race(load_track("wide_oval"), SimParams(), seed=0).run(stop_after_laps=1)   # ~31 cm turns
    assert res.laps == 1 and not res.off_track, res
