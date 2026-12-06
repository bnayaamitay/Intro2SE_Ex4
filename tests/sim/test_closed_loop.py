import pytest
from sim.params import SimParams
from sim.race import Race
from sim.track import load_track

HAIRPINS = ("the driver now takes single hairpins (the A0 oval) but still leaves these tracks "
            "after two tight corners in a row: past the hairpin the lane finder locks onto the "
            "wrong piece of road. Results are very sensitive to the turn-memory values, which the "
            "tuner (simulator part 3) is meant to search. Follow-up issue.")


@pytest.mark.slow
@pytest.mark.parametrize("name", [
    pytest.param("dark_mat", marks=pytest.mark.xfail(strict=True, reason=HAIRPINS)),
    pytest.param("white_board", marks=pytest.mark.xfail(strict=True, reason=HAIRPINS)),
    "oval",
])
def test_default_driver_completes_a_lap_without_leaving_the_track(name):
    res = Race(load_track(name), SimParams(), seed=0).run(stop_after_laps=1)
    assert res.laps == 1 and not res.off_track, res


@pytest.mark.slow
def test_default_driver_laps_an_oval_with_gentle_turns():
    res = Race(load_track("wide_oval"), SimParams(), seed=0).run(stop_after_laps=1)   # ~31 cm turns
    assert res.laps == 1 and not res.off_track, res
