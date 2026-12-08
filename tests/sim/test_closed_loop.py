import pytest
from sim.params import SimParams
from sim.race import Race
from sim.track import load_track

DARK_MAT = ("the dark mat's road is about 32 cm wide and the camera is 3 cm above the floor: with the "
            "assumed lens (f = 370 px at 640x360) the road edges show only from about 18 cm ahead, and the "
            "driver often finds no lane at the start. Waits for a calibration frame of the real lens. Issue #23.")


@pytest.mark.slow
@pytest.mark.parametrize("name", [
    pytest.param("dark_mat", marks=pytest.mark.xfail(strict=True, reason=DARK_MAT)),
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
