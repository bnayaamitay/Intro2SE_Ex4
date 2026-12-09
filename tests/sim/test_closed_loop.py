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
    assert res.laps == 1 and res.exits == 0, res


@pytest.mark.slow
def test_default_driver_laps_an_oval_with_gentle_turns():
    res = Race(load_track("wide_oval"), SimParams(), seed=0).run(stop_after_laps=1)   # ~31 cm turns
    assert res.laps == 1 and res.exits == 0, res



@pytest.mark.slow
def test_driver_gets_back_on_the_road_by_itself():
    """The car is turned 40 degrees off its line (a push the driver is not told about);
    it has to notice from the camera, back up and drive on. (Turned the other way it
    stays on the road; turned 60 degrees or more it does not find the road again.)"""
    import math
    r = Race(load_track("oval"), SimParams(effects=False), seed=0)
    for _ in range(round(2.0 * r.sim.fps)):
        r.step()
    r.car.state.heading += math.radians(-40.0)
    left_at = None
    while not r.finished and r.index < round(14.0 * r.sim.fps):
        r.step()
        if r.exits and left_at is None:
            left_at = r.index
        if left_at is not None and r.off_since is None:
            break
    res = r.result()
    assert res.exits == 1 and not res.stuck, res
    assert r.off_since is None and (r.index - left_at) / r.sim.fps < 5.0 + 1.0
