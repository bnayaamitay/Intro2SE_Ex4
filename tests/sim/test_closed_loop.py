import pytest
from sim.params import SimParams, old_car_driver, old_speed_params   # the driver's logic: the old speed until the driver is tuned for the measured car
from sim.race import Race
from sim.track import load_track


@pytest.mark.slow
@pytest.mark.parametrize("name", [
    "dark_mat",
    "white_board",
    "oval",
])
def test_default_driver_completes_a_lap_without_leaving_the_track(name):
    res = Race(load_track(name), old_speed_params(), old_car_driver(), seed=0).run(stop_after_laps=1)
    assert res.laps == 1 and res.exits == 0, res


@pytest.mark.slow
def test_default_driver_laps_an_oval_with_gentle_turns():
    res = Race(load_track("wide_oval"), old_speed_params(), old_car_driver(), seed=0).run(stop_after_laps=1)   # ~31 cm turns
    assert res.laps == 1 and res.exits == 0, res



@pytest.mark.slow
def test_driver_gets_back_on_the_road_by_itself():
    """The car is turned 40 degrees off its line (a push the driver is not told about);
    it has to notice from the camera, back up and drive on. (Turned the other way it
    stays on the road; turned 60 degrees or more it does not find the road again.)"""
    import math
    r = Race(load_track("oval"), old_speed_params(effects=False), old_car_driver(), seed=0)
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


def _push_and_recover(angle_deg, can_reverse=True, effects=False, at_s=2.0):
    """Race the oval for at_s seconds, turn the car by angle_deg, and return (result,
    seconds from the exit until back on the road or None)."""
    import math
    r = Race(load_track("oval"), old_speed_params(effects=effects), old_car_driver(), seed=0, can_reverse=can_reverse)
    for _ in range(round(at_s * r.sim.fps)):
        r.step()
    r.push(angle_deg)
    left_at = back = None
    while not r.finished and r.index < round(14.0 * r.sim.fps):
        r.step()
        if r.exits and left_at is None:
            left_at = r.index
        if left_at is not None and r.off_since is None:
            back = (r.index - left_at) / r.sim.fps
            break
    return r.result(), back


@pytest.mark.slow
def test_driver_recovers_from_a_120_degree_push():
    """Turned almost around: it backs up turned away from the road, then finds it."""
    res, back = _push_and_recover(-120.0)
    assert res.exits == 1 and not res.stuck, res
    assert back is not None and back < 5.0 + 1.0


@pytest.mark.slow
def test_driver_recovers_without_reverse():
    """Without reverse (the real car's default) it searches forward instead of stopping.
    (A push the driver gets back from with or without the dashes across a slanted road;
    the 2 s / -40 degree push is on the edge: either one ends stuck now and then.)"""
    res, back = _push_and_recover(60.0, can_reverse=False, at_s=4.0)
    assert res.exits == 1 and not res.stuck, res
    assert back is not None and back < 5.0 + 1.0


@pytest.mark.slow
@pytest.mark.xfail(strict=True, reason="known limit: after a 60-90 degree push on the oval the camera "
                                       "sees only the sheet's border and follows it off the road")
@pytest.mark.parametrize("angle", [-60.0, 60.0])
def test_driver_recovers_from_a_60_degree_push(angle):
    res, back = _push_and_recover(angle)
    assert not res.stuck, res
