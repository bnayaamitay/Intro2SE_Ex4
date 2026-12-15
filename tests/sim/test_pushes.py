import math

import pytest

from driver.params import Params
from sim.params import SimParams, old_car_driver, old_speed_params
from sim.pushes import PushResult, PushScenario, markdown, push_scenarios, run_push
from sim.race import Race
from sim.track import load_track


def test_push_turns_only_the_heading():
    r = Race(load_track("oval"), SimParams(effects=False), seed=0)
    for _ in range(10):
        r.step()
    st = r.car.state
    before = (st.x, st.y, st.heading, st.speed)
    r.push(30.0)
    assert (st.x, st.y, st.speed) == (before[0], before[1], before[3])
    assert st.heading == pytest.approx(before[2] + math.radians(30.0))


def test_push_scenarios():
    sc = push_scenarios()
    assert len(sc) == 72
    assert {s.track for s in sc} == {"oval", "dark_mat", "white_board"}
    assert {s.time_s for s in sc} == {2.0, 4.0, 6.0}
    assert {s.angle_deg for s in sc} == {-120.0, -90.0, -60.0, -40.0, 40.0, 60.0, 90.0, 120.0}


@pytest.mark.slow
def test_one_push_recovers():
    res = run_push(old_car_driver(), PushScenario("oval", 4.0, -120.0), sim=old_speed_params())   # 2 s is on the edge
    assert res.exits == 1 and not res.stuck and res.back_s is not None


@pytest.mark.slow
def test_one_push_reports_stuck():
    """The benchmark reports a push the driver does not recover from (a known limit)."""
    res = run_push(old_car_driver(), PushScenario("oval", 2.0, -60.0), sim=old_speed_params())
    assert res.exits >= 1 and res.stuck


def test_markdown_has_a_row_per_track_and_a_total():
    results = [PushResult("oval", 2.0, -60.0, 1, True, None),
               PushResult("dark_mat", 2.0, -60.0, 1, False, 1.5),
               PushResult("white_board", 2.0, -60.0, 0, False, None)]
    text = markdown(results)
    for track in ("oval", "dark_mat", "white_board"):
        assert any(line.startswith(f"| {track} ") for line in text.splitlines())
    assert any(line.startswith("recovered 2/3") for line in text.splitlines())


def test_run_push_without_reverse(monkeypatch):
    import sim.pushes as pushes

    class Seen(Exception):
        pass

    class Spy(pushes.Race):
        def __init__(self, *a, **kw):
            super().__init__(*a, **kw)
            raise Seen(self.driver.controller.can_reverse)

    monkeypatch.setattr(pushes, "Race", Spy)
    with pytest.raises(Seen) as e:
        run_push(Params(), PushScenario("oval", 2.0, -40.0), can_reverse=False)
    assert e.value.args == (False,)
