import pytest

from driver.params import Params
from sim.params import SimParams
from sim.scenarios import Scenario, run_scenario, training_scenarios


def test_training_scenarios_are_fixed_distinct_and_mismatched_a_little():
    a, b = training_scenarios(), training_scenarios()
    assert a == b and len(a) == 16 and len({s.track for s in a}) == 16
    base = SimParams()
    for s in a:
        assert s.track.startswith("random:")
        assert abs(s.sim["cam_height_cm"] / base.cam_height_cm - 1) <= 0.10
        assert abs(s.sim["focal_px"] / base.focal_px - 1) <= 0.05
        assert abs(s.sim["horizon_row"] - base.horizon_row) <= 3.0
    assert len({s.sim["cam_height_cm"] for s in a}) > 1


def test_run_scenario_summarises_a_race():
    out = run_scenario(Params(), Scenario("oval", 0, {"effects": False}), race_seconds=4.0)
    assert out.progress > 0 and 0.0 <= out.lost_share <= 1.0 and out.first_exit_time is None


def test_scenario_summary_has_score_and_exits():
    out = run_scenario(Params(), Scenario("oval", 0, {"effects": False}), race_seconds=3.0)
    assert out.exits >= 0 and out.stuck in (True, False)
    assert out.score == pytest.approx(out.progress - 0.25 * out.exits)
