import json

import numpy as np
import pytest

from driver.params import Params
from sim.search import SearchSpace


def space(tmp_path, ranges):
    (tmp_path / "s.json").write_text(json.dumps(ranges))
    return SearchSpace.load(tmp_path / "s.json")


def test_samples_stay_in_their_ranges_and_ints_stay_ints(tmp_path):
    sp = space(tmp_path, {"steer_lookahead_cm": [14, 24], "recover_frames": [2, 5], "speed_table.0": [50, 90]})
    rng = np.random.default_rng(0)
    for _ in range(50):
        v = sp.sample(rng)
        assert 14 <= v["steer_lookahead_cm"] <= 24 and 50 <= v["speed_table.0"] <= 90
        p = sp.apply(Params(), v)
        assert isinstance(p.recover_frames, int) and 2 <= p.recover_frames <= 5
        assert p.speed_table[0][1] == pytest.approx(v["speed_table.0"]) and p.speed_table[0][0] == 0.0


def test_apply_leaves_the_base_alone(tmp_path):
    sp = space(tmp_path, {"speed_table.2": [10, 30]})
    base = Params()
    p = sp.apply(base, {"speed_table.2": 12.0})
    assert p.speed_table[2][1] == 12.0 and base.speed_table[2][1] == Params().speed_table[2][1]


def test_clip_and_step(tmp_path):
    sp = space(tmp_path, {"steer_lookahead_cm": [14, 24]})
    assert sp.clip({"steer_lookahead_cm": 30.0}) == {"steer_lookahead_cm": 24.0}
    assert sp.step("steer_lookahead_cm") == pytest.approx(1.0)


@pytest.mark.parametrize("ranges, word", [
    ({"steer_lookahed_cm": [14, 24]}, "steer_lookahed_cm"),
    ({"steer_lookahead_cm": [24, 14]}, "steer_lookahead_cm"),
    ({"speed_table.7": [10, 20]}, "speed_table.7"),
    ({"steer_lookahead_cm": [14]}, "steer_lookahead_cm"),
])
def test_bad_search_space_is_a_clean_error(tmp_path, ranges, word):
    with pytest.raises(ValueError, match=word.replace(".", r"\.")):
        space(tmp_path, ranges)


def test_the_shipped_search_space_loads():
    sp = SearchSpace.load("params/search_space.json")
    sp.apply(Params(), sp.sample(np.random.default_rng(0)))
    assert len(sp.names) >= 8 and {"rewind_s", "rewind_speed"} <= set(sp.names)


# --- the search ----------------------------------------------------------------

from sim.scenarios import Scenario
from sim.search import parallel_evaluator, search


def test_search_tries_the_defaults_first_keeps_the_budget_and_finds_the_optimum(tmp_path):
    sp = space(tmp_path, {"steer_lookahead_cm": [14, 24], "cap_dashes": [15, 40], "speed_table.2": [12, 30]})
    opt = {"steer_lookahead_cm": 21.0, "cap_dashes": 18.0, "speed_table.2": 25.0}

    def evaluate(batch):
        return [-sum(((v[n] - opt[n]) / (sp.ranges[n][1] - sp.ranges[n][0])) ** 2 for n in opt) for v in batch]

    base = {"steer_lookahead_cm": 18.0, "cap_dashes": 25.0, "speed_table.2": 20.0}
    results = search(sp, evaluate, budget=120, rng=np.random.default_rng(0), base_values=base)
    assert results[0][1] == base and len(results) == 120
    best = max(results, key=lambda r: r[0])[1]
    for n in opt:
        assert abs(best[n] - opt[n]) <= 0.1 * (sp.ranges[n][1] - sp.ranges[n][0]), (n, best[n])


def test_a_race_that_fails_scores_crash_score(tmp_path):
    from sim.search import CRASH_SCORE
    sp = space(tmp_path, {"steer_lookahead_cm": [14, 24]})
    evaluate = parallel_evaluator([Scenario("no_such_track", 0, {})], Params(), sp, workers=1)
    assert CRASH_SCORE == -10.0 and evaluate([{"steer_lookahead_cm": 18.0}]) == [-10.0]
