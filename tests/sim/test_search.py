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
    assert len(sp.names) >= 8
