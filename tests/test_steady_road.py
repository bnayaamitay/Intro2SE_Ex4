"""tools/steady_road.py: the simple driver's path against the simulator's true road."""

from tools.steady_road import KEYS, measure


def test_measure_on_a_straight_oval_is_small():
    m = measure("oval", 60, {}, {})
    assert set(KEYS) <= set(m)
    assert m["err12_median"] < 1.5
