import dataclasses

import numpy as np
import pytest

from sim import generate
from sim.draw import FLOORS
from sim.generate import check_track, generate_track
from sim.track import load_track, tightest_turn_cm

SEEDS = range(2000, 2020)


@pytest.fixture(scope="module")
def narrow():
    return [load_track(f"narrow:{s}") for s in SEEDS]


def test_existing_kinds_unchanged():
    # recorded on 2026-12-13, before the narrow kind was added
    expected = {
        "board:2000": ("wood", "pink_paper", 165, 13175.9017, 2484.5812),
        "board:2007": ("dark_mat", "white_paper", 183, 15554.9992, 3002.3216),
        "random:2000": ("dark_mat", "white_paper", 219, 23646.8489, 4931.1006),
        "random:2013": ("tiles", "white_paper", 222, 23925.7958, 5933.415),
        "long:3": ("tiles", "dark_mat", 1926, 689469.0772, 43776.0786),
    }
    for name, want in expected.items():
        t = load_track(name)
        got = (t.floor, t.style, len(t.points), round(float(t.points.sum()), 4), round(float(t.widths.sum()), 4))
        assert got == want, name


def test_narrow_is_real_size(narrow):
    for t in narrow:
        assert tuple(t.sheet_cm) == (70.0, 100.0)


def test_narrow_roads_are_narrow(narrow):
    for t in narrow:
        assert 12.0 <= t.widths.mean() <= 15.0, t.name
        assert t.widths.min() >= 12.0 * 0.85 - 1e-6 and t.widths.max() <= 15.0 * 1.15 + 1e-6, t.name


def test_narrow_turns_are_tight(narrow):
    turns = [tightest_turn_cm(t) for t in narrow]
    assert min(turns) >= 9.0
    assert sum(r < 12.0 for r in turns) >= 10


def test_narrow_stays_on_the_sheet(narrow):
    for t in narrow:
        problems = check_track(t, min_radius_cm=9.0, margin_cm=2.0)
        assert not any("sheet" in p for p in problems), (t.name, problems)


def test_narrow_floors_vary(narrow):
    floors = {t.floor for t in narrow}
    assert len(floors) >= 4 and floors <= set(FLOORS)
    assert set(generate.ALL_FLOORS) == set(FLOORS)


def test_narrow_is_deterministic():
    assert np.array_equal(load_track("narrow:2003").points, load_track("narrow:2003").points)


def test_narrow_fallback_respects_margin(monkeypatch):
    monkeypatch.setitem(generate.KINDS, "narrow", dataclasses.replace(generate.KINDS["narrow"], attempts=0))
    t = generate_track(5, "narrow")
    assert not any("sheet" in p for p in check_track(t, min_radius_cm=1.0, margin_cm=2.0))
    assert t.widths.min() >= 12.0 * 0.85 - 1e-6 and t.widths.max() <= 15.0 * 1.15 + 1e-6
