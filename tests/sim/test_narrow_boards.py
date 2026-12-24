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
    # recorded on 2026-12-13, before the narrow kind was added; the board and A0 shapes were
    # recorded again on 2026-12-15, when they changed on purpose (along the sheet edge, with
    # dents); their floors and styles stayed the same
    expected = {
        "board:2000": ("wood", "pink_paper", 211, 18006.9424, 3115.0488),
        "board:2007": ("dark_mat", "white_paper", 223, 17776.664, 2943.5217),
        "random:2000": ("dark_mat", "white_paper", 253, 24456.0769, 4521.5666),
        "random:2013": ("tiles", "white_paper", 252, 26942.0531, 4323.3619),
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
    # not the real mat's own floor, which came later: a number stays the same track on the same floor
    assert set(generate.ALL_FLOORS) == set(FLOORS) - {"stone_tiles"}


def test_narrow_is_deterministic():
    assert np.array_equal(load_track("narrow:2003").points, load_track("narrow:2003").points)


def test_narrow_fallback_respects_margin(monkeypatch):
    monkeypatch.setitem(generate.KINDS, "narrow", dataclasses.replace(generate.KINDS["narrow"], attempts=0))
    t = generate_track(5, "narrow")
    assert not any("sheet" in p for p in check_track(t, min_radius_cm=1.0, margin_cm=2.0))
    assert t.widths.min() >= 12.0 * 0.85 - 1e-6 and t.widths.max() <= 15.0 * 1.15 + 1e-6
