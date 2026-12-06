import time

import numpy as np
import pytest

from sim.backdrop import Stadium
from sim.params import SimParams, load_sim_params
from sim.race import Race
from sim.track import load_track


def test_view_has_the_requested_columns_and_rows():
    st = Stadium(2800, 180)
    cols = (np.arange(640) + 2500) % 2800                   # wraps around the 360 degrees
    view = st.view(cols, 0.0)
    assert view.shape == (180, 640, 3) and view.dtype == np.uint8


def test_same_time_same_picture_and_it_moves_over_time():
    st = Stadium(2800, 180)
    cols = np.arange(640)
    a, b, c = st.view(cols, 1.0), st.view(cols, 1.0), st.view(cols, 6.0)
    assert np.array_equal(a, b)
    assert (a != c).any(axis=2).mean() > 0.01               # clouds, flags or the crowd moved


def test_view_is_fast():
    st = Stadium(2800, 180)
    cols = np.arange(640)
    t0 = time.perf_counter()
    for k in range(50):
        st.view(cols, k / 25)
    assert (time.perf_counter() - t0) / 50 < 0.003


def test_the_background_does_not_change_what_the_driver_does():
    races = [Race(load_track("dark_mat"), SimParams(backdrop=b), seed=0) for b in ("stadium", "hall")]
    for _ in range(120):
        a, b = (r.step().result for r in races)
        assert a.command == b.command and a.lane.target_cm == b.lane.target_cm


def test_unknown_backdrop_is_a_clean_error(tmp_path):
    (tmp_path / "s.json").write_text('{"backdrop": "moon"}')
    with pytest.raises(ValueError, match="backdrop"):
        load_sim_params(tmp_path / "s.json")
