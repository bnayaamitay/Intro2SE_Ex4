import pytest
from sim.track import load_track
from sim.generate import check_track

@pytest.mark.parametrize("name, width", [("dark_mat", 32.0), ("white_board", 18.0)])
def test_traced_tracks_load_and_are_drivable(name, width):
    t = load_track(name)
    assert t.name == name and abs(t.widths.mean() - width) < 0.5
    assert check_track(t, min_radius_cm=12.0, gap_cm=-4.0) == []  # real mat: ~14 cm hairpins, sections share lines
    assert t.length > 300

def test_other_names():
    assert load_track("oval").name == "oval"
    wide = load_track("wide_oval")
    assert wide.name == "wide_oval" and check_track(wide, min_radius_cm=30.0) == []
    assert load_track("random:3").name == "random:3"

@pytest.mark.parametrize("bad", ["moon", "random:", "random:abc"])
def test_unknown_names_are_clear_errors(bad):
    with pytest.raises(ValueError, match="dark_mat"):
        load_track(bad)
