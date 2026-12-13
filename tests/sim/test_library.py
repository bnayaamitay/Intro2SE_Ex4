import json
from pathlib import Path

import numpy as np
import pytest

from sim import library
from sim.library import TrackFileError, delete, find, import_file, list_saved, load, save
from sim.track import Track, load_track, oval_track


def test_save_then_load_gives_the_same_track(tmp_path):
    t = load_track("random:7")
    path = save(t, "Fast one", tmp_path)
    back, warnings = load(path)
    assert back.name == "Fast one" and back.style == t.style and back.floor == t.floor
    assert abs(back.length - t.length) < 0.01 * t.length and warnings == []


def test_same_title_twice_gives_two_files(tmp_path):
    a = save(oval_track(), "Oval", tmp_path)
    b = save(oval_track(), "Oval", tmp_path)
    assert a != b and a.exists() and b.exists()
    assert [s.title for s in list_saved(tmp_path)] == ["Oval", "Oval"]


def test_hebrew_title_is_kept(tmp_path):
    path = save(oval_track(), "המסלול שלי", tmp_path)
    assert list_saved(tmp_path)[0].title == "המסלול שלי"
    assert find("המסלול שלי", tmp_path) == path


def test_delete_removes_the_file(tmp_path):
    path = save(oval_track(), "Gone", tmp_path)
    delete(path)
    assert not path.exists() and list_saved(tmp_path) == []


def _write(path, data):
    path.write_text(data if isinstance(data, str) else json.dumps(data), encoding="utf-8")
    return path


def _figure_eight():
    a = np.linspace(0, 2 * np.pi, 40, endpoint=False)
    return [[60 + 40 * np.sin(x), 60 + 40 * np.sin(x) * np.cos(x)] for x in a]


def test_bad_files_are_clear_errors_and_nothing_is_copied(tmp_path):
    src, home = tmp_path / "src", tmp_path / "tracks"
    src.mkdir()
    good = json.loads((library.Path(library.__file__).parent / "tracks" / "white_board.json").read_text())
    cases = {
        "missing.json": None,
        "notjson.json": "{not json",
        "nofield.json": {k: v for k, v in good.items() if k != "control_points"},
        "eight.json": {**good, "control_points": _figure_eight(), "sheet_cm": [120, 120]},
        "offsheet.json": {**good, "sheet_cm": [40, 40]},
    }
    for name, data in cases.items():
        path = src / name if data is None else _write(src / name, data)
        with pytest.raises(TrackFileError, match=name):
            import_file(path, home)
    assert not home.exists() or list(home.iterdir()) == []


def test_a_too_tight_turn_loads_with_a_warning(tmp_path):
    t = oval_track(sheet_cm=(50.0, 80.0), width_cm=14.0, margin_cm=2.0)   # ends of about 9 cm radius
    path = save(t, "Tight", tmp_path)
    _, warnings = load(path)
    assert any(w.startswith("tight turn") for w in warnings)


def test_every_built_in_track_loads(tmp_path):
    names = ["dark_mat", "white_board", "oval", "wide_oval", "random:3", "board:3", "long:1"]
    for name in names:
        track, _ = load(save(load_track(name), name, tmp_path))
        assert track.name == name


def test_the_readme_example_track_loads_without_warnings(tmp_path):
    import re
    readme = (Path(__file__).parents[2] / "README.md").read_text(encoding="utf-8")
    section = readme[readme.index("## Simulator: choosing, saving and loading tracks"):]
    (tmp_path / "example.json").write_text(re.search(r"```json\n(.*?)```", section, re.S).group(1), encoding="utf-8")
    track, warnings = library.load(tmp_path / "example.json")
    assert track.name == "My first track" and warnings == []


GOOD = {"name": "Box", "style": "white_paper", "floor": "tiles", "sheet_cm": [70, 100], "width_cm": 14,
        "line_cm": 1.0, "center_line": True,
        "control_points": [[35, 12], [50, 14], [58, 30], [58, 70], [50, 86], [35, 88], [20, 86], [12, 70],
                           [12, 30], [20, 14]]}


@pytest.mark.parametrize("field,value", [
    ("style", "white"), ("floor", "lava"), ("line_cm", "thick"), ("control_points", [[35, 12]]),
    ("sheet_cm", [70]), ("sheet_cm", [70, 100, 3]), ("name", 5), ("name", ["a"]),
    ("control_points", [[35, 12, 1]] * 10), ("width_cm", -5), ("width_cm", float("nan")), ("width_cm", 0),
    ("width_cm", [14, 14]), ("center_line", "false"), ("control_points", "abc"), ("line_cm", -1)])
def test_bad_field_values_are_clean_errors_and_nothing_is_copied(tmp_path, field, value):
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({**GOOD, field: value}), encoding="utf-8")
    with pytest.raises(TrackFileError, match="bad.json"):
        import_file(bad, tmp_path / "saved")
    assert not (tmp_path / "saved").exists() or not list((tmp_path / "saved").iterdir())


def test_the_good_dict_loads(tmp_path):
    (tmp_path / "good.json").write_text(json.dumps(GOOD), encoding="utf-8")
    assert load(tmp_path / "good.json")[0].name == "Box"
