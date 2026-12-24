import json

import numpy as np

from sim.library import list_saved, save
from sim.picker import COLUMNS, FIXED, TrackPicker
from sim.track import oval_track


def picker(tmp_path, seed=1):
    return TrackPicker(folder=tmp_path, rng=np.random.default_rng(seed))


def test_cards_are_fixed_random_saved_add(tmp_path):
    save(oval_track(), "Mine", tmp_path)
    p = picker(tmp_path)
    assert [c.kind for c in p.cards] == ["fixed"] * len(FIXED) + ["random", "saved", "add"]
    assert p.cards[len(FIXED) + 1].title == "Mine"


def test_new_random_changes_the_track_and_kind_switches(tmp_path):
    p = picker(tmp_path)
    random_card = p.cards[len(FIXED)]
    first = p.track_name(random_card)
    p.new_random()
    assert p.track_name(random_card) != first and first.startswith("random:")
    p.set_kind(1)
    assert p.track_name(random_card).startswith("board:")


def test_save_adds_a_selected_saved_card(tmp_path):
    p = picker(tmp_path)
    p.select(len(FIXED))
    p.begin_save()
    p.type("S bend")
    p.confirm_save()
    assert p.naming is None and [s.title for s in list_saved(tmp_path)] == ["S bend"]
    assert p.cards[p.selected].kind == "saved" and p.cards[p.selected].title == "S bend"


def test_empty_name_is_refused(tmp_path):
    p = picker(tmp_path)
    p.begin_save()
    p.type("   ")
    p.confirm_save()
    assert p.naming is not None and p.message and list_saved(tmp_path) == []


def test_delete_asks_then_removes_and_selection_stays_valid(tmp_path):
    for title in ("A", "B"):
        save(oval_track(), title, tmp_path)
    p = picker(tmp_path)
    last_saved = len(p.cards) - 2
    p.select(last_saved)
    p.ask_delete(last_saved)
    assert p.confirm_delete == last_saved and len(list_saved(tmp_path)) == 2
    p.confirm_delete_yes()
    assert [s.title for s in list_saved(tmp_path)] == ["A"]
    assert 0 <= p.selected < len(p.cards) and p.confirm_delete is None
    p.ask_delete(0)                                   # a fixed card cannot be deleted
    assert p.confirm_delete is None


def test_add_file_selects_the_new_card_and_bad_file_shows_message(tmp_path):
    src = tmp_path / "src"
    src.mkdir()
    good = src / "x.json"
    oval_track().to_json(good)
    data = json.loads(good.read_text())
    data["name"] = "From a friend"
    good.write_text(json.dumps(data))
    p = picker(tmp_path / "home")
    p.add_file(good)
    assert p.cards[p.selected].title == "From a friend"
    bad = src / "bad.json"
    bad.write_text("{oops")
    p.add_file(bad)
    assert "bad.json" in p.message


def test_race_gives_the_track_name(tmp_path):
    path = save(oval_track(), "Mine", tmp_path)
    p = picker(tmp_path)
    p.select(1)
    p.race()
    assert p.chosen == FIXED[1][1]
    p.select(len(FIXED) + 1)
    p.race()
    assert p.chosen == str(path)
    p.chosen = None
    p.select(len(p.cards) - 1)                        # the + card does not race
    p.race()
    assert p.chosen is None


def test_move_stays_inside_the_grid(tmp_path):
    p = picker(tmp_path)
    p.move(-1, 0)
    assert p.selected == 0
    p.move(0, 1)
    assert p.selected == COLUMNS
    p.move(0, 5)
    assert p.selected == len(p.cards) - 1


def test_the_real_mat_is_the_first_card(tmp_path):
    """The track the real car drives on, so the first race in the window is the one it has to drive."""
    from sim.track import load_track
    p = TrackPicker(tmp_path)
    assert (p.selected, p.cards[0].title, p.track_name(p.cards[0])) == (0, "Real mat", "real_mat")
    assert load_track("real_mat").surface == "mat"           # with the car's speeds on it, its lens and its light


def test_the_other_real_boards_come_next(tmp_path):
    p = TrackPicker(tmp_path)
    assert [(c.title, p.track_name(c)) for c in p.cards[1:4]] == [
        ("Real mat 2", "real_mat2"), ("Real board", "real_board"), ("Real board 2", "real_board2")]
