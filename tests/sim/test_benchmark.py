import pathlib
import subprocess
import sys

import pytest

from sim.benchmark import REAL_GROUPS, benchmark_scenarios, exits_per_lap, markdown
from sim.scenarios import Summary

ROOT = pathlib.Path(__file__).parents[2]


def test_benchmark_groups_are_the_held_out_scenarios():
    groups = benchmark_scenarios("all")
    assert [len(groups[g]) for g in ("random", "dark_mat", "white_board", "board")] == [20, 10, 10, 20]
    assert all(s.track.startswith("board:") for s in groups["board"])
    assert all(s.track.startswith("random:") and int(s.track[7:]) >= 2000 for s in groups["random"])
    assert {s.seed for s in groups["white_board"]} == set(range(10))


def test_real_groups_by_default():
    assert REAL_GROUPS == ("real_mat", "narrow")
    assert list(benchmark_scenarios()) == ["real_mat", "narrow"]


def test_all_groups_on_request():
    assert list(benchmark_scenarios("all")) == ["random", "dark_mat", "white_board", "board", "narrow", "real_mat"]


def test_chosen_groups_in_order():
    groups = benchmark_scenarios(["board", "real_mat"])
    assert list(groups) == ["board", "real_mat"] and len(groups["board"]) == 20


def test_unknown_group_is_an_error():
    with pytest.raises(ValueError, match="nope"):
        benchmark_scenarios(["real_mat", "nope"])


def race(progress, exits):
    return Summary(progress, int(progress), None, 0.0, 0.0, None, exits, False, progress - 0.25 * exits)


def test_exits_per_lap():
    assert exits_per_lap([race(1.5, 2), race(0.0, 1)]) == pytest.approx(2.0)
    assert exits_per_lap([race(0.0, 3)]) is None


def test_table_names_the_marshal_mode():
    results = {"defaults": {"real_mat": [race(1.5, 2), race(0.5, 0)]}}
    table = markdown(results, mode="marshal")
    assert "put back on the road" in table and "5 s off the road ends it" not in table
    assert "| Exits per lap |" in table
    assert "| 1.00 |" in table                       # 2 exits over 2.0 laps
    assert "5 s off the road ends it" in markdown(results)


def run(*a):
    return subprocess.run([sys.executable, "benchmark.py", *a], cwd=ROOT, capture_output=True, text=True)


def test_a_tiny_benchmark_writes_a_table_per_parameter_set(tmp_path):
    (tmp_path / "p.json").write_text('{"steer_lookahead_cm": 20.0}')
    out = tmp_path / "bench.md"
    res = run("--params", str(tmp_path / "p.json"), "--seconds", "2", "--per-group", "1", "--workers", "2",
              "--groups", "white_board", "--mode", "headless", "--out", str(out))
    assert res.returncode == 0, res.stderr
    table = out.read_text(encoding="utf-8")
    assert "defaults" in table and "p.json" in table and "white_board" in table and "real_mat" not in table
    assert "| Score |" in table and "| Exits |" in table and "| Stuck |" in table
    assert "5 s off the road ends it" in table


def test_by_default_the_real_groups_in_marshal_mode(tmp_path):
    out = tmp_path / "bench.md"
    res = run("--seconds", "2", "--per-group", "1", "--workers", "2", "--out", str(out))
    assert res.returncode == 0, res.stderr
    table = out.read_text(encoding="utf-8")
    assert "## real_mat" in table and "## narrow" in table and "white_board" not in table
    assert "put back on the road" in table and "| Exits per lap |" in table


def test_unknown_group_is_a_clean_error():
    res = run("--groups", "real_mat", "nope", "--seconds", "2", "--workers", "1")
    assert res.returncode == 2 and "unknown benchmark group(s): nope" in res.stderr and "Traceback" not in res.stderr


def test_the_race_is_two_minutes_by_default():
    import benchmark
    assert benchmark.DEFAULT_SECONDS == 120.0


def test_videos_folder_without_the_videos_is_a_clean_error(tmp_path):
    res = run("--videos", str(tmp_path), "--seconds", "2", "--per-group", "1", "--workers", "1")
    assert res.returncode == 2 and "error:" in res.stderr and "Traceback" not in res.stderr
