import pathlib
import subprocess
import sys

from sim.benchmark import benchmark_scenarios

ROOT = pathlib.Path(__file__).parents[2]


def test_benchmark_groups_are_the_held_out_scenarios():
    groups = benchmark_scenarios()
    assert [len(groups[g]) for g in ("random", "dark_mat", "white_board", "board")] == [20, 10, 10, 20]
    assert all(s.track.startswith("board:") for s in groups["board"])
    assert all(s.track.startswith("random:") and int(s.track[7:]) >= 2000 for s in groups["random"])
    assert {s.seed for s in groups["white_board"]} == set(range(10))


def run(*a):
    return subprocess.run([sys.executable, "benchmark.py", *a], cwd=ROOT, capture_output=True, text=True)


def test_a_tiny_benchmark_writes_a_table_per_parameter_set(tmp_path):
    (tmp_path / "p.json").write_text('{"steer_lookahead_cm": 20.0}')
    out = tmp_path / "bench.md"
    res = run("--params", str(tmp_path / "p.json"), "--seconds", "2", "--per-group", "1", "--workers", "2",
              "--out", str(out))
    assert res.returncode == 0, res.stderr
    table = out.read_text(encoding="utf-8")
    assert "defaults" in table and "p.json" in table and "white_board" in table
    assert "| Score |" in table and "| Exits |" in table and "| Stuck |" in table
    assert "each exit costs 0.25 laps" in table


def test_videos_folder_without_the_videos_is_a_clean_error(tmp_path):
    res = run("--videos", str(tmp_path), "--seconds", "2", "--per-group", "1", "--workers", "1")
    assert res.returncode == 2 and "error:" in res.stderr and "Traceback" not in res.stderr
