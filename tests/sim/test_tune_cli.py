import json
import pathlib
import subprocess
import sys

ROOT = pathlib.Path(__file__).parents[2]


def test_a_tiny_tuning_run_writes_parameters_and_a_report(tmp_path):
    out = tmp_path / "tuned.json"
    res = subprocess.run([sys.executable, "tune.py", "--budget", "3", "--scenarios", "2", "--seconds", "2",
                          "--workers", "2", "--out", str(out)], cwd=ROOT, capture_output=True, text=True)
    assert res.returncode == 0, res.stderr
    assert "steer_lookahead_cm" in json.loads(out.read_text())
    report = (tmp_path / "tuned_report.md").read_text(encoding="utf-8")
    assert "defaults" in report.lower() and "best" in report.lower()


def test_bad_search_space_is_a_clean_error(tmp_path):
    (tmp_path / "s.json").write_text('{"moon": [1, 2]}')
    res = subprocess.run([sys.executable, "tune.py", "--space", str(tmp_path / "s.json"), "--budget", "1"],
                         cwd=ROOT, capture_output=True, text=True)
    assert res.returncode == 2 and "moon" in res.stderr and "Traceback" not in res.stderr
