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


def _settings(scenarios, seconds, seed=0):
    sys.path.insert(0, str(ROOT))
    from driver.params import load_params
    from sim.search import SearchSpace
    space = SearchSpace.load(ROOT / "params" / "search_space.json")
    s = {"scenarios": scenarios, "seconds": seconds, "seed": seed, "ranges": space.ranges,
         "base": space.values_of(load_params(None))}
    return json.loads(json.dumps(s))


def test_resume_takes_saved_scores_instead_of_racing(tmp_path):
    out = tmp_path / "tuned.json"
    settings = _settings(2, 2.0)
    (tmp_path / "tuned_checkpoint.json").write_text(json.dumps(
        {"settings": settings, "results": [[99.0, settings["base"]]]}))
    res = subprocess.run([sys.executable, "tune.py", "--budget", "1", "--scenarios", "2", "--seconds", "2",
                          "--workers", "1", "--out", str(out), "--resume"], cwd=ROOT, capture_output=True, text=True)
    assert res.returncode == 0, res.stderr
    assert "defaults score 99.00" in res.stdout
    assert not (tmp_path / "tuned_checkpoint.json").exists()


def test_a_run_keeps_a_checkpoint_until_it_ends(tmp_path, monkeypatch):
    sys.path.insert(0, str(ROOT))
    import tune
    calls = []

    def fake(batch):
        calls.append(len(batch))
        return [1.0] * len(batch)
    fake.close = lambda: None
    path = tmp_path / "c.json"
    run = tune._checkpointed(fake, path, {"x": 1}, [])
    run([{"a": 1.0}, {"a": 2.0}])
    saved = json.loads(path.read_text())
    assert saved["results"] == [[1.0, {"a": 1.0}], [1.0, {"a": 2.0}]]
    again = tune._checkpointed(fake, path, {"x": 1}, saved["results"])
    assert again([{"a": 1.0}, {"a": 3.0}]) == [1.0, 1.0] and calls == [2, 1]


def test_resume_refuses_a_checkpoint_from_other_settings(tmp_path):
    out = tmp_path / "tuned.json"
    (tmp_path / "tuned_checkpoint.json").write_text(json.dumps(
        {"settings": _settings(5, 2.0), "results": []}))
    res = subprocess.run([sys.executable, "tune.py", "--budget", "1", "--scenarios", "2", "--seconds", "2",
                          "--workers", "1", "--out", str(out), "--resume"], cwd=ROOT, capture_output=True, text=True)
    assert res.returncode == 2 and "other settings" in res.stderr and "Traceback" not in res.stderr
