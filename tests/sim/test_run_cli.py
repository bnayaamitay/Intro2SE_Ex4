import csv, subprocess, sys, pathlib
from sim.params import SimParams
ROOT = pathlib.Path(__file__).parents[2]

def run(*a):
    return subprocess.run([sys.executable, "-m", "sim.run", *a], cwd=ROOT, capture_output=True, text=True)

def test_short_recorded_race(tmp_path):
    res = run("--track", "oval", "--seconds", "1", "--record", "--out-dir", str(tmp_path))
    assert res.returncode == 0, res.stderr
    assert "laps" in res.stdout and "exits" in res.stdout and "score" in res.stdout
    rows = list(csv.DictReader(open(tmp_path / "oval_0.csv")))
    assert len(rows) == round(SimParams().fps) and list(rows[0]) == ["time", "frame", "wheel", "speed", "center_offset"]
    assert (tmp_path / "oval_0_original.mp4").exists() and (tmp_path / "oval_0_overlay.mp4").exists()

def test_bad_inputs_are_clean_errors(tmp_path):
    (tmp_path / "p.json").write_text('{"stear_gain": 1}')
    for args, word in ((["--track", "moon"], "moon"), (["--track", "random:abc"], "random:abc"),
                       (["--track", "oval", "--params", str(tmp_path / "p.json")], "stear_gain")):
        res = run(*args, "--seconds", "1")
        assert res.returncode == 2 and word in res.stderr and "Traceback" not in res.stderr

def test_more_bad_inputs_are_clean_errors(tmp_path):
    (tmp_path / "s.json").write_text('{"horizon_row": 400}')
    for args, word in ((["--seconds", "inf"], "seconds"), (["--seconds", "nan"], "seconds"),
                       (["--seed", "-1", "--seconds", "1"], "seed"),
                       (["--sim-params", str(tmp_path / "s.json"), "--seconds", "1"], "horizon_row")):
        res = run("--track", "oval", *args)
        assert res.returncode == 2 and word in res.stderr and "Traceback" not in res.stderr, (args, res.stderr)
