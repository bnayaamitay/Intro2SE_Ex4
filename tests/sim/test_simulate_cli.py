import pathlib
import subprocess
import sys

ROOT = pathlib.Path(__file__).parents[2]


def run(*a):
    env = {"SDL_VIDEODRIVER": "dummy", **__import__("os").environ}
    return subprocess.run([sys.executable, "simulate.py", *a], cwd=ROOT, capture_output=True, text=True, env=env)


def test_bad_inputs_are_clean_errors(tmp_path):
    (tmp_path / "p.json").write_text('{"stear_gain": 1}')
    for args, word in ((["--track", "moon"], "moon"), (["--seed", "-1"], "seed"),
                       (["--params", str(tmp_path / "p.json")], "stear_gain")):
        res = run(*args)
        assert res.returncode == 2 and word in res.stderr and "Traceback" not in res.stderr, (args, res.stderr)


def test_car_with_simulator_options_is_an_error():
    res = run("--car", "--track", "oval")
    assert res.returncode == 2 and "for the simulator" in res.stderr and "Traceback" not in res.stderr


def test_car_without_video_exits_with_the_wifi_hint(monkeypatch, capsys):
    import pytest
    import simulate

    class NoVideo:
        closed = False

        def start(self):
            return self

        def wait_first(self, timeout_s):
            return False

        def close(self):
            NoVideo.closed = True

    monkeypatch.setattr(simulate, "CarCamera", NoVideo)
    monkeypatch.setattr(simulate, "CarLink", lambda: pytest.fail("no link without video"))
    assert simulate.main(["--car"]) == 2
    assert "WiFi" in capsys.readouterr().err and NoVideo.closed
