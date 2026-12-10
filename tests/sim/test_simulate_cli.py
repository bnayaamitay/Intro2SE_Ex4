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


def test_no_track_opens_the_picker_and_track_starts_a_race(monkeypatch):
    import simulate
    from sim import broadcast
    from sim.picker import TrackPicker
    from sim.session import Session

    calls = []
    monkeypatch.setattr(broadcast, "run_app", lambda make, picker, session=None: calls.append((make, picker, session)))
    assert simulate.main([]) == 0
    make, picker, session = calls[-1]
    assert session is None and isinstance(picker, TrackPicker)
    assert make("oval").track_name == "oval"
    assert simulate.main(["--track", "oval"]) == 0
    assert isinstance(calls[-1][2], Session) and calls[-1][2].track_name == "oval"


def test_allow_reverse_needs_car():
    res = run("--allow-reverse")
    assert res.returncode == 2 and "--allow-reverse needs --car" in res.stderr and "Traceback" not in res.stderr
