import math

from driver.birdseye import BirdsEye
from tests.synth import make_bev, render_frame
from tests.traced_world import traced_params as Params
from tools.replay_stats import replay_stats

P = Params()


def test_replay_counts_confidences_and_speed():
    frame = render_frame(make_bev(P, style="white"), BirdsEye(P, P.calibration()))
    stats = replay_stats([frame] * 30, P, 20.0)
    assert stats["frames"] == 30
    assert stats["share_BOTH_EDGES"] > 0.5
    assert 0 < stats["mean_speed"] <= 70
    assert abs(sum(stats[f"share_{c}"] for c in ("BOTH_EDGES", "DASHES", "ONE_EDGE", "LOST")) - 1) < 1e-9


def test_replay_of_no_frames_is_empty():
    stats = replay_stats([], P, 20.0)
    assert stats["frames"] == 0
    assert math.isnan(stats["mean_speed"])


def test_replay_uses_the_recorded_camera(monkeypatch):
    import numpy as np
    import tools.replay_stats as rs
    from core.lens import Lens
    from driver.camera import Mount, car_calibration
    made = []
    real = rs.Driver
    monkeypatch.setattr(rs, "Driver", lambda *a, **k: made.append(real(*a, **k)) or made[-1])
    K = np.array([[610.0, 0, 640.0], [0, 610.0, 360.0], [0, 0, 1]])
    lens = Lens((1280, 720), K, np.array([-0.3, 0.1, 0, 0, 0]), 0.4)
    frame = render_frame(make_bev(P, style="white"), BirdsEye(P, P.calibration()))
    replay_stats([frame] * 3, P, 20.0, calibration=car_calibration(Mount(204.0), lens))
    assert made[0].birdseye.lens is not None


def test_replay_moves_the_memory_by_the_recorded_commands(monkeypatch):
    """The car moved under the recorded commands, not under what this driver would have done."""
    import tools.replay_stats as rs
    from core.controls import Command
    told = []
    monkeypatch.setattr(rs.Driver, "ran", lambda self, cmd: told.append(cmd))
    frame = render_frame(make_bev(P, style="white"), BirdsEye(P, P.calibration()))
    recorded = [Command(60, 40), Command(40, 30), Command(50, 20)]
    replay_stats([frame] * 3, P, 20.0, commands=recorded)
    assert told == recorded[:2]              # before each frame, the command that ran since the last one


def test_the_camera_file_next_to_a_recording_is_found(tmp_path):
    from tools.replay_stats import camera_file_for
    video = tmp_path / "car_20261216_101010_original.mp4"
    assert camera_file_for(video) is None
    (tmp_path / "car_20261216_101010_camera.json").write_text("{}")
    assert camera_file_for(video) == tmp_path / "car_20261216_101010_camera.json"
