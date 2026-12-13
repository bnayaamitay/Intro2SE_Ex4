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
