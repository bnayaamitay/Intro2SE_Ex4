import json
from pathlib import Path

import pytest
from driver.params import Params, _estimated_calibration
from sim.params import SimParams, load_sim_params, real_car_params, sim_for
from sim.track import load_track

def test_car_and_camera_defaults_match_the_driver():
    s, p = SimParams(), Params()
    assert (s.wheelbase_cm, s.max_steer_deg, s.camera_to_rear_axle_cm) == \
           (p.wheelbase_cm, p.max_steer_deg, p.camera_to_rear_axle_cm)
    cal = _estimated_calibration(s.horizon_row, h_cm=s.cam_height_cm, f_px=s.focal_px)
    assert cal == p.calibration("car")

def test_a_file_sets_the_values_it_names(tmp_path):
    (tmp_path / "s.json").write_text('{"max_speed_cm_s": 120.0, "video_delay_frames": 2, "effects": false}')
    assert load_sim_params(tmp_path / "s.json") == SimParams(max_speed_cm_s=120.0, video_delay_frames=2, effects=False)

@pytest.mark.parametrize("text, word", [
    ('{"max_sped_cm_s": 1}', "max_sped_cm_s"),
    ('{"max_speed_cm_s": NaN}', "max_speed_cm_s"),
    ('{"video_delay_frames": 1.5}', "video_delay_frames"),
    ('{"max_speed_cm_s": 0}', "max_speed_cm_s"),
    ('{"video_delay_frames": -1}', "video_delay_frames"),
    ('{"jpeg_quality": 101}', "jpeg_quality"),
    ('{"reverse_max_pct": 0}', "reverse_max_pct"),
])
def test_bad_values_name_the_key(tmp_path, text, word):
    (tmp_path / "s.json").write_text(text)
    with pytest.raises(ValueError, match=word):
        load_sim_params(tmp_path / "s.json")

def test_none_gives_defaults():
    assert load_sim_params(None) == SimParams()


def test_a_settings_file_goes_on_top_of_the_tracks_own():
    mat, board = load_track("real_mat"), load_track("dark_mat")
    hall = json.loads(Path("params/sim_hallway.json").read_text(encoding="utf-8"))
    assert sim_for(mat, "params/sim_hallway.json") == real_car_params(**hall)
    assert sim_for(board, "params/sim_hallway.json") == SimParams(**hall)
    assert sim_for(mat, None) == real_car_params() and sim_for(board, None) == SimParams()
    assert sim_for(mat, SimParams()) == SimParams()              # settings given whole are taken whole

@pytest.mark.parametrize("value", [400, 359, 0])
def test_horizon_must_be_inside_the_frame(tmp_path, value):
    (tmp_path / "s.json").write_text('{"horizon_row": %s}' % value)
    with pytest.raises(ValueError, match="horizon_row"):
        load_sim_params(tmp_path / "s.json")

def test_reverse_limit_loads(tmp_path):
    (tmp_path / "s.json").write_text('{"reverse_max_pct": 25}')
    assert load_sim_params(tmp_path / "s.json").reverse_max_pct == 25.0


def test_speed_delay_must_not_be_negative(tmp_path):
    (tmp_path / "s.json").write_text('{"speed_delay_s": -0.1}')
    with pytest.raises(ValueError, match="speed_delay_s"):
        load_sim_params(tmp_path / "s.json")


def test_speed_model_must_be_known(tmp_path):
    (tmp_path / "s.json").write_text('{"speed_model": "fast"}')
    with pytest.raises(ValueError, match="speed_model"):
        load_sim_params(tmp_path / "s.json")


def test_the_sim_delays_the_picture_like_the_real_camera():
    # measured on the car (tools/camera_latency.py --compare, 2026-12-16): about 105 ms from the
    # camera to the driver through GStreamer
    from core.car_specs import CAMERA_DELAY_S
    s = SimParams()
    assert CAMERA_DELAY_S == pytest.approx(0.105)
    picture_s = s.video_delay_frames / s.fps
    assert CAMERA_DELAY_S - 1 / s.fps < picture_s <= CAMERA_DELAY_S   # whole frames, at most one short
    assert (s.video_delay_frames + s.command_delay_frames) / s.fps == pytest.approx(0.15)


def test_the_old_car_keeps_the_old_picture_delay():
    # the closed-loop logic tests run on the old car (see old_speed_params) and its old timing
    from sim.params import old_speed_params
    assert old_speed_params().video_delay_frames == 3
