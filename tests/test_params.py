import json, pytest
from driver.params import Params, Calibration, load_params, save_params

def test_defaults_match_spec_examples():
    p = Params()
    assert p.speed_table[0] == [0.0, 70.0] and p.speed_table[-1][1] == 20.0      # tight-turns spec
    assert p.cap_one_edge == 15.0 and p.lost_speed == 20.0 and p.memory_timeout_s == 0.5

def test_round_trip(tmp_path):
    p = Params(steer_gain=1.7)
    p.calibrations["mine"] = Calibration([(1, 2), (3, 4), (5, 6), (7, 8)], 12.0)
    save_params(p, tmp_path / "p.json")
    q = load_params(tmp_path / "p.json")
    assert q.steer_gain == 1.7
    assert q.calibrations["mine"].a4_near_cm == 12.0
    assert [tuple(pt) for pt in q.calibrations["mine"].image_points] == [(1, 2), (3, 4), (5, 6), (7, 8)]

def test_missing_keys_take_defaults(tmp_path):
    (tmp_path / "p.json").write_text(json.dumps({"steer_gain": 2.0}))
    assert load_params(tmp_path / "p.json").lost_speed == 20.0

def test_unknown_key_is_an_error(tmp_path):
    (tmp_path / "p.json").write_text(json.dumps({"stear_gain": 2.0}))
    with pytest.raises(ValueError, match="stear_gain"):
        load_params(tmp_path / "p.json")

def test_wrong_type_is_an_error(tmp_path):
    (tmp_path / "p.json").write_text(json.dumps({"steer_gain": "fast"}))
    with pytest.raises(ValueError, match="steer_gain"):
        load_params(tmp_path / "p.json")

def test_calibration_lookup():
    p = Params()
    assert p.calibration() is p.calibrations[p.default_camera]
    with pytest.raises(KeyError, match="dark_mat"):
        p.calibration("nope")


@pytest.mark.parametrize("text,key", [
    ('{"steer_gain": NaN}', "steer_gain"),
    ('{"lost_speed": Infinity}', "lost_speed"),
    ('{"row_step_px": 0}', "row_step_px"),
    ('{"bev_px_per_cm": 0}', "bev_px_per_cm"),
    ('{"poly_degree": 0}', "poly_degree"),
    ('{"speed_table": [[0.06, 35], [0.0, 70]]}', "speed_table"),
    ('{"speed_table": [[0.0, NaN]]}', "speed_table"),
])
def test_unusable_values_are_errors(tmp_path, text, key):
    # Review finding: these were accepted and crashed (or misbehaved) mid-video.
    (tmp_path / "p.json").write_text(text)
    with pytest.raises(ValueError, match=key):
        load_params(tmp_path / "p.json")


def test_curve_sure_sigmas_must_not_be_negative(tmp_path):
    import json as _json
    from driver.params import load_params as _load
    path = tmp_path / "p.json"
    path.write_text(_json.dumps({"curve_sure_sigmas": -1}), encoding="utf-8")
    with pytest.raises(ValueError):
        _load(path)


@pytest.mark.parametrize("key,value", [("steady_min_frames", 0), ("steady_dashes", "yes"),
                                       ("cap_dashes_top", 0), ("steady_shift_frac", -0.1)])
def test_steady_dashes_params_are_checked(tmp_path, key, value):
    from driver.params import load_params as _load
    path = tmp_path / "p.json"
    path.write_text(json.dumps({key: value}), encoding="utf-8")
    with pytest.raises(ValueError):
        _load(path)


NEW_SCALE_MAX = 10.0   # since the 0xFF speed byte a set's top speed is ~7 % (old % x 24/119)


@pytest.mark.parametrize("path", sorted(__import__("glob").glob("params/*.json")))
def test_a_new_scale_set_backs_up_and_searches_no_faster_than_it_drives(path):
    # Run 202324, 31.5-34.7 s: the classic set drove at 6 % but backed up at the old-scale
    # default -25 % and searched at 15 % (about 45 and 31 cm/s against 6): the car jumped back
    # 35 cm and then drove off the mat
    raw = json.load(open(path))
    if not isinstance(raw.get("speed_max"), (int, float)) or raw["speed_max"] > NEW_SCALE_MAX:
        return
    p = load_params(path)
    assert p.rewind_speed <= p.speed_max and p.search_speed <= p.speed_max
