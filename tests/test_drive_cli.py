import csv, math, subprocess, sys, cv2, numpy as np, pathlib
from driver.params import Params
from driver.birdseye import BirdsEye
from tests.synth import make_bev, render_frame
import drive

ROOT = pathlib.Path(__file__).parent.parent

def make_video(path, n=12, fps=25):
    p = Params(); img = cv2.resize(render_frame(make_bev(p), BirdsEye(p, p.calibration())), (848, 478))
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (848, 478))
    for _ in range(n): w.write(img)
    w.release()

def run(*args):
    return subprocess.run([sys.executable, "drive.py", *args], cwd=ROOT, capture_output=True, text=True)

def test_writes_csv_and_overlay_for_every_frame(tmp_path):
    make_video(tmp_path / "clip.mp4")
    res = run("--video", str(tmp_path / "clip.mp4"), "--out-dir", str(tmp_path / "out"))
    assert res.returncode == 0, res.stderr
    rows = list(csv.DictReader(open(tmp_path / "out" / "clip.csv")))
    assert len(rows) == 12 and list(rows[0]) == ["time", "frame", "wheel", "speed", "center_offset"]
    assert float(rows[5]["time"]) == 5 / 25
    cap = cv2.VideoCapture(str(tmp_path / "out" / "clip_overlay.mp4"))
    assert int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) == 12
    assert "fps" in res.stdout

def test_missing_video_is_a_clean_error(tmp_path):
    res = run("--video", str(tmp_path / "nope.mp4"))
    assert res.returncode == 2 and "Traceback" not in res.stderr and "nope.mp4" in res.stderr

def test_bad_params_is_a_clean_error(tmp_path):
    make_video(tmp_path / "clip.mp4", n=2)
    (tmp_path / "p.json").write_text('{"stear_gain": 1}')
    res = run("--video", str(tmp_path / "clip.mp4"), "--params", str(tmp_path / "p.json"))
    assert res.returncode == 2 and "stear_gain" in res.stderr and "Traceback" not in res.stderr

def test_replays_a_recordings_commands(tmp_path):
    make_video(tmp_path / "clip.mp4", n=3)
    (tmp_path / "p.json").write_text('{"along_path": true}')
    (tmp_path / "rec.csv").write_text("time,frame,wheel,speed,center_offset\n0.0,0,60.0,40.0,0.0\n0.05,1,60.0,40.0,0.0\n")
    args = ["--video", str(tmp_path / "clip.mp4"), "--params", str(tmp_path / "p.json"), "--out-dir", str(tmp_path / "out")]
    assert drive.main([*args, "--commands", str(tmp_path / "rec.csv")]) == 0
    assert drive.main([*args, "--commands", str(tmp_path / "none.csv")]) == 2

def test_frame_time_falls_back_to_25_fps(capsys):
    assert drive.frame_time(50, 0) == 2.0
    assert drive.frame_time(50, math.nan) == 2.0
    assert drive.frame_time(30, 30.0) == 1.0
