import csv, cv2, numpy as np
from core.controls import Command
from driver.driver import DriveResult
from driver.lane import Confidence, LaneEstimate
from driver.recording import Recorder

def result(offset):
    lane = LaneEstimate(np.zeros((0, 2)), Confidence.DASHES, offset, (0.0, 25.0), 0.0, 30.0)
    return DriveResult(Command(55, 60), np.array([[320, 350], [330, 200]], float), offset,
                       Confidence.DASHES, np.zeros((400, 320, 3), np.uint8), lane)

def test_writes_original_overlay_and_csv(tmp_path):
    frame = np.full((360, 640, 3), 90, np.uint8)
    with Recorder(tmp_path, "race", 25.0, (640, 360), original=True) as rec:
        for i in range(10):
            shown = rec.write(frame, result(0.1 if i % 2 else None), i / 25, i)
    assert shown.shape == frame.shape and not np.array_equal(shown, frame)
    rows = list(csv.DictReader(open(tmp_path / "race.csv")))
    assert len(rows) == 10 and rows[0]["center_offset"] == "" and float(rows[1]["center_offset"]) == 0.1
    for name in ("race_original.mp4", "race_overlay.mp4"):
        assert int(cv2.VideoCapture(str(tmp_path / name)).get(cv2.CAP_PROP_FRAME_COUNT)) == 10

def test_no_original_video_unless_asked(tmp_path):
    with Recorder(tmp_path, "clip", 25.0, (640, 360)) as rec:
        rec.write(np.zeros((360, 640, 3), np.uint8), result(None), 0.0, 0)
    assert not (tmp_path / "clip_original.mp4").exists()

