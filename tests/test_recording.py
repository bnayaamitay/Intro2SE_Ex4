import csv, time, cv2, numpy as np, pytest
from core.controls import Command
from driver.driver import DriveResult
from driver.lane import Confidence, LaneEstimate
from driver.recording import BackgroundRecorder, Recorder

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


def test_a_background_recording_is_the_same_recording(tmp_path):
    rng = np.random.default_rng(0)
    frames = [rng.integers(0, 255, (360, 640, 3), np.uint8) for _ in range(6)]
    with Recorder(tmp_path, "now", 25.0, (640, 360), original=True) as rec:
        for i, f in enumerate(frames):
            rec.write(f, result(i / 10), i / 25, i)
    with BackgroundRecorder(Recorder(tmp_path, "later", 25.0, (640, 360), original=True)) as rec:
        for i, f in enumerate(frames):
            rec.write(f, result(i / 10), i / 25, i)
    assert (tmp_path / "now.csv").read_text() == (tmp_path / "later.csv").read_text()
    for name in ("original", "overlay"):
        a, b = (cv2.VideoCapture(str(tmp_path / f"{stem}_{name}.mp4")) for stem in ("now", "later"))
        for _ in frames:
            assert np.array_equal(a.read()[1], b.read()[1])


class SlowRecorder:
    """Takes 50 ms a frame; fails on the frame numbered fail_at."""
    def __init__(self, fail_at=None):
        self.rows, self.fail_at, self.closed = [], fail_at, 0

    def write(self, frame, result, t, index):
        time.sleep(0.05)
        if index == self.fail_at:
            raise OSError("disk full")
        self.rows.append(index)

    def close(self):
        self.closed += 1


def test_the_driving_does_not_wait_for_the_background_recording():
    slow = SlowRecorder()
    rec = BackgroundRecorder(slow)
    at = time.perf_counter()
    for i in range(6):
        rec.write(None, None, 0.0, i)
    assert time.perf_counter() - at < 0.1
    rec.close()                                      # every frame is saved before the files close
    rec.close()
    assert slow.rows == list(range(6)) and slow.closed == 1


def test_a_failed_background_recording_does_not_stop_the_driving_and_says_so_at_the_end():
    slow = SlowRecorder(fail_at=1)
    rec = BackgroundRecorder(slow, max_waiting=2)
    for i in range(8):                               # more than may wait: the failure must not block these
        rec.write(None, None, 0.0, i)
    with pytest.raises(OSError, match="disk full"):
        rec.close()
    assert slow.rows == [0] and slow.closed == 1
