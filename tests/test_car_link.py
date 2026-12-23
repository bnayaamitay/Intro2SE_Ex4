import time

import cv2
import numpy as np

from core.car_link import CAR_IP, CONTROL_PORT, STOP_REPEATS, CarCamera, CarLink
from core.controls import Command, build_packet


class FakeSock:
    def __init__(self):
        self.sent = []

    def sendto(self, data, address):
        self.sent.append((bytes(data), address))

    def close(self):
        pass


def test_pump_sends_the_packet_of_the_command():
    now = [0.0]
    s = FakeSock()
    link = CarLink(sock=s, clock=lambda: now[0])
    link.send(Command(70, 40))
    link.pump()
    assert s.sent == [(build_packet(Command(70, 40)), (CAR_IP, CONTROL_PORT))]


def test_a_command_older_than_the_watchdog_becomes_stop():
    now = [0.0]
    s = FakeSock()
    link = CarLink(sock=s, clock=lambda: now[0])
    link.send(Command(70, 40))
    now[0] = 0.31
    assert link.pump() == Command.stop()
    assert s.sent[-1][0] == build_packet(Command.stop())


def test_nothing_sent_yet_means_stop():
    link = CarLink(sock=FakeSock(), clock=lambda: 0.0)
    assert link.pump() == Command.stop()


def test_close_ends_with_stop_packets_and_is_idempotent():
    s = FakeSock()
    link = CarLink(sock=s).start()
    link.send(Command(70, 40))
    link.close()
    n = len(s.sent)
    link.close()
    assert len(s.sent) == n
    assert [d for d, _ in s.sent[-STOP_REPEATS:]] == [build_packet(Command.stop())] * STOP_REPEATS
    assert link.closed


def test_the_thread_sends_about_20_packets_per_second():
    s = FakeSock()
    link = CarLink(sock=s).start()
    for _ in range(5):
        link.send(Command(60, 30))
        time.sleep(0.1)
    link.close()
    assert 7 <= len(s.sent) - STOP_REPEATS <= 13


class FakeCapture:
    def __init__(self, images, fail_at=None):
        self.images, self.fail_at, self.n = list(images), fail_at, 0

    def isOpened(self):
        return True

    def read(self):
        if self.fail_at is not None and self.n == self.fail_at:
            raise cv2.error("boom")
        if not self.images:
            time.sleep(0.01)
            return False, None
        self.n += 1
        return True, self.images.pop(0)

    def release(self):
        pass


def img(v):
    return np.full((720, 1280, 3), v, np.uint8)


def test_latest_is_the_newest_frame():
    cam = CarCamera(open_capture=lambda url: FakeCapture([img(1), img(2), img(3)])).start()
    assert cam.wait_first(1.0)
    time.sleep(0.1)
    f = cam.latest()
    cam.close()
    assert f.index == 2 and f.image[0, 0, 0] == 3


def test_a_stream_that_fails_or_raises_is_opened_again():
    caps = iter([FakeCapture([], fail_at=0), FakeCapture([img(5)])])
    cam = CarCamera(open_capture=lambda url: next(caps, FakeCapture([])), reopen_s=0.01).start()
    assert cam.wait_first(1.0)
    f = cam.latest()
    cam.close()
    assert f.image[0, 0, 0] == 5


def test_wait_first_times_out_without_frames():
    class Closed(FakeCapture):
        def isOpened(self):
            return False

    cam = CarCamera(open_capture=lambda url: Closed([]), reopen_s=0.01).start()
    assert not cam.wait_first(0.2)
    cam.close()
    assert cam.latest() is None


class FlakySock(FakeSock):
    """Fails once, like sendto while the laptop has lost the car's WiFi."""

    def __init__(self):
        super().__init__()
        self.failed = False

    def sendto(self, data, address):
        if not self.failed:
            self.failed = True
            raise OSError(10051, "network unreachable")
        super().sendto(data, address)


def test_a_socket_error_does_not_end_the_sending():
    s = FlakySock()
    link = CarLink(sock=s).start()
    for _ in range(3):
        link.send(Command(60, 30))
        time.sleep(0.1)
    link.close()
    assert s.failed and len(s.sent) - STOP_REPEATS >= 3


def test_stop_survives_a_socket_error():
    s = FlakySock()
    link = CarLink(sock=s)
    link.stop()
    assert len(s.sent) == STOP_REPEATS - 1


def test_a_stream_that_raises_anything_is_opened_again():
    class Weird(FakeCapture):
        def read(self):
            raise RuntimeError("not an OpenCV error")

    caps = iter([Weird([]), FakeCapture([img(7)])])
    cam = CarCamera(open_capture=lambda url: next(caps, FakeCapture([])), reopen_s=0.01).start()
    assert cam.wait_first(1.0)
    f = cam.latest()
    cam.close()
    assert f.image[0, 0, 0] == 7


def test_link_always_sends_reverse():
    s = FakeSock()
    link = CarLink(sock=s, clock=lambda: 0.0)
    link.send(Command(50, -25))
    link.pump()
    assert s.sent[-1][0][10] < 0x80


def test_the_camera_reads_through_the_low_delay_stream_by_default():
    from core.stream import open_stream
    assert CarCamera()._open is open_stream


def test_a_new_command_leaves_at_once_not_at_the_next_packet():
    """The packets go out every 50 ms; a new command does not wait for the next one."""
    class Timed(FakeSock):
        def sendto(self, data, address):
            self.sent.append((bytes(data), time.monotonic()))

    s = Timed()
    link = CarLink(sock=s, rate_hz=2.0, watchdog_s=5.0).start()      # a packet every 500 ms
    waits = []
    for speed in (10, 20, 30, 40):
        time.sleep(0.05)
        cmd, at = Command(60, speed), time.monotonic()
        link.send(cmd)
        time.sleep(0.1)
        waits.append(next((t - at for data, t in s.sent if data == build_packet(cmd)), None))
    link.close()
    assert None not in waits and max(waits) < 0.1


def test_the_same_command_again_adds_no_packets():
    s = FakeSock()
    link = CarLink(sock=s, rate_hz=5.0).start()
    for _ in range(100):                                             # the window calls it every tick
        link.send(Command(60, 30))
        time.sleep(0.005)
    link.close()
    assert len(s.sent) - STOP_REPEATS <= 6


def test_wait_newer_returns_when_the_next_frame_arrives():
    class Slow(FakeCapture):
        def read(self):
            time.sleep(0.1)
            return super().read()

    cam = CarCamera(open_capture=lambda url: Slow([img(1), img(2)]), reopen_s=9.0).start()
    assert cam.wait_newer(None, 2.0) and cam.latest().index == 0
    assert cam.wait_newer(None, 0.0)                                 # one is there already
    at = time.monotonic()
    assert cam.wait_newer(0, 2.0) and cam.latest().index == 1
    assert time.monotonic() - at < 1.0
    at = time.monotonic()
    assert not cam.wait_newer(1, 0.05)                               # no more frames: the time is up
    assert 0.03 < time.monotonic() - at < 0.5
    cam.close()


def test_close_does_not_need_the_wake_signal_to_stop_the_car():
    """A Ctrl+C inside send() can leave the wake Event locked for good: close() must still send
    its stop (the review of 2026-12-23: 93 of 700 stress rounds hung when it set the Event)."""
    import threading
    s = FakeSock()
    link = CarLink(sock=s).start()
    link.send(Command(60, 30))
    time.sleep(0.1)
    link._new._cond.acquire()                                        # as the interrupt left it
    closing = threading.Thread(target=link.close, daemon=True)
    closing.start()
    closing.join(timeout=3.0)
    assert not closing.is_alive()
    assert [d for d, _ in s.sent[-STOP_REPEATS:]] == [build_packet(Command.stop())] * STOP_REPEATS
