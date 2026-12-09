import time

from core.car_link import CAR_IP, CONTROL_PORT, STOP_REPEATS, CarLink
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
