import math, numpy as np, pytest
from core.controls import Command
from sim.car import Car, CarState
from sim.params import SimParams

def car(**kw):
    s = SimParams(steer_offset_max_deg=0.0, speed_noise=0.0, **kw)
    return Car(s, CarState(0.0, 0.0, 0.0), np.random.default_rng(0))

def test_constant_wheel_drives_a_circle_of_the_expected_radius():
    c = car()
    pts = []
    for _ in range(25 * 20):
        c.step(Command(wheel=75, speed=30), 1 / 25)
        pts.append((c.state.x, c.state.y))
    pts = np.array(pts[25 * 5:])                         # after steering and speed settled
    centre = pts.mean(axis=0)
    r = np.linalg.norm(pts - centre, axis=1).mean()
    assert r == pytest.approx(7.0 / math.tan(math.radians(15.0)), rel=0.05)
    assert centre[1] > 0                                  # turning right = towards +y when heading +x

def test_steering_rate_is_limited():
    c = car()
    c.step(Command(wheel=100, speed=0), 1 / 25)
    assert c.state.steer_deg == pytest.approx(300.0 / 25, abs=1e-6)

def test_speed_approaches_target_with_time_constant():
    c = car()
    for _ in range(7):                                    # 0.28 s
        c.step(Command(wheel=50, speed=100), 1 / 25)
    assert c.state.speed == pytest.approx(150 * (1 - math.exp(-0.28 / 0.3)), rel=0.03)

def test_braking_is_faster_than_speeding_up_and_never_reverses():
    c = car()
    for _ in range(50): c.step(Command(wheel=50, speed=100), 1 / 25)
    for _ in range(4): c.step(Command(wheel=50, speed=0), 1 / 25)
    assert 0.0 <= c.state.speed < 150 * math.exp(-0.16 / 0.15) * 1.05

def test_seeded_steering_offset():
    s = SimParams()
    a = Car(s, CarState(0, 0, 0), np.random.default_rng(4)).steer_offset_deg
    b = Car(s, CarState(0, 0, 0), np.random.default_rng(4)).steer_offset_deg
    assert a == b and abs(a) <= s.steer_offset_max_deg
