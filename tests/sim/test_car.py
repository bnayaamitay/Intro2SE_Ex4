import math, numpy as np, pytest
from core import car_specs
from core.car_specs import speed_cm_s
from core.controls import Command
from sim.car import Car, CarState, ManualCommand
from sim.params import SimParams

def car(**kw):
    s = SimParams(steer_offset_max_deg=0.0, speed_noise=0.0, **kw)
    return Car(s, CarState(0.0, 0.0, 0.0), np.random.default_rng(0))

def test_constant_wheel_drives_a_circle_of_the_expected_radius():
    c = car()
    pts = []
    for _ in range(25 * 20):
        c.step(Command(wheel=75, speed=60), 1 / 25)          # 25 cm/s: whole circles
        pts.append((c.state.x, c.state.y))
    pts = np.array(pts[25 * 5:])                         # after steering and speed settled
    centre = pts.mean(axis=0)
    r = np.linalg.norm(pts - centre, axis=1).mean()
    s = SimParams()
    assert r == pytest.approx(s.wheelbase_cm / math.tan(math.radians(s.max_steer_deg / 2)), rel=0.05)
    assert centre[1] > 0                                  # turning right = towards +y when heading +x

def test_steering_rate_is_limited():
    c = car()
    c.step(Command(wheel=100, speed=0), 1 / 25)
    assert c.state.steer_deg == pytest.approx(300.0 / 25, abs=1e-6)

def test_speed_approaches_target_with_time_constant():
    c = car(speed_delay_s=0.0)
    for _ in range(7):                                    # 0.28 s
        c.step(Command(wheel=50, speed=100), 1 / 25)
    tau = SimParams().speed_tau_up_s
    assert c.state.speed == pytest.approx(SimParams().max_speed_cm_s * (1 - math.exp(-0.28 / tau)), rel=0.03)

def test_braking_is_faster_than_speeding_up_and_never_reverses():
    c = car(speed_delay_s=0.0)
    for _ in range(50): c.step(Command(wheel=50, speed=100), 1 / 25)
    v0 = c.state.speed
    for _ in range(4): c.step(Command(wheel=50, speed=0), 1 / 25)
    p = SimParams()
    assert p.speed_tau_down_s < p.speed_tau_up_s
    assert 0.0 <= c.state.speed < v0 * math.exp(-0.16 / p.speed_tau_down_s) * 1.05

def test_seeded_steering_offset():
    s = SimParams()
    a = Car(s, CarState(0, 0, 0), np.random.default_rng(4)).steer_offset_deg
    b = Car(s, CarState(0, 0, 0), np.random.default_rng(4)).steer_offset_deg
    assert a == b and abs(a) <= s.steer_offset_max_deg


def test_manual_negative_speed_drives_backward():
    c = Car(SimParams(speed_noise=0.0), CarState(0.0, 0.0, 0.0), np.random.default_rng(0))
    for _ in range(75):                                  # 3 s at -3 cm/s (the command arrives 0.5 s late)
        c.step(ManualCommand(50, -30), 0.04)
    assert c.state.x < -2.0 and c.state.speed < 0

def test_reverse_is_limited_to_reverse_max_pct():
    sim = SimParams(speed_noise=0.0, reverse_max_pct=30.0, speed_delay_s=0.0)
    c = Car(sim, CarState(0.0, 0.0, 0.0), np.random.default_rng(0))
    for _ in range(100):
        c.step(ManualCommand(50, -100), 0.04)
    assert c.state.speed == pytest.approx(speed_cm_s(-30.0), rel=0.02)

def test_reversing_with_the_wheel_right_turns_the_heading_the_other_way():
    c = car()
    for _ in range(25):
        c.step(ManualCommand(100, -30), 0.04)
    assert c.state.heading < 0

def test_speeding_up_backward_takes_as_long_as_forward():
    c = car(speed_delay_s=0.0)
    for _ in range(7):                                    # 0.28 s
        c.step(ManualCommand(50, -30), 1 / 25)
    tau = SimParams().speed_tau_up_s
    assert c.state.speed == pytest.approx(speed_cm_s(-30.0) * (1 - math.exp(-0.28 / tau)), rel=0.03)


# --- the measured speed model ---------------------------------------------------


def run_car(c, cmd, seconds, dt=0.04):
    for _ in range(int(round(seconds / dt))):
        c.step(cmd, dt)
    return c.state


def test_speed_follows_the_table():
    s = run_car(car(speed_delay_s=0.0), Command(wheel=50, speed=20), 10.0)
    assert s.speed == pytest.approx(42.0, rel=0.02)


def test_at_the_lowest_speeds_the_car_crawls():
    s = run_car(car(speed_delay_s=0.0), Command(wheel=50, speed=2), 10.0)
    assert s.speed == pytest.approx(1.5, rel=0.05)


def test_speed_command_arrives_late():
    c = car(speed_delay_s=0.5)
    run_car(c, Command(wheel=50, speed=60), 0.48)
    assert c.state.speed == 0.0
    run_car(c, Command(wheel=50, speed=60), 0.12)
    assert c.state.speed > 0.0


def test_steering_does_not_wait():
    a, b = car(speed_delay_s=0.5), car(speed_delay_s=0.0)
    a.step(Command(wheel=100, speed=0), 0.04)
    b.step(Command(wheel=100, speed=0), 0.04)
    assert a.state.steer_deg == b.state.steer_deg > 0


def test_the_car_rolls_on_after_a_stop():
    c = car()
    run_car(c, Command(wheel=50, speed=60), 5.0)
    run_car(c, Command(wheel=50, speed=0), 0.4)
    x = c.state.x
    c.step(Command(wheel=50, speed=0), 0.04)
    assert c.state.x > x


def test_max_speed_scales_the_table():
    s = run_car(car(speed_delay_s=0.0, max_speed_cm_s=2 * speed_cm_s(100)), Command(wheel=50, speed=20), 10.0)
    assert s.speed == pytest.approx(84.0, rel=0.02)


def test_old_speed_model_is_the_straight_line():
    # kept for the driver's closed-loop tests until the driver is tuned for the measured car
    from sim.params import old_speed_params
    p = old_speed_params(steer_offset_max_deg=0.0, speed_noise=0.0)
    c = Car(p, CarState(0.0, 0.0, 0.0), np.random.default_rng(0))
    run_car(c, Command(wheel=50, speed=15), 3.0)
    assert c.state.speed == pytest.approx(0.15 * 83.0, rel=0.02)
    assert (p.speed_delay_s, p.speed_tau_up_s, p.speed_tau_down_s) == (0.0, 0.3, 0.15)


# --- the measured steering (2026-12-15): wider to the left, slower at full lock -----------

def full_lock_circle(wheel, pct, **kw):
    """Radius (cm) of the rear axle's path and the turn rate (deg/s) at full lock, settled."""
    c = car(**kw)
    pts, heads, dt = [], [], 1 / 25
    for _ in range(25 * 60):
        c.step(Command(wheel=wheel, speed=pct), dt)
        pts.append((c.state.x, c.state.y))
        heads.append(c.state.heading)
    pts, heads = np.array(pts[25 * 10:]), np.unwrap(np.array(heads[25 * 10:]))
    A = np.c_[2 * pts, np.ones(len(pts))]
    cx, cy, c0 = np.linalg.lstsq(A, (pts ** 2).sum(1), rcond=None)[0]
    r = math.sqrt(c0 + cx ** 2 + cy ** 2)
    rate = math.degrees(abs(heads[-1] - heads[0])) / (dt * (len(heads) - 1))
    return r, rate


@pytest.mark.parametrize("wheel, radius", [(0, 15.4), (100, 11.0)])
def test_full_lock_circle_each_way(wheel, radius):
    r, _ = full_lock_circle(wheel, 40)
    assert r == pytest.approx(radius, rel=0.03)


@pytest.mark.parametrize("pct, rate", car_specs.FULL_LOCK_RATE_DEG_S)
@pytest.mark.parametrize("wheel", [0, 100])
def test_full_lock_turn_rate_as_measured(wheel, pct, rate):
    _, got = full_lock_circle(wheel, pct)
    assert got == pytest.approx(rate, rel=0.05)


def test_the_old_car_turns_the_same_both_ways_at_straight_speed():
    from sim.params import old_speed_params
    s = old_speed_params()
    assert s.max_steer_left_deg == s.max_steer_deg and not s.turn_slowdown


# --- the steering bytes the real car does not hear (core/controls.STEERING_ANSWER) ---------------

def turned_deg(wheel, **kw):
    """How far (deg) the car turns in 2 s of driving at this wheel."""
    c = car(**kw)
    for _ in range(50):
        c.step(Command(wheel=wheel, speed=40), 1 / 25)
    return math.degrees(c.state.heading)


def test_the_real_cars_steering_does_not_hear_a_gentle_turn_to_the_right(monkeypatch):
    from core import controls
    monkeypatch.setattr(controls, "STEERING_SKIP_DEAD", False)
    assert turned_deg(61, steer_bytes=True) == pytest.approx(turned_deg(54, steer_bytes=True), rel=0.1)
    assert turned_deg(61) > 2.5 * turned_deg(54)
    assert turned_deg(39, steer_bytes=True) == pytest.approx(turned_deg(39), rel=0.05)      # to the left it does


@pytest.mark.parametrize("wheel", [20, 45, 52, 57, 60, 63, 70, 85, 100])
def test_with_the_bytes_that_skip_them_it_turns_as_asked(wheel):
    assert turned_deg(wheel, steer_bytes=True) == pytest.approx(turned_deg(wheel), abs=0.12 * abs(turned_deg(60)) + 1e-6)
