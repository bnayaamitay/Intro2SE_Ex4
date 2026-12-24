import numpy as np, pytest
from core.controls import Command
from tests.traced_world import traced_params as Params
from driver.lane import LaneEstimate, Confidence
from driver.controller import Controller, steer_to_wheel, speed_for_curvature

P = Params()

def lane(x_cm=0.0, kappa=0.0, conf=Confidence.BOTH_EDGES):
    if conf == Confidence.LOST:
        return LaneEstimate(np.zeros((0, 2)), conf, None, None, 0.0, 30.0)
    return LaneEstimate(np.zeros((5, 2)), conf, x_cm / 40, (x_cm, P.steer_lookahead_cm), kappa, 30.0)

def test_straight_ahead_is_wheel_50():
    assert steer_to_wheel((0.0, 25.0), P) == pytest.approx(50.0)

def test_target_right_turns_right_and_left_turns_left():
    assert steer_to_wheel((5.0, 25.0), P) > 50 > steer_to_wheel((-5.0, 25.0), P)

def test_speed_table_matches_spec_examples():
    assert speed_for_curvature(0.0, P) == 70.0
    assert speed_for_curvature(0.06, P) == 20.0
    assert speed_for_curvature(1.0, P) == 20.0
    assert 50.0 < speed_for_curvature(0.01, P) < 70.0

def ramp(c, l, n, t0=0.0):
    out = None
    for i in range(n):
        out = c.step(l, t0 + i * 0.04)
    return out

def test_speed_rises_slowly_and_drops_at_once():
    c = Controller(P)
    first = c.step(lane(), 0.0)
    assert first.speed <= P.speed_rise_per_frame
    assert ramp(c, lane(), 40, 0.04).speed == pytest.approx(70.0)
    assert c.step(lane(kappa=0.06), 2.0).speed == pytest.approx(20.0)

@pytest.mark.parametrize("conf,cap", [(Confidence.DASHES, 25.0), (Confidence.ONE_EDGE, 15.0)])
def test_confidence_caps(conf, cap):
    assert ramp(Controller(P), lane(conf=conf), 60).speed == pytest.approx(cap)

def test_memory_mode_then_rewind():
    c = Controller(P)
    ramp(c, lane(x_cm=3.0), 40)
    last_wheel = c.step(lane(x_cm=3.0), 1.6).wheel
    held = c.step(lane(conf=Confidence.LOST), 1.64)
    assert held.wheel == pytest.approx(last_wheel) and held.speed == pytest.approx(20.0)
    back = c.step(lane(conf=Confidence.LOST), 1.64 + 0.51)          # memory over: back up
    assert c.rewinding and back.speed == -P.rewind_speed and back.wheel == pytest.approx(last_wheel)

def test_recovery_needs_several_good_frames():
    c = Controller(P)
    ramp(c, lane(), 40)
    c.step(lane(conf=Confidence.LOST), 2.0)
    c.step(lane(conf=Confidence.LOST), 2.6)                       # backing up
    assert c.step(lane(), 2.64).speed < 0                         # 1 good frame: still backing up
    c.step(lane(), 2.68)
    assert c.step(lane(), 2.72) == Command.stop()                 # 3rd good frame: stop
    assert c.step(lane(), 2.76).speed > 0                         # then drive


# --- backing up along the way it came after losing the road ------------------------

from dataclasses import replace

DT = 0.04


def lose_the_road(c, wheels_x, conf=Confidence.ONE_EDGE, warm=30):
    """Drive warm frames straight, then one frame per x in wheels_x, then lose the lane.
    Returns the wheels of the turning frames, the time, and the rewind's commands."""
    t = 0.0
    for _ in range(warm):
        c.step(lane(conf=conf), t); t += DT
    wheels = []
    for x in wheels_x:
        wheels.append(c.step(lane(x_cm=x, conf=conf), t).wheel); t += DT
    out = []
    for _ in range(120):
        cmd = c.step(lane(conf=Confidence.LOST), t); t += DT
        if c.rewinding or cmd.speed < 0:
            out.append(cmd)
        elif out:
            break
    return wheels, t, out


def runs(values):
    """[(value, how many in a row), ...]"""
    out = []
    for v in values:
        if out and out[-1][0] == pytest.approx(v):
            out[-1][1] += 1
        else:
            out.append([v, 1])
    return out


def test_rewind_replays_the_history_backward():
    c = Controller(replace(P, rewind_speed=15.0, rewind_s=2.0))     # ONE_EDGE caps the speed at 15
    wheels, _, back = lose_the_road(c, [0.5 * (i + 1) for i in range(10)])
    assert back and all(cmd.speed == -15.0 for cmd in back)
    order = [w for w, _ in runs([cmd.wheel for cmd in back])]
    assert order[:11] == pytest.approx(wheels[::-1] + [50.0])         # newest first, then straight


def test_faster_history_is_replayed_for_more_frames():
    c = Controller(replace(P, rewind_speed=7.5, rewind_s=2.0,       # history at 15 %: 2 frames each
                           rewind_max_s=10.0))                     # (no cap: this pins the replay)
    wheels, _, back = lose_the_road(c, [0.5 * (i + 1) for i in range(10)])
    counts = runs([cmd.wheel for cmd in back])
    assert [n for _, n in counts[1:10]] == [2] * 9


def test_good_frames_end_the_rewind_with_a_stop_then_ramp():
    c = Controller(replace(P, rewind_speed=15.0))
    t = 0.0
    for _ in range(30):
        c.step(lane(conf=Confidence.ONE_EDGE), t); t += DT
    while not c.rewinding:
        c.step(lane(conf=Confidence.LOST), t); t += DT
    cmds = []
    for _ in range(P.recover_frames + 3):
        cmds.append(c.step(lane(), t)); t += DT
    assert all(x.speed < 0 for x in cmds[:P.recover_frames - 1])
    assert cmds[P.recover_frames - 1] == Command.stop() and not c.rewinding
    assert [x.speed for x in cmds[P.recover_frames:]] == pytest.approx(
        [P.speed_rise_per_frame * k for k in (1, 2, 3)])


def test_used_up_history_stops_the_car():
    c = Controller(replace(P, rewind_speed=15.0, rewind_s=0.2,      # 5 frames of history
                           back_s=0.0, search_s=0.0))               # and no back or search after it
    _, t, back = lose_the_road(c, [])
    assert len(back) == 5
    assert all(c.step(lane(conf=Confidence.LOST), t + k * DT) == Command.stop() for k in range(10))
    assert not c.rewinding


def test_empty_history_stops_as_before():
    c = Controller(P)
    cmds = [c.step(lane(conf=Confidence.LOST), k * DT) for k in range(30)]
    assert all(x == Command.stop() for x in cmds) and not c.rewinding


def test_no_rewind_during_turn_memory():
    from tests.test_turn_memory import into_turn, lane as turn_lane
    c = Controller(P)
    _, t = into_turn(c)
    seen_memory = False
    for k in range(80):
        cmd = c.step(turn_lane(0, 0, Confidence.LOST), t + k * DT)
        if c.in_turn_memory:
            seen_memory = True
            assert not c.rewinding and cmd.speed > 0
        if c.rewinding:
            break
    assert seen_memory and c.rewinding
    assert k * DT >= P.turn_commit_s * 0.9                          # only after the turn memory ...


def test_forget_motion_drops_the_history_and_an_ongoing_rewind():
    """After someone else drove (manual, a pause, a put-back), the history is not the
    car's path: nothing to replay, and the next command starts from what the car ran."""
    c = Controller(replace(P, rewind_speed=15.0, back_s=0.0, search_s=0.0))
    t = 0.0
    for _ in range(30):
        c.step(lane(conf=Confidence.ONE_EDGE), t); t += DT
    while not c.rewinding:
        c.step(lane(conf=Confidence.LOST), t); t += DT
    c.forget_motion(Command(wheel=70, speed=40))
    assert not c.rewinding and c.last == Command(wheel=70, speed=40)
    cmds = [c.step(lane(conf=Confidence.LOST), t + k * DT) for k in range(60)]
    back = [cmd for cmd in cmds if cmd.speed < 0]
    assert back and all(cmd.wheel == 70 for cmd in back)       # only what it drove since
    c.forget_motion(Command(wheel=50, speed=-25))
    assert c.last.speed == 0                                    # never carries a reverse on


# --- a push: the lane turns more than the car's own commands explain ----------------

import math
from core import car_specs

JDT = 0.05


def hlane(conf=Confidence.BOTH_EDGES, heading=0.0, x_cm=0.0):
    """A lane with a heading (deg, + right); x_cm moves the steering target."""
    if conf == Confidence.LOST:
        return LaneEstimate(np.zeros((0, 2)), conf, None, None, 0.0, 30.0)
    return LaneEstimate(np.zeros((5, 2)), conf, x_cm / 40, (x_cm, 9.0), 0.0, 30.0, heading_deg=heading)


def feed(c, lanes, t0=0.0):
    """One frame per lane, JDT apart; returns (commands, next time)."""
    out, t = [], t0
    for l in lanes:
        out.append(c.step(l, t)); t += JDT
    return out, t


def warm(c, n=10, conf=Confidence.BOTH_EDGES):
    return feed(c, [hlane(conf)] * n)


def test_sudden_turn_is_a_jolt():
    c = Controller(P)
    cmds, t = warm(c)
    feed(c, [hlane(Confidence.BOTH_EDGES, 60.0)], t)
    assert not c.doubting                                     # one frame could be a misreading...
    feed(c, [hlane(Confidence.BOTH_EDGES, 60.0)], t + JDT)
    assert c.doubting                                         # ...two in a row are a push
    cmd = c.step(hlane(Confidence.ONE_EDGE, 60.0, x_cm=8.0), t + 2 * JDT)
    assert c.lost_since is not None                            # treated as lost: memory mode
    assert cmd.wheel == pytest.approx(cmds[-1].wheel) and cmd.speed <= P.lost_speed


def test_gradual_push_is_a_jolt():
    c = Controller(P)
    _, t = warm(c)
    cmds, _ = feed(c, [hlane(Confidence.ONE_EDGE, 10.0 * k) for k in range(1, 7)], t)
    assert all(cmd.wheel == pytest.approx(50.0) for cmd in cmds[:-1])   # straight commands
    assert c.doubting


def own_yaw_deg(cmd, dt):
    """The yaw of the commands at the straight-line speed (no slowdown in a turn)."""
    v = car_specs.speed_cm_s(cmd.speed)
    steer = math.radians((cmd.wheel - 50) / 50 * car_specs.MAX_STEER_DEG)
    return math.degrees(v / car_specs.WHEELBASE_CM * math.tan(steer) * dt)


def test_turn_explained_by_the_commands_is_not_a_jolt():
    # the lane turns as the commands do at their straight speed, so the controller must
    # reckon its own turn the same way (no turn slowdown), or the gap would be unexplained
    c = Controller(replace(P, speed_table=[[0.0, 100.0], [1.0, 100.0]], speed_max=100.0, steer_gain=3.0,
                           turn_slowdown=False))
    heading, t = 0.0, 0.0
    for _ in range(40):                                       # full right lock, speed up to 100 (50 cm/s)
        cmd = c.step(hlane(Confidence.BOTH_EDGES, heading, x_cm=30.0), t)
        heading -= own_yaw_deg(cmd, JDT)                      # the lane swings left as the car turns right
        t += JDT
    assert cmd.wheel == 100 and cmd.speed == pytest.approx(100.0)
    assert own_yaw_deg(cmd, 6 * JDT) > 2 * P.jolt_deg          # a big turn, all of it explained
    assert not c.doubting


def test_small_change_is_not_a_jolt():
    c = Controller(P)
    _, t = warm(c)
    feed(c, [hlane(Confidence.BOTH_EDGES, 10.0)] * 5, t)
    assert not c.doubting


def test_jolt_across_lost_frames():
    c = Controller(P)
    _, t = warm(c)
    feed(c, [hlane(Confidence.LOST), hlane(Confidence.LOST)] + [hlane(Confidence.ONE_EDGE, 60.0)] * 2, t)
    assert c.doubting


def test_a_long_gap_is_not_bridged():
    c = Controller(P)
    _, t = warm(c)
    feed(c, [hlane(Confidence.LOST)] * 20 + [hlane(Confidence.ONE_EDGE, 60.0)] * 2, t)
    assert not c.doubting


def test_no_jolt_in_turn_memory():
    from tests.test_turn_memory import into_turn
    c = Controller(P)
    _, t = into_turn(c)
    c.step(LaneEstimate(np.zeros((5, 2)), Confidence.ONE_EDGE, 1 / 40, (1.0, 25.0), 0.05, 30.0,
                        heading_deg=0.0), t)
    assert c.in_turn_memory
    for k in (1, 2):
        c.step(LaneEstimate(np.zeros((5, 2)), Confidence.ONE_EDGE, 1 / 40, (1.0, 25.0), 0.05, 30.0,
                            heading_deg=60.0), t + k * 0.04)
    assert c.in_turn_memory and not c.doubting


def test_doubt_ends_with_dashes():
    c = Controller(P)
    _, t = warm(c)
    _, t = feed(c, [hlane(Confidence.ONE_EDGE, 60.0)] * 2, t)
    assert c.doubting
    _, t = feed(c, [hlane(Confidence.ONE_EDGE, 60.0)] * P.recover_frames, t)
    assert c.doubting                                         # one edge does not end it
    feed(c, [hlane(Confidence.DASHES, 60.0)] * P.recover_frames, t)
    assert not c.doubting


def test_forget_motion_ends_the_doubt():
    c = Controller(P)
    _, t = warm(c)
    feed(c, [hlane(Confidence.ONE_EDGE, 60.0)] * 2, t)
    assert c.doubting
    c.forget_motion(Command(wheel=50, speed=0))
    assert not c.doubting


def test_noisy_one_edge_heading_is_not_a_jolt():
    rng = np.random.default_rng(0)
    c = Controller(P)
    t = 0.0
    for k in range(100):
        c.step(hlane(Confidence.ONE_EDGE, 0.2 * k + rng.uniform(-8, 8)), t); t += JDT
        assert not c.doubting


def test_commanded_turn_that_did_not_happen_is_not_a_jolt():
    """In a steady corner (or when the wheels slip) the car turns less than its commands
    say, and the lane's heading stays put: the commands explain anywhere between none
    and all of their turn."""
    c = Controller(replace(P, speed_table=[[0.0, 60.0], [1.0, 60.0]], steer_gain=3.0))
    t = 0.0
    for _ in range(40):
        c.step(hlane(Confidence.BOTH_EDGES, 0.0, x_cm=30.0), t); t += JDT
        assert not c.doubting
    assert c.last.wheel == 100


@pytest.mark.parametrize("spike_at", [0, 1, 4])
def test_a_one_frame_misreading_is_not_a_jolt(spike_at):
    """The heading is this frame's own fit: one odd frame, as the newest reading or as the
    oldest one the window compares with, must not count as a push."""
    c = Controller(P)
    headings = [30.0] * 16                                   # the spike leaves the window again
    headings[6 + spike_at] = -30.0
    for k, h in enumerate(headings):
        c.step(hlane(Confidence.ONE_EDGE, h), k * JDT)
        assert not c.doubting



# --- the recovery ladder: memory, rewind, back up turned, search forward, wait ----------

LOST = hlane(Confidence.LOST)


def x_for_wheel(wheel):
    """The target x (cm, 9 cm ahead) that pure pursuit turns into this wheel."""
    lo, hi = -40.0, 40.0
    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if steer_to_wheel((mid, 9.0), P) < wheel else (lo, mid)
    return lo


def phase(c, cmd):
    if c.searching:
        return "search"
    if c.rewinding:
        return "rewind" if cmd.wheel not in (0.0, 100.0) else "back"
    if cmd == Command.stop():
        return "stop"
    return "memory" if c.lost_since is not None else "drive"


def ladder(c, n=200, t=0.0, lanes=None):
    """Feed LOST frames (or lanes[k] when given); returns [(phase, cmd, t)]."""
    out = []
    for k in range(n):
        l = lanes[k] if lanes and k < len(lanes) and lanes[k] is not None else LOST
        cmd = c.step(l, t)
        out.append((phase(c, cmd), cmd, t)); t += JDT
    return out


def runs_of(rows):
    out = []
    for ph, _, _ in rows:
        if not out or out[-1][0] != ph:
            out.append([ph, 0])
        out[-1][1] += 1
    return out


def drive_at(c, wheel, n=10, conf=Confidence.BOTH_EDGES, heading=None):
    """Drive n frames at this wheel (keep |wheel - 50| < turn_commit_wheel: no turn memory)."""
    x = x_for_wheel(wheel)
    cmds, t = feed(c, [hlane(conf, heading, x_cm=x)] * n)
    assert cmds[-1].wheel == pytest.approx(wheel, abs=0.5)
    return t


def test_ladder_order_with_reverse():
    c = Controller(P)
    t = drive_at(c, 62)
    rows = ladder(c, t=t)
    assert [ph for ph, _ in runs_of(rows)] == ["memory", "rewind", "back", "search", "stop"]
    assert c.road_side == 1
    by = {ph: [(cmd, tt) for p_, cmd, tt in rows if p_ == ph] for ph in ("memory", "rewind", "back", "search")}
    assert all(0 < cmd.speed <= P.lost_speed for cmd, _ in by["memory"])
    assert all(cmd.speed == -P.rewind_speed and cmd.wheel == pytest.approx(62, abs=0.5) for cmd, _ in by["rewind"])
    assert all(cmd == Command(wheel=0, speed=-P.rewind_speed) for cmd, _ in by["back"])
    assert all(cmd == Command(wheel=100, speed=P.search_speed) for cmd, _ in by["search"])
    assert len(by["back"]) * JDT == pytest.approx(P.back_s, abs=JDT + 1e-9)
    assert len(by["search"]) * JDT == pytest.approx(P.search_s, abs=JDT + 1e-9)


def into_search(c, t):
    """LOST frames until the search starts; returns the time of the next frame."""
    for _ in range(400):
        c.step(LOST, t); t += JDT
        if c.searching:
            return t
    raise AssertionError("no search")


def test_found_during_search_stops_then_drives():
    c = Controller(P)
    t = into_search(c, drive_at(c, 62))
    cmds, _ = feed(c, [hlane(Confidence.BOTH_EDGES, 0.0)] * (P.recover_frames + 2), t)
    assert all(cmd == Command(wheel=100, speed=P.search_speed) for cmd in cmds[:P.recover_frames - 1])
    assert cmds[P.recover_frames - 1] == Command.stop() and not c.searching
    assert [cmd.speed for cmd in cmds[P.recover_frames:]] == pytest.approx(
        [P.speed_rise_per_frame * k for k in (1, 2)])


@pytest.mark.parametrize("heading,wheel,side", [(-20.0, 62, -1), (None, 40, -1), (3.0, 62, 1), (None, 50, 1)])
def test_road_side_from_heading_then_wheel(heading, wheel, side):
    c = Controller(P)
    t = drive_at(c, wheel, heading=heading)
    into_search(c, t)
    assert c.road_side == side


def make_doubt(c, heading=-60.0):
    """Drive straight, then a push: two frames of one edge at `heading`."""
    _, t = warm(c)
    _, t = feed(c, [hlane(Confidence.ONE_EDGE, heading)] * 2, t)
    assert c.doubting
    return t


def test_road_side_is_fixed_during_the_ladder():
    c = Controller(P)
    t = into_search(c, make_doubt(c, -60.0))
    assert c.road_side == -1
    cmds, _ = feed(c, [hlane(Confidence.ONE_EDGE, 40.0)] * 2, t)       # doubted: still lost
    assert c.searching and all(cmd == Command(wheel=0, speed=P.search_speed) for cmd in cmds)


def test_wait_ends_on_any_lane_and_drops_doubt():
    c = Controller(P)
    rows = ladder(c, t=make_doubt(c))
    assert rows[-1][0] == "stop" and c.doubting
    t = rows[-1][2] + JDT
    cmd = c.step(hlane(Confidence.ONE_EDGE, 10.0), t)
    assert not c.doubting and cmd == Command.stop()
    cmds, _ = feed(c, [hlane(Confidence.ONE_EDGE, 10.0)] * (P.recover_frames + 1), t + JDT)
    assert cmds[-1].speed > 0                                    # then it drives again


def test_search_is_not_replayed():
    c = Controller(P)
    t = into_search(c, drive_at(c, 62))
    cmds, t = feed(c, [hlane(Confidence.BOTH_EDGES, 0.0)] * (P.recover_frames + 15), t)   # found
    assert cmds[-1].wheel == pytest.approx(50.0)
    rows = ladder(c, t=t)
    rewound = [cmd for ph, cmd, _ in rows if ph == "rewind"]
    assert rewound and all(cmd.wheel == pytest.approx(50.0) for cmd in rewound)


def test_jolt_during_the_ladder_does_not_restart_it():
    c = Controller(P)
    t = drive_at(c, 62)
    rows = ladder(c, n=60, t=t)
    back_at = next(k for k, (ph, _, _) in enumerate(rows) if ph == "back")
    c2 = Controller(P)
    t = drive_at(c2, 62)
    push = [None] * back_at + [hlane(Confidence.ONE_EDGE, 0.0)] * 2 + [hlane(Confidence.ONE_EDGE, 60.0)] * 2
    push[back_at + 1] = LOST                                    # never 3 lane frames in a row
    rows2 = ladder(c2, n=200, t=t, lanes=push)
    assert [ph for ph, _ in runs_of(rows2)] == ["memory", "rewind", "back", "search", "stop"]


def test_forget_motion_ends_the_ladder():
    c = Controller(P)
    into_search(c, make_doubt(c))
    assert c.searching and c.doubting
    c.forget_motion(Command(wheel=50, speed=0))
    assert not (c.rewinding or c.searching or c.doubting)


# --- fix B: a ladder that fits in the time the race allows ------------------------------

def test_rewind_is_capped():
    c = Controller(replace(P, speed_table=[[0.0, 70.0], [1.0, 70.0]]))
    t = drive_at(c, 52, n=60)                                   # about 2 s of history, up to speed 70
    rows = ladder(c, t=t)
    rewind = [tt for ph, _, tt in rows if ph == "rewind"]
    assert rewind and len(rewind) * JDT == pytest.approx(P.rewind_max_s, abs=JDT + 1e-9)
    assert [ph for ph, _ in runs_of(rows)] == ["memory", "rewind", "back", "search", "stop"]


def test_no_rewind_after_a_push():
    c = Controller(P)
    rows = ladder(c, t=make_doubt(c))
    assert [ph for ph, _ in runs_of(rows)] == ["memory", "back", "search", "stop"]


def test_ladder_fits_the_race_limit():
    p = Params()
    assert p.memory_timeout_s + p.rewind_max_s + p.back_s + p.search_s <= 5.0


# --- final review: one ladder per loss, even when the lane flickers -----------------------

def test_a_flicker_after_the_ladder_does_not_start_another():
    """After a ladder ends in wait, one lane frame now and then (a false line seen from off
    the road) must not start the search again: a new ladder needs real driving first."""
    c = Controller(P)
    t = make_doubt(c)
    rows = ladder(c, n=200, t=t)                               # memory, (back,) search, wait
    assert rows[-1][0] == "stop"
    t = rows[-1][2] + JDT
    searches = 0
    for k in range(int(30.0 / JDT)):                           # 30 s: one lane frame every 4 s
        lane_ = hlane(Confidence.ONE_EDGE, 0.0) if k % 80 == 0 else LOST
        cmd = c.step(lane_, t); t += JDT
        searches += c.searching
        assert not c.rewinding, k                             # never replays the history from before the push
    assert searches == 0


def test_a_new_loss_after_a_search_recovery_does_not_replay_old_history():
    c = Controller(P)
    t = into_search(c, make_doubt(c))
    cmds, t = feed(c, [hlane(Confidence.BOTH_EDGES, 0.0)] * P.recover_frames, t)   # found: stop
    assert cmds[-1] == Command.stop()
    _, t = feed(c, [hlane(Confidence.BOTH_EDGES, 0.0)] * 2, t)                     # drives a little
    rows = ladder(c, t=t)
    rewound = [cmd for ph, cmd, _ in rows if ph == "rewind"]
    assert all(cmd.wheel == pytest.approx(50.0) for cmd in rewound)               # only the new driving


def test_no_jolt_just_after_a_corner_turn():
    # Run 202324, 31.1-31.4 s: 1.8 s after the right U-turn one edge's heading jumped from 56
    # to -21 deg (the road after a turn comes in at a new angle and the edge jumps between
    # lines); read as a push, it started the back-up ladder and the car left the mat
    c = Controller(replace(P, jolt_after_corner_s=2.0))
    cmds, t = warm(c)
    c._corner_end_t = t - 0.5
    feed(c, [hlane(Confidence.ONE_EDGE, 60.0)] * 2, t)
    assert not c.doubting
    later = Controller(replace(P, jolt_after_corner_s=2.0))   # after that time it is a push again
    cmds, t = warm(later)
    later._corner_end_t = t - 2.5
    feed(later, [hlane(Confidence.BOTH_EDGES, 60.0)] * 2, t)
    assert later.doubting
