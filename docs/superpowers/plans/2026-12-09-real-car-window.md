# Real Car Window Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** `python simulate.py --car` runs the driver on the real car from the broadcast window, with manual driving, recording and stops on every failure.

**Architecture:** `core/car_link.py` holds the two network parts: `CarCamera` keeps the newest RTSP frame on a thread, and `CarLink` sends the current command at 20 Hz on a thread with a watchdog. `sim/car_session.py` holds `CarSession`, a session without a track that the existing window draws. The window skips the map and lap chips when `session.has_track` is false.

**Tech Stack:** Python 3, OpenCV (`cv2.VideoCapture`), pygame, `socket`, `threading`, pytest.

**Spec:** [docs/superpowers/specs/2026-12-09-real-car-window-design.md](../specs/2026-12-09-real-car-window-design.md)

## Global Constraints

- Packet: `core.controls.build_packet(cmd)`, sent to `("172.16.11.1", 23458)` at 20 Hz.
- Video: `rtsp://172.16.11.1/live/ch00_1`. Record at `car_specs.VIDEO_FPS`, at the frame's own size.
- Watchdog: stop when `send` has not been called for 0.3 s. A frame older than `params.memory_timeout_s` (0.5 s) means stop and `NO VIDEO`.
- Stop = `Command.stop()`. `CarLink.stop()` and `close()` send it `STOP_REPEATS = 5` times.
- No reverse on the car. `Command` already clamps the speed to 0 or more.
- Tests never open a socket to the car or the RTSP URL. Sockets, captures and clocks are injected.
- Repo files are in English. Commits end with `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.

## Review Focus

1. The camera thread hits an exception in `read()` (OpenCV error). It must survive and reopen the stream, not die silently. Test in Task 2.
2. The window is closed with its X button, or a tick raises, while in Auto. `CarLink.close()` must still run. Test in Task 5.
3. Pause or the menu is closed again while in Auto. The car must not drive off by itself, so it resumes in Manual at speed 0. Test in Task 4.
4. The stream comes back after `NO VIDEO`. Driving continues in the current mode, and the first new frame is processed normally. Test in Task 4.
5. A recording where a frame has another size than the first one. It must be resized to the recording's size, and no row is lost. Test in Task 4.

---

### Task 1: `CarLink`, the command sender with a watchdog

**Files:**
- Create: `core/car_link.py`
- Test: `tests/test_car_link.py`

**Interfaces:**
- Produces:
  - `CAR_IP = "172.16.11.1"`, `CONTROL_PORT = 23458`, `RTSP_URL = "rtsp://172.16.11.1/live/ch00_1"`, `STOP_REPEATS = 5`
  - `class CarLink(sock=None, address=(CAR_IP, CONTROL_PORT), rate_hz=20.0, watchdog_s=0.3, clock=time.monotonic)`:
    - `start() -> CarLink` (starts the sender thread, returns self);
    - `send(cmd: Command) -> None` (sets the command and the time it was set);
    - `pump() -> Command` (sends one packet now: the set command, or stop if it is older than `watchdog_s`; returns what was sent);
    - `stop() -> None` (the set command becomes stop, and stop is sent `STOP_REPEATS` times now);
    - `close() -> None` (`stop()`, ends the thread, closes the socket, idempotent);
    - `closed: bool`.
  - `sock=None` creates a UDP socket. Tests pass an object with `sendto(data, address)`.

- [ ] **Step 1: Write the failing tests**

```python
class FakeSock:
    def __init__(self): self.sent = []
    def sendto(self, data, address): self.sent.append((bytes(data), address))
    def close(self): pass

def test_pump_sends_the_packet_of_the_command():
    now = [0.0]; s = FakeSock(); link = CarLink(sock=s, clock=lambda: now[0])
    link.send(Command(70, 40)); link.pump()
    assert s.sent == [(build_packet(Command(70, 40)), (CAR_IP, CONTROL_PORT))]

def test_a_command_older_than_the_watchdog_becomes_stop():
    now = [0.0]; s = FakeSock(); link = CarLink(sock=s, clock=lambda: now[0])
    link.send(Command(70, 40)); now[0] = 0.31
    assert link.pump() == Command.stop() and s.sent[-1][0] == build_packet(Command.stop())

def test_nothing_sent_yet_means_stop():
    link = CarLink(sock=FakeSock(), clock=lambda: 0.0)
    assert link.pump() == Command.stop()

def test_close_ends_with_stop_packets_and_is_idempotent():
    s = FakeSock(); link = CarLink(sock=s).start(); link.send(Command(70, 40))
    link.close(); link.close()
    assert [d for d, _ in s.sent[-STOP_REPEATS:]] == [build_packet(Command.stop())] * STOP_REPEATS
    assert link.closed

def test_the_thread_sends_about_20_packets_per_second():
    s = FakeSock(); link = CarLink(sock=s).start()
    for _ in range(5): link.send(Command(60, 30)); time.sleep(0.1)
    link.close()
    assert 7 <= len(s.sent) - STOP_REPEATS <= 13
```

- [ ] **Step 2: Run them to make sure they fail**

Run: `python -m pytest tests/test_car_link.py -q`
Expected: FAIL with `ModuleNotFoundError: core.car_link`

- [ ] **Step 3: Implement `CarLink` in `core/car_link.py`**

A `threading.Lock` guards `(command, set_at)`. The thread runs `while not closed: pump(); sleep(1 / rate_hz)`, and `close()` joins it with a 1 s timeout. The module docstring says what the file is for and that nothing is sent until `start()`.

- [ ] **Step 4: Run the tests to make sure they pass**

Run: `python -m pytest tests/test_car_link.py -q`
Expected: 5 passed

- [ ] **Step 5: Commit** — `feat: send commands to the real car with a watchdog`

### Task 2: `CarCamera`, the newest frame of the stream

**Files:**
- Modify: `core/car_link.py`
- Test: `tests/test_car_link.py`

**Interfaces:**
- Produces:
  - `@dataclass(frozen=True) class Frame: index: int; t: float; image: np.ndarray` (`index` counts the frames read since `start`; `t` is `clock()` when the frame was read).
  - `class CarCamera(url=RTSP_URL, open_capture=cv2.VideoCapture, reopen_s=1.0, clock=time.monotonic)`:
    - `start() -> CarCamera`;
    - `latest() -> Optional[Frame]`;
    - `wait_first(timeout_s: float) -> bool`;
    - `close() -> None` (ends the thread, releases the capture, idempotent).
  - The capture object has `isOpened()`, `read() -> (ok, image)` and `release()`.

- [ ] **Step 1: Write the failing tests**

```python
class FakeCapture:
    def __init__(self, images, fail_at=None): self.images, self.fail_at, self.n = list(images), fail_at, 0
    def isOpened(self): return True
    def read(self):
        if self.fail_at is not None and self.n == self.fail_at: raise cv2.error("boom")
        if not self.images: time.sleep(0.01); return False, None
        self.n += 1; return True, self.images.pop(0)
    def release(self): pass

def img(v): return np.full((720, 1280, 3), v, np.uint8)

def test_latest_is_the_newest_frame():
    cam = CarCamera(open_capture=lambda url: FakeCapture([img(1), img(2), img(3)])).start()
    assert cam.wait_first(1.0); time.sleep(0.1)
    f = cam.latest(); cam.close()
    assert f.index == 2 and f.image[0, 0, 0] == 3

def test_a_stream_that_fails_or_raises_is_opened_again():
    caps = iter([FakeCapture([], fail_at=0), FakeCapture([img(5)])])
    cam = CarCamera(open_capture=lambda url: next(caps, FakeCapture([])), reopen_s=0.01).start()
    assert cam.wait_first(1.0); f = cam.latest(); cam.close()
    assert f.image[0, 0, 0] == 5

def test_wait_first_times_out_without_frames():
    class Closed(FakeCapture):
        def isOpened(self): return False
    cam = CarCamera(open_capture=lambda url: Closed([]), reopen_s=0.01).start()
    assert not cam.wait_first(0.2); cam.close()
    assert cam.latest() is None
```

- [ ] **Step 2: Run them to make sure they fail**

Run: `python -m pytest tests/test_car_link.py -q -k "latest or opened or wait_first"`
Expected: FAIL with `ImportError: cannot import name 'CarCamera'`

- [ ] **Step 3: Implement `Frame` and `CarCamera` in `core/car_link.py`**

The thread opens the capture. If it is not opened, it waits `reopen_s` and tries again. It then reads in a loop and stores each frame under a lock. When `read` fails or raises, it releases the capture, waits `reopen_s` and reopens. `wait_first` waits on a `threading.Event` that is set by the first frame.

- [ ] **Step 4: Run the tests to make sure they pass**

Run: `python -m pytest tests/test_car_link.py -q`
Expected: 8 passed

- [ ] **Step 5: Commit** — `feat: read the newest frame of the car's camera`

### Task 3: What the window needs from a session

**Files:**
- Modify: `sim/session.py`
- Test: `tests/sim/test_session.py`

**Interfaces:**
- Produces:
  - `Action.EMERGENCY_STOP`;
  - on `Session`: `has_track = True` (class attribute), `fps` (property, `self.sim.fps`) and `menu_items` (attribute, `MENU_ITEMS`).
  - `Session.handle(Action.EMERGENCY_STOP)`: mode `"manual"`, `manual.speed = 0`, `manual.wheel = WHEEL_CENTER`. It also works while paused, but not while the menu is open (the menu already stops the car).

- [ ] **Step 1: Write the failing tests**

```python
def test_emergency_stop_switches_to_manual_at_rest():
    s = Session(sim=SimParams(effects=False))
    for _ in range(20): s.tick(Held())
    s.handle(Action.EMERGENCY_STOP)
    assert s.mode == "manual" and s.manual.speed == 0 and s.manual.wheel == 50

def test_session_tells_the_window_its_kind():
    s = Session(sim=SimParams())
    assert s.has_track and s.fps == SimParams().fps and s.menu_items == MENU_ITEMS
```

- [ ] **Step 2: Run them to make sure they fail**

Run: `python -m pytest tests/sim/test_session.py -q -k "emergency or kind"`
Expected: FAIL with `AttributeError: EMERGENCY_STOP`

- [ ] **Step 3: Add the action and the three attributes to `sim/session.py`**

- [ ] **Step 4: Run the tests to make sure they pass**

Run: `python -m pytest tests/sim/test_session.py -q`
Expected: all passed

- [ ] **Step 5: Commit** — `feat: emergency stop key in the broadcast session`

### Task 4: `CarSession`

**Files:**
- Create: `sim/car_session.py`
- Test: `tests/sim/test_car_session.py`

**Interfaces:**
- Consumes:
  - `Frame`, `CarCamera.latest()`, `CarLink.send/stop/close` (Tasks 1-2);
  - `Action`, `Held`, `ManualControl` (Task 3);
  - `Recorder` (`driver/recording.py`).
- Produces:
  - `CAR_MENU_ITEMS = ("Resume", "Restart", "Quit")`, `WINDOW_FPS = 30.0`;
  - `@dataclass class CarStep: index: int; t: float; frame: np.ndarray; result: DriveResult` (what `session.last` holds, read by `_draw_camera`);
  - `class CarSession(camera, link, params=None, out_dir="output", record=False, clock=time.monotonic)`:
    - attributes: `has_track = False`, `fps = WINDOW_FPS`, `menu_items = CAR_MENU_ITEMS`, `mode`, `paused`, `menu_open`, `menu_index`, `quit`, `last: Optional[CarStep]`, `wanted: Command`;
    - properties: `recording`, `clock` (seconds since start or restart), `video_age: Optional[float]`, `no_video: bool` (no frame yet, or `video_age > params.memory_timeout_s`);
    - methods: `tick(held: Held) -> Optional[CarStep]` (the `CarStep` of a new frame, else `None`), `handle(action: Action)`, `close()`.
- Rules:
  - start in Manual at speed 0;
  - `ManualControl(SimParams(reverse_max_pct=0.0))`;
  - `Driver(params, "car")`;
  - every tick calls `link.send(wanted)`, with `wanted = Command.stop()` while `paused`, `menu_open` or `no_video`;
  - leaving pause or the menu puts Manual at speed 0;
  - `EMERGENCY_STOP` is Manual at rest, plus `link.stop()`;
  - `RESTART` is Manual at rest, a new `Driver`, the clock from 0 and `link.stop()`;
  - `NEXT_TRACK` does nothing;
  - `QUIT` and `close()` end the recording and call `link.close()`;
  - recording starts lazily on the next new frame, at that frame's size, stem `car_<YYYYmmdd_HHMMSS>` (never overwritten). Later frames of another size are resized, and the CSV row holds `wanted`.

- [ ] **Step 1: Write the failing tests**

```python
class FakeCamera:
    def __init__(self): self.frame = None
    def latest(self): return self.frame
    def close(self): pass

class FakeLink:
    def __init__(self): self.sent, self.stops, self.closed = [], 0, False
    def send(self, cmd): self.sent.append(cmd)
    def stop(self): self.stops += 1
    def close(self): self.closed = True

def setup(record=False, tmp=None):
    now = [0.0]; cam, link = FakeCamera(), FakeLink()
    s = CarSession(cam, link, out_dir=str(tmp or "output"), record=record, clock=lambda: now[0])
    return s, cam, link, now

def feed(cam, now, i, image=None):
    rng = np.random.default_rng(i)                     # any 1280x720 picture: only "same as a Driver" is checked
    cam.frame = Frame(i, now[0], image if image is not None else rng.integers(0, 255, (720, 1280, 3), np.uint8))

def test_starts_in_manual_at_rest_and_sends_stop():
    s, cam, link, now = setup(); feed(cam, now, 0); s.tick(Held())
    assert s.mode == "manual" and link.sent[-1] == Command.stop()

def test_auto_sends_the_drivers_command():
    s, cam, link, now = setup(); s.handle(Action.TOGGLE_MODE)
    ref = Driver(Params(), "car")
    for i in range(5):
        now[0] = i * 0.05; feed(cam, now, i); s.tick(Held())
        expected = ref.step(cam.frame.image, cam.frame.t).command
    assert link.sent[-1] == expected

def test_manual_never_reverses():
    s, cam, link, now = setup(); feed(cam, now, 0)
    for _ in range(30): s.tick(Held(slower=True))
    assert link.sent[-1].speed == 0

def test_old_frame_stops_and_shows_no_video_then_driving_goes_on():
    s, cam, link, now = setup(); s.handle(Action.TOGGLE_MODE); feed(cam, now, 0); s.tick(Held())
    now[0] = 0.6; s.tick(Held())
    assert s.no_video and link.sent[-1] == Command.stop()
    feed(cam, now, 1); assert s.tick(Held()) is not None and not s.no_video and s.mode == "auto"

def test_space_pause_and_menu_stop_and_resume_in_manual_at_rest():
    for open_, close_ in ((Action.TOGGLE_PAUSE, Action.TOGGLE_PAUSE), (Action.TOGGLE_MENU, Action.TOGGLE_MENU)):
        s, cam, link, now = setup(); s.handle(Action.TOGGLE_MODE); feed(cam, now, 0)
        s.handle(open_); s.tick(Held()); assert link.sent[-1] == Command.stop()
        s.handle(close_); assert s.mode == "manual" and s.manual.speed == 0
    s, cam, link, now = setup(); s.handle(Action.TOGGLE_MODE); s.handle(Action.EMERGENCY_STOP)
    assert s.mode == "manual" and link.stops == 1

def test_quit_closes_the_link():
    s, cam, link, now = setup(); s.handle(Action.QUIT)
    assert s.quit and link.closed

def test_recording_has_one_row_per_new_frame_with_the_sent_command(tmp_path):
    s, cam, link, now = setup(record=True, tmp=tmp_path)
    for i in range(4):
        now[0] = i * 0.05
        feed(cam, now, i, None if i != 2 else np.zeros((360, 640, 3), np.uint8))  # one smaller frame
        s.tick(Held()); s.tick(Held())                                            # second tick: same frame
    s.close()
    rows = list(csv.DictReader(open(next(tmp_path.glob("car_*.csv")))))
    assert len(rows) == 4 and all(float(r["speed"]) == 0 for r in rows)
```

- [ ] **Step 2: Run them to make sure they fail**

Run: `python -m pytest tests/sim/test_car_session.py -q`
Expected: FAIL with `ModuleNotFoundError: sim.car_session`

- [ ] **Step 3: Implement `CarSession` in `sim/car_session.py`**

The module docstring says what the file is for: the broadcast window's session on the real car. `Session` and `CarSession` share only the attribute names the window reads, with no base class.

- [ ] **Step 4: Run the tests to make sure they pass**

Run: `python -m pytest tests/sim/test_car_session.py tests/sim/test_session.py -q`
Expected: all passed

- [ ] **Step 5: Commit** — `feat: broadcast session that drives the real car`

### Task 5: The window draws a session without a track

**Files:**
- Modify: `sim/broadcast.py`
- Test: `tests/sim/test_broadcast.py`

**Interfaces:**
- Consumes:
  - `has_track`, `fps`, `menu_items`, `clock`, `video_age`, `no_video` (Tasks 3-4);
  - `Action.EMERGENCY_STOP`.
- Changes:
  - `KEYS[pygame.K_SPACE] = Action.EMERGENCY_STOP`;
  - `KEY_HELP` gets `("SPACE", "stop now")`;
  - `clock.tick(session.fps)`;
  - the menu draws and clicks `session.menu_items`, using the first `len(session.menu_items)` rectangles;
  - when `not session.has_track`:
    - no map;
    - chips: the clock `m:ss.s`, `VIDEO <age:.2f> s` (or `VIDEO -`) and the confidence;
    - a `NO VIDEO` banner (color `CURB`) when `session.no_video`;
    - no off-track or race-over banner.

- [ ] **Step 1: Write the failing tests**

Fakes as in Task 4, imported from `tests/sim/test_car_session.py`.

```python
def test_window_runs_a_car_session_and_closes_the_link():
    s, cam, link, now = setup(); feed(cam, now, 0)
    run_window(s, max_frames=10)
    assert link.closed and s.last is not None

def test_window_closes_the_link_when_a_tick_raises():
    s, cam, link, now = setup(); feed(cam, now, 0)
    s.tick = lambda held: (_ for _ in ()).throw(RuntimeError("boom"))
    with pytest.raises(RuntimeError): run_window(s, max_frames=10)
    assert link.closed

def test_render_car_session_shows_no_video_banner():
    pygame.init(); screen = pygame.Surface((1280, 720))
    s, cam, link, now = setup()                      # no frame: NO VIDEO
    render(screen, s, Layout((1280, 720)))
    px = pygame.surfarray.array3d(screen).transpose(1, 0, 2)
    assert near(px[200:280, 500:780], (216, 54, 58)).mean() > 0.2

def test_space_key_is_emergency_stop():
    assert KEYS[pygame.K_SPACE] == Action.EMERGENCY_STOP
```

- [ ] **Step 2: Run them to make sure they fail**

Run: `python -m pytest tests/sim/test_broadcast.py -q`
Expected: the new tests FAIL (`AttributeError: race` from `_draw_map`, `KeyError` for SPACE)

- [ ] **Step 3: Make the changes in `sim/broadcast.py`**

- [ ] **Step 4: Run the tests to make sure they pass**

Run: `python -m pytest tests/sim -q`
Expected: all passed

- [ ] **Step 5: Commit** — `feat: broadcast window draws the real car's session`

### Task 6: `simulate.py --car` and the README

**Files:**
- Modify: `simulate.py`, `README.md`
- Test: `tests/sim/test_simulate_cli.py`

**Interfaces:**
- Consumes: `CarCamera`, `CarLink`, `RTSP_URL` (Tasks 1-2), and `CarSession` (Task 4). They are imported at module level in `simulate.py` so tests can monkeypatch `simulate.CarCamera`.
- Changes:
  - new flag `--car`;
  - `--track`, `--seed` and `--sim-params` default to `None` and get their old defaults when `--car` is not given;
  - any of them together with `--car` is `_fail("--car drives the real car; --track, --seed and --sim-params are for the simulator")`;
  - with `--car`:
    - `camera = CarCamera().start()`;
    - if `camera.wait_first(5.0)` is false: `camera.close()`, then `_fail(f"no video from {RTSP_URL}. Is the computer on the car's WiFi?")`;
    - else `run_window(CarSession(camera, CarLink().start(), params, args.out_dir, args.record))`, and `camera.close()` in a `finally`.

- [ ] **Step 1: Write the failing tests**

```python
def test_car_with_simulator_options_is_an_error():
    res = run("--car", "--track", "oval")
    assert res.returncode == 2 and "--car" in res.stderr and "Traceback" not in res.stderr

def test_car_without_video_exits_with_the_wifi_hint(monkeypatch, capsys):
    import simulate
    class NoVideo:
        closed = False
        def start(self): return self
        def wait_first(self, timeout_s): return False
        def close(self): NoVideo.closed = True
    monkeypatch.setattr(simulate, "CarCamera", NoVideo)
    monkeypatch.setattr(simulate, "CarLink", lambda: pytest.fail("no link without video"))
    assert simulate.main(["--car"]) == 2
    assert "WiFi" in capsys.readouterr().err and NoVideo.closed
```

- [ ] **Step 2: Run them to make sure they fail**

Run: `python -m pytest tests/sim/test_simulate_cli.py -q`
Expected: FAIL (`unrecognized arguments: --car`)

- [ ] **Step 3: Implement the flag in `simulate.py`**

Also add the `--car` line to the module docstring.

- [ ] **Step 4: Run the whole suite**

Run: `python -m pytest -q`
Expected: all passed except the 4 known xfails

- [ ] **Step 5: README**

Add a section "Drive the real car", after "Simulator: broadcast window":
- the command;
- that it starts in Manual at rest;
- the keys table difference (`SPACE`, no `T`, no reverse);
- the list of automatic stops;
- the recordings' names;
- the first-run checklist from the spec (wheels in the air: steering direction, Auto steers toward the lane, `SPACE` and closing the window stop the wheels).

Also add `SPACE` to the broadcast window's keys table.

- [ ] **Step 6: Commit** — `feat: simulate.py --car drives the real car`
