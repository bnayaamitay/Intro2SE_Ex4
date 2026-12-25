"""
The race broadcast window: watch the driver race on simulated tracks, or drive.

    python simulate.py                                  # the track screen: choose a track
                                                        # (the same driver settings as with --car)
    python simulate.py --track white_board --params my_params.json
    python simulate.py --track "My favorite S"          # a saved track, by its title
    python simulate.py --track random:7 --record        # also save videos + CSV in output/
    python simulate.py --car                            # the real car (on the car's WiFi)

Keys: SPACE stop now, M auto/manual, W/S faster/slower (reverse below 0, not on the
car), A/D steer, R restart, T track screen, V record, P pause, ESC menu.
On the car, C calibrates the camera: put the car centred and straight
on a straight section, standing still, and press C (one second). The lens is read from
core/camera_lens.json (python -m tools.lens_calibration measures it).
"""

from __future__ import annotations

import argparse
import json
import sys

from core.car_link import RTSP_URL, CarCamera, CarLink
from driver.params import CAR_PARAMS, load_params
from sim.params import read_sim_params
from sim.run import _fail
from sim.session import Session
from sim.track import TRACK_NAMES, load_track

FIRST_FRAME_WAIT_S = 5.0
RACE_S = 360.0      # a race in the window, unless --sim-params says otherwise: three laps of the white board (100 s
                    # each at the real car's speed), or one of the dark mat (300 s)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Race broadcast window (simulator or the real car).")
    ap.add_argument("--car", action="store_true", help="drive the real car (camera and commands over its WiFi)")
    ap.add_argument("--track", default=None,
                    help=f"{TRACK_NAMES}, a saved track's title or a .json file (default: the track screen)")
    ap.add_argument("--params", default=str(CAR_PARAMS),
                    help=f"driver parameters JSON (default: params/{CAR_PARAMS.name}, on the car and in the simulator)")
    ap.add_argument("--sim-params", default=None, help="simulator parameters JSON, on top of the track's own")
    ap.add_argument("--seed", type=int, default=None, help="seed for the randomness (default 0)")
    ap.add_argument("--record", action="store_true", help="save original video, overlay video and CSV")
    ap.add_argument("--out-dir", default="output", help="where recordings go (default: output)")
    args = ap.parse_args(argv)

    if args.car and (args.track is not None or args.seed is not None or args.sim_params is not None):
        return _fail("--car drives the real car; --track, --seed and --sim-params are for the simulator")
    seed = args.seed if args.seed is not None else 0
    if seed < 0:
        return _fail(f"--seed must be 0 or more, got {seed}")
    try:
        params = load_params(args.params)
        if not args.car:
            if args.track is not None:
                load_track(args.track)
            # once, here: a bad file ends the program now, not when a track opens
            sim = {"race_seconds": RACE_S, **(read_sim_params(args.sim_params) if args.sim_params is not None else {})}
    except (OSError, ValueError, KeyError, json.JSONDecodeError) as exc:
        return _fail(str(exc))

    from sim import broadcast                     # pygame only when the window opens
    if not args.car:
        from sim.picker import TrackPicker

        def make_session(name: str) -> Session:
            return Session(name, sim, params, seed, args.out_dir, args.record)

        session = make_session(args.track) if args.track is not None else None
        broadcast.run_app(make_session, TrackPicker(), session=session)
        return 0

    from sim.car_session import CarSession, lens_for_car
    from sim.laps import LapWatch
    lens, lens_note = lens_for_car()
    if lens_note:
        print(lens_note)
    camera = CarCamera().start()
    try:
        if not camera.wait_first(FIRST_FRAME_WAIT_S):
            return _fail(f"no video from {RTSP_URL}. Is the computer on the car's WiFi?")
        link = CarLink().start()
        session = CarSession(camera, link, params, args.out_dir, args.record, lens=lens, count_laps=LapWatch)
        if lens_note:
            session.show(lens_note)
        broadcast.run_window(session)
    finally:
        camera.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
