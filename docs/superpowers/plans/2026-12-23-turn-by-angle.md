# Plan: ending a corner turn by the angle the camera measures (#50)

Design: `docs/superpowers/specs/2026-12-23-turn-by-angle-design.md`. Each step goes test first.
The new tests go in `tests/test_camera_yaw.py` (the measurement) and `tests/test_turn_by_angle.py`
(controller, driver).

1. **A room above the horizon in the synthetic frames.** `tests/synth.py`: `room_panorama` (a
   360-degree wall of random blocks), `room_rays` (each pixel's azimuth and elevation, through the
   pinhole or the measured lens) and `room_frame` (the room at a heading, a floor below).
2. **The measurement.** `driver/yaw.py`: `camera_model` (K, distortion and horizon row from the
   calibration), `band_maps` (the cylinder's remap maps) and `CameraYaw` (`update`, `reset`).
   - Tests: the horizon and focal length of both cameras; turns from -5 to +5 deg within 0.2 deg;
     a standing car; a changing floor; a plain room gives None; an implausible jump; reset.
   - Then on the recordings at 640x360: lock totals, the full-lap total, the responses and the time
     a frame; `yaw_min_response` from the noise floor.
3. **Params.** `turn_by_angle` (default off), the five angle gates, `yaw_deg_px`,
   `yaw_min_response`, `yaw_max_deg_s`, with their checks.
4. **The controller.** `take_yaw`, the angle counted from the frame after the turn's start (the
   commands' yaw in a frame without one), the angle gates in `_done_confidence`, `_done_out` and
   the caps, `turned_deg`.
   - Tests with traced lanes: a U-turn's one edge before and after 150 deg, whatever the time; a
     normal turn's 60 deg, a right one's own angle; the outer side's 65 deg (a U-turn's 150); both
     caps; `corner_max_s` still a backstop; a frame without a camera yaw (the turn's camera rate,
     the last turn's, the commands'); a turn the camera mostly missed; a left turn; the angle's
     start and reset; the switch off.
5. **Driver and overlay.** `Driver` builds the measurement with the calibration, runs it on the
   resized frame, hands the yaw on; `forget_motion` resets it. `DriveResult.turned_deg` and the
   angle in `state_text` (the window and the overlay video).
6. **After the design review** (two reviewers: the measurement, the gates against 10 runs): the
   response gate at 0.2 with its basis, the plausibility cap over at least one camera frame at
   250 deg/s, no yaw after a 0.5 s gap, NaN rejected; the U-turn's one-edge angle 150, a right
   corner's own one-edge angle, the outer side in a U-turn from that angle; a missing frame filled
   by the camera's own rate; a turn the camera mostly missed judged by the seconds.
7. **The real-car set and checks.**
   - Replays of the real runs with and without the angle gates: each turn's end, its angle and
     why it ended, frames without a camera yaw, the time a frame.
   - Set `turn_by_angle` and `corner_max_s` 15 s in `params/classic_out30.json`.
   - The related suites; a short `real_mat` race (the simulator's room turns with the car).
   - Then a fresh review, and the user drives.
8. **After the code review.** A U-turn's one-edge end needs the road on its inner side
   (`uturn_done_inner`, on in classic_out30: 161323's first U-turn ended at 155 deg with the
   road 3.1 cm outward); the band kept for the next frame is a copy (`phaseCorrelate` windows its
   inputs in place when no padding is needed).
9. **After the final review.** A frame after a video gap is read up to 2 s, and a frame without a
   camera yaw counts at most 0.6 s of a gap (the car stands); only the commands' guess counts
   toward the seconds rule, which then holds for the rest of the turn; a stuck lock leaves no rate
   for its side. The simulator's noise pick stays as it was: one that never repeats a picture
   changed the seeded dark_mat lap (no lap), and repeats move the simulated yaw about 1 % in a race.
