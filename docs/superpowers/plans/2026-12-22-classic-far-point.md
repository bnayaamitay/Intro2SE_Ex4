# Plan: classic driver far point (#50)

Design: `docs/superpowers/specs/2026-12-22-classic-far-point-design.md`. Each step goes test first.

1. **The far point (lane).** Add `far_point(center_cm, along_cm, dir_cm) -> (point, side_cm)` to
   `driver/lane.py`, with tests on straight, bending and short lines. Add the params `far_point_cm`
   and `far_dir_cm`, and the `LaneEstimate` fields `far_point_cm` and `far_side_cm`, filled in
   `_estimate`. Test on a synthetic turning road.
2. **The blue dot.** The classic `Driver.step` fills `DriveResult.far_image`. Test it.
3. **The early outside line (controller).** Add the params `far_point`, `far_bend_min_cm`,
   `far_bend_full_cm` and `far_out_wheel`, with their validation. Then `_far_wanted`, the
   shared shift update, the outward wheel clamp and the tight-frame rule. Tests go in
   `tests/test_far_point.py`.
4. **The real-car set.** `params/classic_new_scale.json`: `far_point` on, `corner_out_right_cm` 0.
5. **Checks.** Related tests, a replay of `car_20261222_112348` (where the move out starts), one
   60 s `real_mat` race with the switch on and off. Then a fresh review, and the user drives.
