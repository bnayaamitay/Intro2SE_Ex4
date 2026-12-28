"""
All the numbers you can tune, in one place.

Distances that belong to the car and camera are in cm. Everything that depends
on the track (dash size, tracking windows, ...) is a fraction of the road width
measured while driving, because tracks differ and can be hand-drawn.

Parameters can be saved to / loaded from a JSON file, so the training step can
write better values without touching the code.
"""

from __future__ import annotations

import dataclasses
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Dict, List, Optional, Tuple, Union

from core import car_specs

if TYPE_CHECKING:
    from core.lens import Lens

A4_WIDTH_CM = 21.0
A4_LENGTH_CM = 29.7


@dataclass
class Calibration:
    """Where an A4 sheet, lying portrait and centered in front of the car, appears
    in the 640x360 frame.

    image_points: 4 (x, y) points in the order near-left, near-right, far-right, far-left.
    a4_near_cm: forward distance from the camera's ground point to the sheet's near edge.
    lens: the lens, when known (driver/camera.py builds the car's calibration with it).
    """

    image_points: List[Tuple[float, float]]
    a4_near_cm: float
    # the lens (core.lens.Lens at the 640x360 frame) when known: image_points are then
    # undistorted pixels and the bird's-eye view adds the distortion
    lens: Optional[Lens] = field(default=None, compare=False)


# Calibrations. Flat floor, camera height h, focal length f (640x360 frame),
# camera looking straight ahead from column 320. A floor point Z cm ahead and
# X cm to the side appears at   u = 320 + f*X/Z,   v = horizon + f*h/Z.
# The horizon row is where the road's edge lines meet (vanishing point).
# The A4 sheet is placed 20 cm ahead (near edge) to 49.7 cm (far edge).
# For the reference videos (another camera, h and f not known; h = 3, f ~ 370 assumed):
#   dark mat videos (2026110811*.mp4):  horizon ~ 177  -> road ~ 16 cm wide
#   white board video (4.mp4):          horizon ~ 174  -> road ~ 9 cm wide
# These two are for the reference videos. "car" is our car's camera, measured
# (core/car_specs.py), and is the default.

def _estimated_calibration(horizon_row: float, h_cm: float = car_specs.CAMERA_HEIGHT_CM, f_px: float = 370.0,
                           near_cm: float = 20.0) -> Calibration:
    """Where the A4 sheet would appear by the formulas above, for a camera whose horizon row, height and focal
    length (pixels) are known or assumed: no sheet has to be laid on the floor."""
    far_cm = near_cm + A4_LENGTH_CM
    half = A4_WIDTH_CM / 2

    def at(x_cm, z_cm):
        """The pixel (column, row) of a floor point x_cm to the right and z_cm ahead."""
        return (round(320 + f_px * x_cm / z_cm, 1), round(horizon_row + f_px * h_cm / z_cm, 1))

    return Calibration([at(-half, near_cm), at(half, near_cm), at(half, far_cm), at(-half, far_cm)],
                       near_cm)


@dataclass
class Params:
    # --- bird's-eye view (top-down picture of the floor in front of the car) ---
    bev_px_per_cm: float = 8.0
    bev_width_cm: float = 40.0
    bev_length_cm: float = 50.0
    bev_near_cm: float = 6.5  # forward distance of the bottom row from the camera (must be in view)

    # --- line detection ---
    line_diff_threshold: float = 60.0  # how different from the road a pixel must be
    line_far_threshold: float = 0.0    # far rows: down to this (thin, faint far lines); 0 = off...
    line_far_from_cm: float = 12.0     # ...from line_diff_threshold at this distance from the lens...
    line_far_cm: float = 22.0          # ...to line_far_threshold at this distance and beyond
    mend_gap_cm: float = 0.0           # a line a lamp's glare broke is one line again: gaps up to this long, where the
                                       # line is still seen (lines.mend_lines; 0 = off; run 20261223_230502, #50)
    mat_color: bool = False            # on/off: a road with a color of its own (the pink mat): only lines with that
                                       # color around them count, not the floor's (driver/mat.py; run 20261224_112719).
                                       # One without (a white board) is told from the floor by its brightness
    surface_patch_frac: float = 0.25   # bottom part of the view used to measure the road color (large enough that
                                       # stripes under the car, like the start line, are not taken for the road)

    # --- tracking (fractions of the road width W) ---
    row_step_px: int = 4
    edge_window_frac: float = 0.15
    edge_min_len_frac: float = 0.5    # an edge line reaches at least this far forward...
    edge_min_span_frac: float = 1.0   # ...or is at least this long in any direction
    center_band_frac: float = 0.15
    startup_band_frac_of_bev: float = 0.25
    startup_width_frac_of_bev: float = 0.4

    # --- dashes (fractions of the road width W) ---
    dash_min_len_frac: float = 0.05
    dash_max_len_frac: float = 0.8
    dash_max_thick_frac: float = 0.15
    dash_min_aspect: float = 2.0
    dash_max_angle_deg: float = 35.0
    line_ref_brightness: float = 0.0  # the road brightness (B+G+R) the line thresholds are for; a darker road
                                      # lowers them in step (lines.brightness_scale; 0 = off; the hallway, #50)
    dash_any_angle_from_cm: float = 0.0   # the path: a dash this far ahead or more may lie in any direction (0 =
                                          # never): the road may turn within the view (a right corner ahead, #50)
    dash_gap_check: bool = False      # dashes have gaps: a blob with another blob of at least
    dash_gap_cm: float = 1.5          # dash_gap_piece_cm within dash_gap_cm of it is a piece of a
    dash_gap_piece_cm: float = 0.75   # solid line the camera sees broken (a curve, a far edge)
    dash_chain: bool = False          # a blob too far from the road's direction is still a dash when it
    dash_chain_cm: float = 12.0       # continues a dash: centers at most dash_chain_cm apart, end to end,
    dash_chain_angle_deg: float = 45.0  # and turned at most dash_chain_angle_deg from it (sharp turns)
    one_edge_dash_side: bool = False  # one edge line in view and dashes half a road beyond it (in at least
    one_edge_flip_rows: int = 3       # one_edge_flip_rows rows, more than on the near side): the road is
                                      # beyond the line (the car crossed it, deep in a tight turn)
    corner: bool = False              # sharp 90 degree corners: find the line across the road ahead and
    corner_max_cm: float = 40.0       # the side the road goes on (rays up to this far ahead)...
    corner_max_angle_deg: float = 35.0  # ...a line at most this far from across the road...
    corner_side_toward_deg: float = 10.0  # (no road goes on where the line comes toward the car more than this,
                                          # unless only there and the road's own edge closes the other side)
    corner_turn_cm: float = 14.0      # ...and at this distance (from the lens) turn at full lock to that side
    corner_side_keep_s: float = 2.0   # a side seen this recently still counts (up close a slanted line seems to go both ways)
    corner_side_votes: bool = False   # the side most of those frames saw, not the last one's (#50)
    corner_side_max_cm: float = 0.0   # a line across farther than this names no side (0 = any): in 7 real drives
                                      # lines past 26 cm, often the floor behind the mat, were wrong in 5 of 15
                                      # frames, nearer ones in 12 of 409 (2026-12-23, #50)
    corner_side_from_far: bool = False   # a line across with no side: the side the far point lay on (at least
                                         # far_bend_full_cm) within corner_side_keep_s; run 190012 (#50). With
                                         # corner_side_votes: in most of its frames, not in the last one
    turn_dashes_any_angle: bool = False  # with along_path: in a corner turn or the turn memory, the path takes
                                      # dashes in any direction (simple/points.find_points turning, #50)
    path_after_corner_s: float = 0.0  # with along_path: this long after a corner turn, one edge (or none) in
                                      # view, the path steers as in the turn: run 162323 (0 = off, #50)
    path_seeds_lane: bool = False     # ...and when it does, the lane's next search starts from the path's
                                      # center: the lane kept its wrong side past those seconds (run 193052)
    corner_exit_hold_s: float = 0.0   # out of a corner turn on its outer side, stay there this long (0 = off;
                                      # needs far_point): the right U-turn comes 30 cm after a right corner (#50)
    uturn_exit_hold: bool = True      # on/off: ...out of a U-turn too. The circle of a U-turn is as wide as the two
                                      # roads (24 cm), so the car comes out over the outer line, and the hold kept
                                      # its wheels there for 2 s more (the real mat's second U-turn)
    corner_speed: float = 30.0        # speed % meanwhile
    turn_fast_speed: float = 0.0      # ...with turn_by_angle, speed % in the turn's first part, also above speed_max
                                      # (0 = off): the full-lock circle is as wide at 8 and 10 % as at 6 %
                                      # (2026-12-15), and the car was at full lock for 58 s of a 98 s lap (2026-12-23)
    turn_fast_to_deg: float = 35.0    # ...until the car has turned this much: the motor follows a lower speed 0.5 s
                                      # later, and slows down for about 0.4 s more
    uturn_fast_to_deg: float = 125.0  # ...in a U-turn
    turn_leave_speed: float = 0.0     # ...and speed % in the last part of a turn, so that the car is fast again when it is over
                                      # (0 = off). The motor answers after 0.24 s and then slowly: the car came out of its right
                                      # turns at 13-17 cm/s, half as fast as the road after them allows (simulated, step 14).
                                      # There the wider circle of a faster car (12.6 cm at 15-17 cm/s, 11.3 at 3-9) costs
                                      # little room: over the last 30 degrees 1 cm more radius is 0.13 cm to the side
    turn_leave_deg: float = 45.0      # ...from this angle of the turn on (up to turn_fast_to_deg, uturn_fast_to_deg)
    uturn_leave_deg: float = 105.0    # ...in a U-turn
    turn_again_speed: float = 0.0     # speed % at full lock in a turn that follows a turn to the same side at once (AT_ONCE_CM),
                                      # instead of turn_fast_speed and turn_leave_speed (0 = these). On the pink mat that is the
                                      # second left one, and the U-turn behind it leaves no room for errors. Taped flat to the
                                      # floor (2026-12-27), without the bulge that had slowed the car there, the mat let it drive
                                      # that turn at 25-29 cm/s: the island was seen in half the laps only, the car came into the
                                      # U-turn 3 cm too far to either side, and left the road there in every lap (run 20261227_122811)
    uturn_after_turn_speed: float = 0.0   # ...and in a U-turn that follows a turn the other way at once (0 = off).
                                      # The pink mat's second one leaves the car 1.3 cm on either side with the circle that it
                                      # drives at 15 cm/s (12.0 cm), and 0.8 with the one at 24 (12.6)
    corner_slow_cm: float = 30.0      # a line across this near (any side, or none yet; up to corner_side_keep_s ago): no faster than corner_speed
    corner_slow_ends: bool = False    # on/off: ...and a corner that was turned is no longer ahead. Without it the car
                                      # went on at corner_speed for 1.0-1.5 s after both right corners of a lap, on a
                                      # free road (run 20261225_134705)
    corner_done_deg: float = 25.0     # the turn ends on a lane within this of straight ahead, no line across,
    corner_end_deg: float = 0.0       # ...and earlier for a car that turns fast (needs steer_ahead_s; 0 = off): within
                                      # this once the car has answered. At the real mat's corners it turns 45 deg/s at
                                      # 9 cm/s and 65 at 13, so by its answer 14 or 21 deg more (the placed drives of
                                      # 2026-12-25). With this the turn's end needs no slowing down for either
                                      # (turn_fast_to_deg, uturn_fast_to_deg): slowed for it, the car crept out of its
                                      # turns at 4-6 cm/s, 2.4 s of a 21 s lap: under 9 % the motor hardly moves it at full lock
    corner_done_past_deg: float = 0.0 # ...or, on a lane sure enough and past corner_done_out_deg (a U-turn:
                                      # uturn_done_one_edge_deg), turned up to this far the other way (0 = off): the
                                      # car has turned enough, or the road ahead already bends back. Without it a
                                      # left lock just before a right U-turn (the real mat's L90, simulated
                                      # 2026-12-24) ran on to its 150 deg cap: the lane read 19-28 deg to the right
    corner_other_way_deg: float = 0.0 # ...or, on one edge too and past OTHER_WAY_MIN_DEG (not a U-turn), where the road
                                      # ahead goes at least this far to the other side for corner_done_frames frames (0
                                      # = off): an S-bend. Its second half begins before the car sees the lane that the
                                      # other rules want, and the lock of a left bend of 50-70 deg ran on to its 150 deg
                                      # cap, off the road (made-up boards board:1, 3 and 5, simulated 2026-12-26)
    corner_on_to_uturn: bool = False  # on/off: a turn with an island's tip ahead on the other side (a U-turn the other
                                      # way follows) goes on until the U-turn's circle fits around the island
                                      # (driver/turn_plan.UturnApproach), not until corner_done_deg short of straight.
                                      # The real mat's second U-turn needs the car 3 cm out of the road's middle
                                      # (+-1.3 cm: its circle fills both roads); the phone's videos of 2026-12-22/23
                                      # show it 0-1 cm out of it
    uturn_center_cm: float = 0.0      # ...with the circle's center this far to the car's side of the island's axis
                                      # (cm). In eight filmed laps (2026-12-24/25) the driver took the car to be 1.2 cm
                                      # farther from the axis than it was (0.4-2.2), and it came out of the real mat's
                                      # second U-turn 1-3.5 cm over the outer line, with 2-5 cm to spare at the island
    uturn_past_deg: float = 12.0      # ...but the turn goes on past straight ahead by this much at most: over the 5 cm
                                      # that are left it moves the car 1-2 cm
    uturn_fits_at_once: bool = False  # on/off: ...in the first frame that says so, not in the last of corner_done_frames in a row, once
                                      # the island's place is known from so many frames. The real car's pictures come 32 to
                                      # 110 ms apart, and at 100 deg/s the third one came 6 and 18 deg later (run
                                      # 20261227_122811, 27.3 and 40.0 s): into the U-turn with the nose 15 and 32 deg past the
                                      # road, over its outer line by 1.7 and 5.8 cm
    uturn_wait_deg: float = 0.0       # ...and until so many degrees it goes on once the island was seen but its place
                                      # is not known yet (0 = the lane's word ends it). In run 20261225_121916 that word
                                      # came after 70 and 74 deg, the turn ended 11-21 deg short, and the car went 1.1-1.5
                                      # cm over the outer line; in the lap that ended by the place, after 98 deg, it did not
    uturn_wait_then_deg: float = 0.0  # ...or, with steer_ahead_s, until it will have turned this much when its wheels answer (0 =
                                      # by the angle turned so far). The 85 deg were found at 45 deg/s; at 90 (run
                                      # 20261227_122811) the car turned 25 to 30 more
    lap_memory: bool = False          # on/off: ...and also when no island is seen in this turn, but a U-turn the other way followed it
                                      # at once the last time it came (turn_plan.LapMemory); and that turn is one again. In run
                                      # 20261227_122811 the island was in view in two laps of four; in the others the lock ended
                                      # as a plain corner's, after 60 deg, and the car came into the U-turn with its nose 10-20 deg
                                      # toward the island, and drove it as a corner: at 15.8 % from 45 deg on, and 147 deg long.
                                      # Without the island the turn goes on as far as the last time the island's place ended it,
                                      # instead of uturn_wait_then_deg: simulated, 100-111 deg left room in the U-turn, 87-98 did not
    corner_done_cm: float = 4.0       # its steering point at most this far to the side,
    corner_done_out_cm: float = 0.0   # ...or up to this far to the turn's outer side (the car ended on the inner side; 0 = corner_done_cm)
    corner_done_out_s: float = 0.0    # ...but to the outer side only after this long in the turn (earlier the car cannot have turned enough)
    corner_done_frames: int = 3       # that many frames in a row,
    corner_min_s: float = 1.0         # held at least this long...
    corner_min_deg: float = 0.0       # ...or, with turn_by_angle, until the car has turned this much (0 = off): at
                                      # 15 cm/s the real mat's right corners take 0.96-1.3 s, and are told to end before
    corner_max_s: float = 8.0         # ...and at most this long (the real car is slow)
    corner_stuck_deg_s: float = 0.0   # ...unless the turn is measured (turn_by_angle) and faster than this on average (0
                                      # = off): then its angle ends it. One throttle turns the car at 14-24 deg/s on the
                                      # mats and at 8-10 on a white board, where 15 s ended both of a drive's long turns
                                      # before their end (after 144 and 132 deg of 175, run 20261224_145116)
    corner_line_frames: int = 1       # a lock by the line across needs one in so many of the last 4 frames: on a
                                      # straight, both edges in view, a single frame showed one 6.8 cm ahead, to the
                                      # left (the white board, run 20261224_145116, 109.4 s)
    corner_rest_s: float = 2.0        # no new corner turn this soon after one (it sees its own corner's lines)
    corner_rest_same_side: bool = False  # ...only to the same side (a corner the other way is a new one)
    corner_turn_left_cm: float = 0.0  # a left corner turns at this distance instead (its full lock is wider; 0 = corner_turn_cm)
    corner_turn_at_cm_s: float = 0.0  # both distances are for this speed: a faster car's lock begins as much earlier
                                      # as it drives until its wheels answer (0 = at the same distance at any speed).
                                      # They were found at 8-14 cm/s. Simulated at 25 (the car as measured in the night
                                      # of 2026-12-25) it came out of the pink mat's right corners at the outer line,
                                      # with 0.7 cm of room (over it by up to 2.2) and 6-8 cm on the inner side
    uturn_turn_cm: float = 0.0        # a U-turn (uturn_cue: its island's tip seen ahead) locks this near instead: from
                                      # corner_turn_cm on, the car drives the rest by its own motion (0 = as any corner).
                                      # At 17 cm the circle's inner side ran over the island's line: the real car's
                                      # middle passed 1.5 cm from its tip and 11 cm from the outer line (phone video
                                      # of the three clean laps, 2026-12-23)
    uturn_turn_at_cm_s: float = 0.0   # ...as measured at this speed: a faster car drives on farther before it answers
                                      # (turn_plan.STEER_LAG_S), so its lock begins as much earlier (0 = at any speed
                                      # alike). Those laps came in at 8-10 cm/s; at 13-16 (20261225_010432) the lock
                                      # took hold 1-1.5 cm deeper in the U-turn
    uturn_turn_by_nose: bool = False  # on/off: ...and right after a turn the other way (corner_on_to_uturn), as much
                                      # earlier as the nose then points past the road's direction, away from the
                                      # island: 15 deg take the circle 3 cm deeper into the U-turn. The real mat's
                                      # second one began at +10 to -5 deg (2026-12-25), and leaves 1 cm to spare
    path_lock: bool = False           # on/off: with along_path, a left corner's full lock also begins where the path
                                      # says it ends path_lock_left_cm beside the road's center (driver/turn_plan.py):
                                      # the line across alone was read late in 8 of 32 real left locks. Not a right
                                      # corner's: there the path lies up to 3 cm too far (see path_wait)
    path_lock_left_cm: float = -1.0   # ...+ = the corner's outer side. The clean laps' first left corners (2026-12-23)
                                      # began their lock at -1.4 to -3.0 cm, the second ones at 0.0 to 0.3. The real
                                      # car's file has -2.5: after the second one comes the right U-turn, which needs
                                      # the car on that side (+-1.3 cm), and an error to this side is harmless
    path_lock_again: bool = False     # on/off: ...and right after another left turn three frames of it will do, and it may
                                      # be late, where a line across shows that corner too (turn_plan.LINE_SIGHTINGS). Run
                                      # 20261225_123822: the path was believed 0.2 cm too late, so the lock waited for the
                                      # line until corner_rest_s was over, 0.4 s or 5 cm; the car came 5 cm too near the
                                      # U-turn's island, and out of the U-turn 2.8 cm over the line
    path_again_frames: int = 0        # ...and without that line so many frames of the path that agree will do for the
                                      # second of two left corners (0 = as for any other left corner,
                                      # turn_plan.SIGHTINGS). With the line and without it, one frame after them may be
                                      # missing or odd. Run 20261225_134705, first lap: four frames agreed, then one was
                                      # odd and the path out of sight for 0.4 s. The lock began 4 cm late, and the car
                                      # came out of the U-turn after it 5 cm over the line. (Four wrong frames in a row
                                      # still begin it too early, in one of 26 recorded corners: path_open_cm is for that)
    path_again_by_yaw: bool = False   # on/off: ...and from frame to frame the place where the second lock would end moves with
                                      # the car's turning too (the camera's yaw), not with its way alone. For 0.2 s after the
                                      # first lock the car still turns left, 3 deg a frame, and each takes that place 0.8 cm
                                      # back: over 146 frames of seven drives (2026-12-25 to 27) it was 0.5 cm a frame off by
                                      # the way alone, 0.0 with the yaw. The frames seemed to disagree, were begun anew, and
                                      # in two of six laps of run 20261227_001657 the second lock came 0.10 and 0.17 s late:
                                      # out of the U-turn after it, 0.0 and 0.2 cm from the line (the others 1.1-1.9). Not for
                                      # a first left lock: its place was tuned without this, and in the simulator it began
                                      # 0.6 cm too early with it
    path_open_cm: float = 0.0         # with turn_by_angle: a left lock that would end farther in than this, by the path as
                                      # the turn's first part shows it, goes straight on once for what is missing, if
                                      # that is turn_plan.OPEN_LEAST_CM (1.5) or more: with -3 from -4.5 on
                                      # (Controller._opened; 0 = never). Run 20261225_132323, third lap: the wheels had
                                      # not come back from the first left corner, the second one's circle was tight, and
                                      # the car left the road before the U-turn. 11 to 16 deg into the turn the path said
                                      # -6 to -10 cm; in the other eight laps of three filmed drives it said +2 to -5.
                                      # At -3 the car comes to that U-turn 1.4 cm inside its outer line: each cm that
                                      # the path says farther in was 1.15 cm on the film (the simulated car comes 1 cm
                                      # less far in, so -2.5 brought it over the line after the U-turn). In a left bend
                                      # of about 170 deg whose island was not seen it is wrong: 2-3 cm farther out on the
                                      # bend's second half (simulated on real_board2, 1 of 32 times)
    path_rest_s: float = 0.0          # ...and it may begin this soon after the last turn (0 = corner_rest_s, a rest from
                                      # the lines of the corner just turned, which are no such path). At 16 cm/s 0.6 s are
                                      # 7-10 cm: in twelve filmed laps of 2026-12-24/25 the second left lock began right
                                      # after the rest, up to 4 cm late, and the car came 3-5 cm too near the U-turn's island
    path_wait: bool = False           # on/off: with path_lock, a corner whose line across is near enough still waits
                                      # until the path, moved onto the road's middle, says that the lock ends
                                      # path_wait_cm beside it. How far the line is says little where the outer line
                                      # is rounded and the road narrow: on a white board the car locked at 17 cm as on
                                      # the mats and came out 8.1 and 7.5 cm to the inner side, over the line (runs
                                      # 20261224_145116 and _144307; predicted -8.9 and -9.2). On the pink mats the
                                      # same locks came out at -1.2 to -4.6, predicted -3.0 to -3.8 (nine right
                                      # corners of the same afternoon). The path also says right where the line's
                                      # ends read left
    path_wait_cm: float = -2.5        # ...+ = the corner's outer side
    path_wait_line_cm: float = 12.0   # ...and with the line this near the lock begins whatever the path says
    corner_out_right_cm: float = 0.0  # a right corner's line across within corner_out_from_cm: aim this far to the
    corner_out_from_cm: float = 25.0  # ...road's left (outer) side, so the right full lock has room (a U-turn)
    corner_pre_right_wheel: float = 50.0  # ...and steer at most this far (wheel units) toward it: the full lock turns
    corner_out_right_wheel: float = 50.0  # ...and at most this far away from it (a gentle move out, not a swerve)
    corner_done_confidence: int = 1   # a corner turn ends only on a lane at least this sure (1 one edge, 2 dashes, 3 both)
    corner_done_first_sure: bool = False  # on/off: ...in the first of the corner_done_frames or just before them; the
                                      # others may show one edge of that road. In a fast car the inner line leaves the
                                      # view as the road comes straight ahead: simulated on real_board, both lines were
                                      # seen in one frame, or last when the road was 0.4 deg too far to the side; the
                                      # lock waited for 150 deg and the car left the board by 8 cm (2026-12-25)
    corner_done_one_edge_s: float = 0.0  # ...but on one edge after this long in the turn (0 = never): a long
                                      # turn has turned enough, and one edge straight ahead is the road after it
    corner_done_line_cm: float = 0.0  # a line across farther than this does not hold a corner turn (the next corner; 0 = any)
    turn_by_angle: bool = False       # on/off: the corner turn's gates count the angle the car has turned (the
                                      # camera's own yaw, driver/yaw.py; the commands' yaw in a frame it misses)
                                      # instead of seconds: at the same throttle byte the U-turns took 7-12 s
                                      # (2026-12-22), and each speed needed the timers tuned again
    corner_done_one_edge_deg: float = 60.0   # ...corner_done_one_edge_s as an angle (0 = never): in 10
                                             # runs (2026-12-22/23) a normal corner's false one-edge
                                             # views ended by 45-48 deg, its real one-edge ends began at 54
    corner_done_one_edge_right_deg: float = 0.0  # ...a right corner's (0 = corner_done_one_edge_deg): on the
                                             # real mat the right corners (R81, R72) always ended on both
                                             # edges, while a right U-turn whose island tip was missed showed
                                             # false one-edge views at 62-90 deg
    corner_done_clear_s: float = 0.0         # ...unless the road was in view for this long with no line across it (0 =
                                             # off): then as a left one. In those U-turns the outer line lay across the road all
                                             # along; of the 88 right turns of 18 drives (2026-12-22 to 24) this ends
                                             # five, each with both edges of the next road in view within 0.5 s. On
                                             # a wide bend (a white board, 2026-12-24) one edge is all there is
    corner_done_clear_cm: float = 0.0        # ...no line nearer than this (0 = no line at all). Simulated on real_board, the
                                             # camera turned by 1.2 deg and more from where the driver took it to look: one
                                             # edge in view, the next bend's line 30-38 cm ahead, and the lock went on to 150 deg,
                                             # off the road, 9 times in 43 laps. With 25 cm never, and none of the 658 locks of
                                             # 70 recordings (2026-12-22 to 25) changes
    uturn_done_one_edge_deg: float = 150.0   # ...uturn_done_one_edge_s (0 = as any turn): a U-turn's false
                                             # one-edge views reached 110-112 deg (single frames 144-146),
                                             # its real end showed from 153-159 deg
    uturn_done_one_edge_then_deg: float = 0.0  # ...or, with steer_ahead_s, once the car will have turned this much when its
                                             # wheels answer (0 = off): the limit above is from 25-45 deg/s, where 5-15
                                             # deg were still to come. At 130 deg/s it is 40, the real end shows on one
                                             # edge from 140 deg on, and step 15 waited for 150 once: 17 deg past the road
                                             # instead of 3-11 before it, and 2 cm over the line (run 20261227_001657).
                                             # With 180 that lock ends 0.12 s sooner, and none of 54 others changes
    corner_done_out_deg: float = 65.0        # ...corner_done_out_s (a U-turn: not before uturn_done_one_edge_deg)
    uturn_done_inner: bool = False           # on/off: a U-turn ends on one edge only with its steering point
                                             # on the inner side (0..corner_done_cm). Run 161323, 23.4 s: at
                                             # 155 deg one edge read on the wrong side put the road 3.1 cm
                                             # outward; held, the turn ended on both edges at 187 deg as the
                                             # real run did. Good ends: 0.6-3.5 cm inward (6 U-turns)
    corner_max_deg: float = 150.0            # a corner turn ends past this angle (0 = no cap; corner_max_s
                                             # still holds): a corner is ~90 deg, past 150 the lock heads back
    uturn_max_deg: float = 195.0             # ...a U-turn past this one (0 = corner_max_deg): 173-176 deg;
                                             # 232852's second one needed ~30 deg more than its 165-170
    yaw_missing_max: float = 0.3      # a turn whose frames the commands' yaw filled more often than this
                                      # (no camera yaw, no camera rate) is judged by the seconds again
    yaw_deg_px: float = 0.2           # the camera's yaw: its band's degrees a pixel (350 x 100 at 0.2)
    yaw_min_response: float = 0.2     # a frame's yaw counts when its phase-correlation peak reaches this
                                      # (driver/yaw.py: unrelated views peak at 0.20 at the 99.9th percentile)
    yaw_zero_match: float = 0.0       # ...and at full lock, "it hardly turns" counts only with a match this good (0 = with any): the
                                      # level edges of a plain wall look the same wherever the car looks. In 19 drives of 2026-12-26/27
                                      # a car that stood in its lock matched at 0.82 to 1.0, and one that turned at 90 deg/s before a
                                      # wall at 0.20 to 0.42, up to 51 frames a drive (run 20261227_171223: 111 deg for a right corner)
    yaw_max_deg_s: float = 250.0      # ...and it turns no faster than this over the frame's time (at least
                                      # one camera frame, 1/30 s): real full locks reach 175 deg/s in reverse
    yaw_max_gap_s: float = 2.0        # ...and it came at most this long after the last frame: past 2 s
                                      # Auto ends (LONG_OUTAGE_S); across 0.5-2.0 s spans of 161323's
                                      # first U-turn the band read within 0.68 deg, misreads peaked <= 0.07
    speed_max: float = 100.0          # top speed %, in any case

    # --- checks and smoothing ---
    sanity_max_frac: float = 0.2
    center_max_step_frac: float = 0.15 # a sideways jump of the center line this big ends it
    march_min_tilt: float = 0.5       # follow the road along its direction once |dx/drow| is this...
    march_max_cm: float = 20.0        # ...for at most this far
    pair_max_slope_diff: float = 0.25  # two edges whose directions (dx/drow) differ more are not one road
    min_road_width_cm: float = 6.0     # two lines closer than this are not the sides of a road (they are
                                       # pieces of a marking, like the start line's squares)
    pair_min_width_frac: float = 0.75  # once the road width is known, two lines closer than this part
                                       # of it are not the road's sides: a row never cuts a road
                                       # narrower than it is (start-line squares, crossing stripes)
    pair_keep_frac: float = 0.0        # ...but the one within this part of the width of where the last frame's road has
                                       # that side stays (0 = neither does). On a white board drawn by hand the gaps
                                       # between the dashes nearly closed, and for one frame they were one line, 7 cm
                                       # from the road's left one: with both dropped the road was lost, and found again
                                       # beside the board's border (simulated real_board, 2026-12-25)
    max_jump_frac: float = 0.25
    max_rejected_frames: int = 3       # after this many rejected jumps, believe the new lane
    width_smoothing: float = 0.2
    width_max_change_frac: float = 0.4  # a width this far off the running value is ignored...
    width_reset_frames: int = 10       # ...unless it keeps coming back this many frames in a row
    curve_smoothing: float = 0.5
    poly_degree: int = 2
    poly_line_span_cm: float = 0.0    # center points spanning less than this: a straight line (0 = off)
    dash_first_rows: int = 0          # this many rows with the dashes and one edge: rows with only that edge use the dashes' distance from it, not half the road (0 = off)
                                      # (and with both edges and the dashes between them: the center goes through the dashes)
    min_center_points: int = 5

    # --- steering (cm) ---
    steer_lookahead_cm: float = 9.0
    steer_fixed: bool = False         # the steering point always at its distance: a line that ends nearer
                                      # goes on straight in its own direction (off: the line's far end)
    steer_lookahead_per_speed_s: float = 0.0  # the steering point moves this many cm farther per cm/s of
                                      # speed (a fixed point close ahead over-corrects at speed); 0 = off
    steer_lookahead_max_cm: float = 25.0  # ...up to this far
    steer_ahead_s: float = 0.0        # the wheel is chosen for where the car will be when it answers: this long after
                                      # the picture (turn_plan.STEER_LAG_S: 0.25), moved by the commands it already
                                      # has; the steering point moves as much farther (0 = off). With the point
                                      # 12.9 cm ahead of the rear axle, pure pursuit weaves once the car drives
                                      # 6.7 cm in that time, and 15 cm/s are 3.8 cm: simulated on real_mat2, it
                                      # steered into a bend for 0.8 s and came into the next corner 45 deg askew
    near_window_cm: float = 18.0      # the lane counts as found only with center points this near (both edges of a 32 cm road show from ~15 cm)
    speed_lookahead_cm: float = 30.0
    wheelbase_cm: float = car_specs.WHEELBASE_CM
    camera_to_rear_axle_cm: float = car_specs.CAMERA_TO_REAR_AXLE_CM
    max_steer_deg: float = car_specs.MAX_STEER_DEG        # full lock to the right
    max_steer_left_deg: float = car_specs.MAX_STEER_LEFT_DEG  # ... to the left (the car turns wider)
    turn_slowdown: bool = True        # the car is slower in a turn, as measured (car_specs.turn_speed_cm_s):
                                      # for how far and how much it turned under its commands (the path's memory, a push)
    on_mat: bool = False              # on/off: ...by the speeds measured on the printed mat, about 3/4 of the ones on
                                      # floor tiles (car_specs.MAT_SPEED_SHARE); off: the tiles'
    memory_camera_yaw: bool = False   # on/off: with turn_by_angle, the path's memory (and the tip's) turns by the
                                      # camera's own yaw where it has one, and at full lock moves along the car's
                                      # circle as far as that yaw says; off: by the commands' alone, which start
                                      # 0.25 s before the car does and read a full lock 0.4-1.3x (driver/yaw.py)
    steer_gain: float = 1.0
    speed_hold: bool = False          # on/off: the car's speed is measured by its camera (driver/speed.py): the way
                                      # it drove is counted by it, and the throttle follows, so that the car is as
                                      # fast as the speeds below mean on an average day (car_specs' table for the
                                      # mat, with on_mat), whatever the battery gives
    speed_hold_gain: float = 0.0      # ...and % more throttle for each cm/s that the car will be too slow, or less when
                                      # too fast (SpeedHold._push; 0 = the battery alone, which is learned over seconds).
                                      # Run 20261225_134705: 8.4 % drove the long straight at 17 cm/s, and between the two
                                      # left corners at 3 to 9 (filmed from above)
    speed_hold_climb: float = 0.0     # ...and at most so much more throttle (%) where the ground takes it at once, as a
                                      # bulge in the mat does (SpeedHold._climb; 0 = off): the battery is not blamed for it

    # --- speed (%) ---
    # [curvature in 1/cm, speed %] pairs; straight = 0 curvature, hairpin ~ 0.12
    speed_table: List[List[float]] = field(
        default_factory=lambda: [[0.0, 70.0], [0.04, 45.0], [0.12, 20.0]]
    )
    cap_dashes: float = 25.0
    # steady dashes: while the dashed line stays steady the dashes cap rises step by step
    steady_dashes: bool = False       # on/off
    steady_shift_frac: float = 0.1    # a steady frame: the steering point moved sideways at most this part
                                      # of the road width since the previous frame...
    steady_heading_deg: float = 5.0   # ...and the lane's heading changed at most this much
    steady_min_frames: int = 5        # steady frames in a row before the cap starts to rise
    cap_dashes_rise: float = 2.0      # speed % added to the cap per steady frame after that...
    cap_dashes_top: float = 70.0      # ...up to this
    cap_one_edge: float = 15.0
    lost_speed: float = 20.0
    speed_rise_per_frame: float = 3.0
    straight_speed: float = 0.0       # speed % on a long straight, both edges or the dashes in view (0 = off: speed_max there too)...
    straight_from_cm: float = 40.0    # ...while the path along the road is seen going straight on to this far ahead of the
                                      # camera (turn_plan.runs_straight). The line across comes into view only 23-30 cm ahead,
                                      # 0.06-0.34 s before the lock: too late to slow down from more. On the pink mat's long
                                      # straight (57 cm between the locks) the path shows 40 cm from 55 cm before the lock
                                      # until 22 cm before it; on the short pieces only right after a turn, where it does not
                                      # count yet (controller.STRAIGHT_REST_S, STRAIGHT_UTURN_CM; runs 20261227_122811 to _123336)
    straight_rise_per_frame: float = 2.0  # ...and there it rises by this much a frame
    lap_road: bool = False            # on/off: ...and only where the last lap tells how long this road is (turn_plan.LapMemory)...
    lap_brake_cm: float = 20.0        # ...until so far before its end: from there on corner_speed
    memory_timeout_s: float = 0.5
    recover_frames: int = 3

    # --- backing up: lost for longer than memory_timeout_s, replay the last commands backward ---
    rewind_s: float = 2.0             # seconds of commands kept to replay
    rewind_speed: float = 25.0        # % reverse speed while backing up (the car allows up to 30)
    rewind_max_s: float = 1.0         # the replay lasts at most this long, then "back" starts

    # --- a push: the lane turns more than our own commands explain ---
    jolt_deg: float = 35.0            # an unexplained turn this big (deg) within jolt_window_s is a push
    jolt_window_s: float = 0.3
    jolt_after_corner_s: float = 0.0  # no push check this long after a corner turn: the road after it comes in
                                      # at a new angle and one edge jumps between lines (run 202324; 0 = off, #50)
    back_s: float = 1.0               # after the rewind: back up turning away from the road, this long
    search_speed: float = 15.0        # then drive forward turning toward the road (% speed)...
    search_s: float = 2.5             # ...for at most this long, then stop and wait
    # (memory_timeout_s + rewind_max_s + back_s + search_s <= 5: the race calls a car stuck after 5 s off the road)

    # --- the far point: a point far along the center line (the blue dot) and, with the switch,
    # the outside line taken early when it shows a turn (#50) ---
    far_point_cm: float = 30.0        # this far along the center line (cm); about where the real mat's
                                      # turns first show at the classic speeds (2026-12-22 recordings)
    far_dir_cm: float = 8.0           # the line's near direction: the chord to this far along it
    far_min_gap_cm: float = 5.0       # no far point unless the line goes on at least this far past the
                                      # steering point (else both are the line's end: nothing more to see)
    far_point: bool = False           # on/off: move to the outside of the road while a turn is ahead
    wide_margin_cm: float = 1.0       # ...as far as leaves this between the car's side and the edge line's inner side,
    uturn_margin_cm: float = 0.0      # ...and this before a U-turn (0 = wide_margin_cm): every cm nearer to the outer line
                                      # there is a cm of room at its other end. With 1.5 the car came to the pink mat's first
                                      # one at 92.8-94.1 cm across it and out of it with 1.9-2.3 cm to spare, with 2.5 at
                                      # 91.0-92.5 and with -0.2 to 1.1 (three filmed drives of 2026-12-25)
    wide_step_cm: float = 0.5         # moving out by at most this per frame...
    wide_return_cm: float = 0.3       # ...and back by at most this per frame
    along_path: bool = False          # on/off: the path walked along the road (driver/simple/perception.py)
                                      # gives the far point, and in a corner turn the lane (a road across the view)
    path_max_turn_deg: float = 180.0  # ...walked no farther than this much turning in all: on run 142131 it
                                      # curled back 215 degrees against the car's turn (a hairpin is 180)
    uturn_cue: bool = False           # on/off (with along_path): an island's tip ahead, a line that turns back,
                                      # is a U-turn to its side, held until the turn (#50: the far point and
                                      # the line across both failed before the real mat's second right U-turn)
    uturn_tip_seen_cm: float = 0.0    # a lock to the right is a U-turn's once its tip was in view for so many cm of driving
                                      # (0 = any tip does; more than turn_plan.TIP_SEEN_CM, 2, changes nothing: that much
                                      # is believed for uturn_keep_s in any case). Of 277 right locks (2026-12-24/25) one
                                      # false tip was there when the lock began, seen for 1.0 cm: at a corner of the first
                                      # white board, and the car turned 190 deg and left the road (run 20261225_130138,
                                      # 82.3 s). The islands were in view for 1.8 cm at least, at 10 % and more for 4.3
    uturn_keep_s: float = 0.0         # a corner turn is a U-turn also when the tip was last held up to this long before
                                      # it (0 = only at its start): in 3 of 12 U-turns the tip's memory let go of it
                                      # 0.30-0.43 s before the full lock, the car past it. Held, not seen: the
                                      # camera's own last sight of it was 2.1-3.7 s before (2026-12-23, #50)
    uturn_done_one_edge_s: float = 0.0  # a corner turn begun with an island's tip of its side ahead (a U-turn)
                                      # ends on one edge only after this long (0 = as any turn, by
                                      # corner_done_one_edge_s). Runs 221846/221944 (2026-12-22): the second
                                      # right U-turn's lock ended on one edge at 5 s, ~90 deg round (phone);
                                      # it turns ~16 deg/s, so its 173 deg take 10-11 s
    uturn_out_wheel: float = 0.0      # moving out toward a U-turn's outer side (a tip held), the wheel may pull
                                      # this far from straight and from the road's own wheel (0 = far_out_wheel).
                                      # Run 231518 (2026-12-22): out of the second left corner far_out_wheel held
                                      # it at 20-35, the car got 1.7 of 3.4 cm out in 1.4 s, and the U-turn
                                      # (~13.5 cm radius on the mat, phone) ended on the outer line
    far_bend_min_cm: float = 2.0      # the far point this far to a side is a turn ahead (a little shift)...
    far_bend_full_cm: float = 6.0     # ...and this far is the full shift (a line across is always full)
    far_out_wheel: float = 15.0       # while moving out, the wheel stays this close to straight on the outer
                                      # side: a gentle move, not a swerve (as corner_out_right_wheel)

    # --- turn memory: a hairpin whose exit is out of view ---
    turn_commit_wheel: float = 15.0   # a turn is "tight" when |wheel - 50| is at least this (radius ~25 cm)
    turn_commit_drop: float = 12.0    # a sudden change of the wanted wheel by more than this starts it
    turn_commit_s: float = 0.8        # longest time it lasts
    turn_commit_ramp: float = 1.5     # wheel units per frame added toward full lock meanwhile
    turn_commit_speed: float = 20.0   # speed % cap meanwhile

    # --- cameras ---
    calibrations: Dict[str, Calibration] = field(
        default_factory=lambda: {
            "car": _estimated_calibration(horizon_row=car_specs.HORIZON_ROW, f_px=car_specs.FOCAL_PX),
            "dark_mat": _estimated_calibration(horizon_row=177.0),
            "white_board": _estimated_calibration(horizon_row=174.0),
        }
    )
    default_camera: str = "car"

    def calibration(self, name: Optional[str] = None) -> Calibration:
        """The named camera calibration (None = the default camera)."""
        key = self.default_camera if name is None else name
        if key not in self.calibrations:
            known = ", ".join(sorted(self.calibrations))
            raise KeyError(f"unknown camera {key!r}; known cameras: {known}")
        return self.calibrations[key]


# --- JSON ---------------------------------------------------------------------

def _is_number(value) -> bool:
    """A real, finite number (not a bool, not NaN, not infinity)."""
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


# values that must be > 0 (sizes, steps, distances, counts)
_POSITIVE = {
    "bev_px_per_cm", "bev_width_cm", "bev_length_cm", "row_step_px", "line_diff_threshold",
    "surface_patch_frac", "steer_lookahead_cm", "near_window_cm", "speed_lookahead_cm", "wheelbase_cm", "max_steer_deg",
    "max_steer_left_deg",
    "poly_degree", "min_center_points", "recover_frames", "edge_min_len_frac", "dash_max_len_frac",
    "dash_max_thick_frac", "startup_width_frac_of_bev", "turn_commit_drop", "turn_commit_s",
    "turn_commit_speed", "edge_min_span_frac", "center_max_step_frac", "march_max_cm", "pair_max_slope_diff",
    "min_road_width_cm", "rewind_s", "rewind_speed", "jolt_deg", "jolt_window_s", "search_speed",
    "rewind_max_s",
    "steady_shift_frac", "steady_heading_deg", "steady_min_frames", "cap_dashes_rise", "cap_dashes_top",
    "wide_step_cm", "wide_return_cm", "steer_lookahead_max_cm",
    "dash_gap_cm", "dash_gap_piece_cm", "dash_chain_cm", "dash_chain_angle_deg", "one_edge_flip_rows", "corner_max_cm", "corner_max_angle_deg", "corner_side_toward_deg", "corner_turn_cm", "corner_side_keep_s",
    "corner_speed", "corner_slow_cm", "corner_done_deg", "corner_done_cm", "corner_done_frames", "corner_min_s", "corner_max_s", "corner_rest_s", "speed_max",
    "corner_out_from_cm", "corner_done_confidence", "corner_line_frames", "path_wait_line_cm",
    "far_point_cm", "far_dir_cm", "far_bend_full_cm", "far_min_gap_cm", "path_max_turn_deg",
    "yaw_deg_px", "yaw_max_deg_s", "yaw_max_gap_s",
    "straight_from_cm", "straight_rise_per_frame",
}
# values that must be >= 0
_NON_NEGATIVE = {"corner_turn_at_cm_s", "turn_commit_wheel", "turn_commit_ramp", "march_min_tilt", "back_s", "search_s",
                 "wide_margin_cm", "uturn_margin_cm", "uturn_tip_seen_cm", "steer_lookahead_per_speed_s", "steer_ahead_s",
                 "line_far_threshold", "line_far_from_cm", "line_far_cm", "poly_line_span_cm", "dash_first_rows", "corner_done_out_cm", "corner_done_out_s",
                 "corner_turn_left_cm", "corner_out_right_cm", "corner_pre_right_wheel", "corner_done_line_cm",
                 "corner_out_right_wheel", "far_bend_min_cm", "far_out_wheel", "corner_done_one_edge_s",
                 "corner_exit_hold_s", "path_after_corner_s", "jolt_after_corner_s", "corner_done_past_deg", "corner_other_way_deg", "corner_end_deg", "corner_min_deg", "uturn_turn_cm", "uturn_turn_at_cm_s", "path_rest_s", "uturn_center_cm", "uturn_past_deg", "uturn_wait_deg", "uturn_wait_then_deg", "straight_speed",
                 "turn_fast_speed", "turn_fast_to_deg", "uturn_fast_to_deg", "turn_leave_speed", "turn_again_speed", "uturn_after_turn_speed", "turn_leave_deg", "uturn_leave_deg",
                 "corner_done_one_edge_deg", "uturn_done_one_edge_deg", "uturn_done_one_edge_then_deg", "corner_done_out_deg",
                 "corner_max_deg",
                 "uturn_max_deg", "yaw_min_response", "yaw_zero_match", "corner_done_one_edge_right_deg", "corner_done_clear_s", "corner_done_clear_cm", "yaw_missing_max",
                 "mend_gap_cm", "corner_side_max_cm", "uturn_keep_s", "corner_stuck_deg_s", "pair_keep_frac",
                 "speed_hold_gain", "speed_hold_climb", "path_again_frames"}


def _check(name: str, value, default):
    """Return `value` converted to the type of `default`, or raise ValueError."""
    if isinstance(default, bool):
        if not isinstance(value, bool):
            raise ValueError(f"{name} must be true/false, got {value!r}")
        return value
    if isinstance(default, float):
        if not _is_number(value):
            raise ValueError(f"{name} must be a finite number, got {value!r}")
        return float(value)
    if isinstance(default, int):
        if not (isinstance(value, int) and not isinstance(value, bool)):
            raise ValueError(f"{name} must be a whole number, got {value!r}")
        return value
    if isinstance(default, str):
        if not isinstance(value, str):
            raise ValueError(f"{name} must be text, got {value!r}")
        return value
    raise ValueError(f"{name}: unsupported type")


def _speed_table(value) -> List[List[float]]:
    """The speed_table of a parameters file, checked: [curvature in 1/cm, speed %] pairs, the curvatures rising."""
    ok = isinstance(value, list) and value and all(
        isinstance(p, list) and len(p) == 2 and all(_is_number(v) for v in p) for p in value
    )
    if not ok:
        raise ValueError(f"speed_table must be a list of [curvature, speed] pairs, got {value!r}")
    curvatures = [k for k, _ in value]
    if any(b <= a for a, b in zip(curvatures, curvatures[1:])):
        raise ValueError(f"speed_table must be sorted by curvature (smallest first), got {value!r}")
    return [[float(k), float(s)] for k, s in value]


def _calibrations(value) -> Dict[str, Calibration]:
    """The calibrations of a parameters file, checked: for each named camera the four corners of the A4 sheet in the
    frame, and how far ahead (cm) its near edge lies. A lens is not read here: it has its own file."""
    if not isinstance(value, dict):
        raise ValueError(f"calibrations must be an object of named cameras, got {value!r}")
    out = {}
    for cam, cal in value.items():
        where = f"calibrations.{cam}"
        if not isinstance(cal, dict) or set(cal) != {"image_points", "a4_near_cm"}:
            raise ValueError(f"{where} must have exactly image_points and a4_near_cm")
        pts = cal["image_points"]
        if not (isinstance(pts, list) and len(pts) == 4 and all(
            isinstance(p, list) and len(p) == 2 and all(_is_number(v) for v in p) for p in pts
        )):
            raise ValueError(f"{where}.image_points must be 4 [x, y] points")
        out[cam] = Calibration(
            [(float(x), float(y)) for x, y in pts],
            _check(f"{where}.a4_near_cm", cal["a4_near_cm"], 0.0),
        )
    return out


# What drives when no --params is given, on the real car (simulate.py --car) and in the simulator alike:
# a race there shows the driver that is on the car. Params() alone is the driver before the car was
# measured: its 70/45/20 % are 77/69/42 cm/s on the measured car, and in the simulator it left the
# white board in each of 4 races. This file drove the pink mat on 2026-12-26 in
# 15.6-16.2 s a lap and touched no line; step 13, an hour before, took 15.4-17.2 s there and was up to
# 0.8 cm over one. Step 15 is faster (13.2-14.6 s, 2026-12-27), but was up to 1.8 cm over a line in one of its
# five laps; it was corrected since, and not driven again. classic_circle.json takes 85-98 s.
CAR_PARAMS = Path(__file__).resolve().parents[1] / "params" / "classic_circle_step14.json"


def load_params(path: Optional[Union[str, Path]]) -> Params:
    """Load parameters from a JSON file. None = all defaults; missing keys keep defaults.
    Unknown keys and wrong types raise ValueError naming the key."""
    params = Params()
    if path is None:
        return params
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("the parameters file must contain a JSON object")
    known = {f.name for f in dataclasses.fields(Params)}
    for key, value in data.items():
        if key not in known:
            raise ValueError(f"unknown parameter {key!r}")
        if key == "speed_table":
            value = _speed_table(value)
        elif key == "calibrations":
            value = _calibrations(value)
        else:
            value = _check(key, value, getattr(params, key))
            if key in _POSITIVE and value <= 0:
                raise ValueError(f"{key} must be greater than 0, got {value!r}")
            if key in _NON_NEGATIVE and value < 0:
                raise ValueError(f"{key} must be 0 or more, got {value!r}")
        setattr(params, key, value)
    if params.far_bend_full_cm <= params.far_bend_min_cm:
        raise ValueError(f"far_bend_full_cm ({params.far_bend_full_cm}) must be greater than "
                         f"far_bend_min_cm ({params.far_bend_min_cm})")
    if params.default_camera not in params.calibrations:
        raise ValueError(f"default_camera {params.default_camera!r} has no calibration")
    return params


def save_params(params: Params, path: Union[str, Path]) -> None:
    """Write all parameters to a JSON file (readable, indented)."""
    data = dataclasses.asdict(params)
    for cal in data["calibrations"].values():
        cal["image_points"] = [list(p) for p in cal["image_points"]]
        cal.pop("lens", None)           # the lens has its own file (core/camera_lens.json)
    Path(path).write_text(json.dumps(data, indent=2), encoding="utf-8")
