"""
The driver's parameters in the traced world (camera 6 cm high, a car with a 7 cm
wheelbase): the values the driver had before the real car was measured.

Most driver tests draw their scenes in that world's cm. The driver's logic does
not depend on the unit, so they keep testing it there; test_params checks that
the real defaults are the same view of the floor at the real scale.
"""

import dataclasses

from driver.params import Params, _estimated_calibration

TRACED_CAMERA_HEIGHT_CM = 6.0


def traced_params(**changes) -> Params:
    p = dataclasses.replace(
        Params(),
        bev_px_per_cm=4.0, bev_width_cm=80.0, bev_length_cm=100.0, bev_near_cm=13.0,
        march_max_cm=40.0, min_road_width_cm=12.0,
        steer_lookahead_cm=18.0, near_window_cm=25.0, speed_lookahead_cm=60.0,
        wheelbase_cm=7.0, camera_to_rear_axle_cm=4.0, max_steer_deg=30.0,
        speed_table=[[0.0, 70.0], [0.02, 45.0], [0.06, 20.0]],
        calibrations={
            "dark_mat": _estimated_calibration(horizon_row=177.0, h_cm=TRACED_CAMERA_HEIGHT_CM),
            "white_board": _estimated_calibration(horizon_row=174.0, h_cm=TRACED_CAMERA_HEIGHT_CM),
        },
        default_camera="dark_mat",
    )
    return dataclasses.replace(p, **changes)
