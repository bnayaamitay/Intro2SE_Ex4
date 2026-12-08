import numpy as np, pytest
from driver.params import Calibration
from tests.traced_world import traced_params as Params
from driver.birdseye import BirdsEye

CAL = Calibration([(220, 250), (420, 250), (400, 200), (240, 200)], 15.0)
PB = Params(bev_near_cm=8.0)   # these tests were built for this geometry, not the defaults

def be():
    return BirdsEye(PB, CAL)

def test_size_from_params():
    b = be()
    assert (b.width_px, b.height_px) == (320, 400)

def test_a4_corners_land_on_fixed_scale():
    b = be()
    got = b.image_to_bev(np.array(CAL.image_points, float))
    near, far = b.forward_cm_to_row(15.0), b.forward_cm_to_row(15.0 + 29.7)
    want = [(160 - 42, near), (160 + 42, near), (160 + 42, far), (160 - 42, far)]
    np.testing.assert_allclose(got, want, atol=0.5)

def test_rows_and_forward_distance():
    b = be()
    assert b.forward_cm_to_row(8.0) == pytest.approx(400)       # bev_near_cm is the bottom row
    assert b.row_to_forward_cm(b.forward_cm_to_row(42.0)) == pytest.approx(42.0)

def test_round_trip_points():
    b = be()
    pts = np.array([[100.0, 300.0], [250.0, 120.0]])
    np.testing.assert_allclose(b.image_to_bev(b.bev_to_image(pts)), pts, atol=1e-6)

def test_warp_shapes_and_valid_mask():
    frame = np.full((360, 640, 3), 128, np.uint8)
    bev, valid = be().warp(frame)
    assert bev.shape == (400, 320, 3) and valid.shape == (400, 320) and valid.dtype == bool
    assert valid[-1, 160]                       # straight ahead, near: inside the frame
    assert not valid.all()                      # far corners fall outside a 640x360 frame


def test_points_behind_the_camera_are_invalid():
    # A steep calibration puts part of the BEV "behind" the camera (projective w <= 0).
    # Those pixels must be invalid and black, never a mirrored copy of the frame.
    steep = Calibration([(220, 250), (420, 250), (330, 240), (310, 240)], 15.0)
    b = BirdsEye(PB, steep)
    ys, xs = np.mgrid[0:b.height_px, 0:b.width_px]
    w = b._bev_to_img[2, 0] * xs + b._bev_to_img[2, 1] * ys + b._bev_to_img[2, 2]
    assert (w <= 0).any()                                   # the case really occurs
    bev, valid = b.warp(np.full((360, 640, 3), 200, np.uint8))
    assert not valid[w <= 0].any()
    assert (bev[w <= 0] == 0).all()


def test_both_directions_put_the_a4_sheet_in_front_of_the_camera():
    # A homography is defined only up to sign; "in front" (w > 0) must hold at the sheet.
    b = be()
    img_center = np.mean(np.array(CAL.image_points, float), axis=0)
    bev_center = b.image_to_bev(img_center[None])[0]
    w_img2bev = b._img_to_bev[2] @ np.array([*img_center, 1.0])
    w_bev2img = b._bev_to_img[2] @ np.array([*bev_center, 1.0])
    assert w_img2bev > 0 and w_bev2img > 0
