"""Ceiling lamps mirrored in the glossy floor of the simulated camera (lamp_glare): the mirror's
geometry, what it does to the picture, and the line it breaks for the driver."""
import dataclasses
import json
import math

import cv2
import numpy as np
import pytest

from driver.birdseye import BirdsEye
from driver.lines import line_mask
from driver.params import Params
from sim import camera as camera_module
from sim.camera import Camera
from sim.car import CarState
from sim.draw import Texture, render_texture
from sim.lamps import lamp_strength
from sim.params import SimParams, load_sim_params
from sim.track import load_track

PAPER, INK = (200, 190, 240), (30, 30, 30)

# a camera 5 cm up under a 245 cm ceiling: the ceiling point is 50 x as far as the floor point
EASY = SimParams(cam_height_cm=5.0, lamp_height_cm=245.0)


def strength(sim, xy, cam=(0.0, 0.0), origin=(0.0, 0.0)):
    xy = np.asarray(xy, float).reshape(-1, 2)
    return lamp_strength(xy[:, 0], xy[:, 1], cam, sim.cam_height_cm, sim, origin)


def floor_of(ceiling, cam, k=50.0):
    """The floor point where the camera sees this ceiling point mirrored."""
    return np.asarray(cam, float) + (np.asarray(ceiling, float) - cam) / k


# --- the mirror's geometry -------------------------------------------------------------------

def test_a_hand_computed_reflection():
    # the lamp of the right row (+60) above the origin, seen from (10, 20):
    # (10 + (0 - 10) / 50, 20 + (60 - 20) / 50)
    assert strength(EASY, (9.8, 20.8), cam=(10.0, 20.0))[0] == pytest.approx(1.0)


@pytest.mark.parametrize("ceiling, lit", [
    ((0, 60), 1.0), ((0, -60), 1.0),             # both rows
    ((240, 60), 1.0), ((-480, -60), 1.0),        # every 240 cm along the hallway
    ((120, 60), 0.0), ((0, 0), 0.0),             # between two lamps, between the rows
    ((60, 60), 0.5), ((0, 75), 0.5),             # the soft edges: half at a lamp's end and side
    ((0, 90), 0.0)])
def test_the_lamps_on_the_ceiling(ceiling, lit):
    cam = (10.0, 20.0)
    assert strength(EASY, floor_of(ceiling, cam), cam)[0] == pytest.approx(lit, abs=1e-3)


@pytest.mark.parametrize("heading", [90.0, -90.0])
def test_the_hallway_can_point_anywhere(heading):
    sim = dataclasses.replace(EASY, lamp_heading_deg=heading)
    cam = (10.0, 20.0)
    assert strength(sim, floor_of((60, 240), cam), cam)[0] == pytest.approx(1.0)
    assert strength(sim, floor_of((240, 60), cam), cam)[0] == 0.0


def test_the_origin_places_the_lamps():
    cam, origin = (10.0, 20.0), (35.0, 50.0)
    assert strength(EASY, floor_of((35, 110), cam), cam, origin)[0] == pytest.approx(1.0)


def test_a_reflection_goes_along_with_the_camera():
    # a mirror image moves with the eye by H / (h + H) of the eye's way
    cam, move = np.array([10.0, 20.0]), np.array([3.0, 1.0])
    seen = floor_of((0, 60), cam)
    assert strength(EASY, seen + move * 245 / 250, cam + move)[0] == pytest.approx(1.0)


# --- the camera's picture ---------------------------------------------------------------------

# a long lamp every 16 m, and a wide one: one break of ~5 cm in a line under the right row, about
# 14 cm ahead (the default lamps make breaks of 1.5 cm every 3 cm)
ONE = dict(lamp_glare=0.85, lamp_length_cm=400.0, lamp_width_cm=100.0, lamp_step_cm=1600.0)
K = (SimParams().cam_height_cm + SimParams().lamp_height_cm) / SimParams().cam_height_cm
ROW_CM = 60.0 / K                        # the right row's reflection: this far right of the camera
CAM_X = -14.0 * K                        # ... and the lamp above the origin 14 cm ahead of it


def sheet(line=True, color=PAPER, sheet_bgr=PAPER, ppc=16.0):
    """A floor with one ink line along x under the right row of lamps (from CAM_X on)."""
    origin = (CAM_X - 10.0, -40.0)
    image = np.full((int(80 * ppc), int(90 * ppc), 3), color, np.uint8)
    tex = Texture(image, ppc, origin, color, sheet_bgr=sheet_bgr)
    if line:
        y = round((ROW_CM - origin[1]) * ppc)
        cv2.line(image, (0, y), (image.shape[1], y), INK, round(0.6 * ppc), cv2.LINE_AA)
    return tex


def state_at(sim, heading=0.0):
    """The car with its camera over (CAM_X, 0)."""
    d = sim.camera_to_rear_axle_cm
    return CarState(x=CAM_X - d * math.cos(heading), y=-d * math.sin(heading), heading=heading)


def picture(sim, tex, heading=0.0):
    return Camera(sim, tex, np.random.default_rng(1)).clean(state_at(sim, heading))


def bev(frame):
    return BirdsEye(Params(), Params().calibration()).warp(frame)


def test_the_ink_lightens_and_the_paper_hardly_changes():
    off = picture(SimParams(), sheet()).astype(int)
    on = picture(SimParams(**ONE), sheet()).astype(int)
    ink = off.sum(axis=2) < 200
    paper = np.abs(off - PAPER).sum(axis=2) < 6
    rose = (on - off).sum(axis=2)
    assert np.count_nonzero(rose[ink] > 300) > 100          # ink inside the reflection
    assert np.abs(rose[paper]).max() <= 6


def test_only_the_sheet_shines():
    tex = dataclasses.replace(sheet(), sheet_cm=(1.0, 1.0))  # the sheet is far from the camera
    assert (picture(SimParams(**ONE), tex) == picture(SimParams(), tex)).all()


def test_the_reflection_stays_with_the_ceiling_as_the_car_turns():
    # a black floor under a white "sheet colour": the picture is the reflection's strength
    sim = SimParams(**dict(ONE, lamp_glare=1.0))
    lit, at = [], []
    for heading in (0.0, math.radians(8.0)):
        img, valid = bev(picture(sim, sheet(False, (0, 0, 0), (255, 255, 255)), heading))
        p = Params()
        rows, cols = np.nonzero(valid & (img[:, :, 0] > 128))
        forward = p.bev_near_cm + (img.shape[0] - rows) / p.bev_px_per_cm
        right = (cols - img.shape[1] / 2) / p.bev_px_per_cm
        c, s = math.cos(heading), math.sin(heading)
        # the lamp 14 cm ahead, in the right row
        keep = (forward > 11) & (forward < 17) & (forward * s + right * c > 0)
        forward, right = forward[keep], right[keep]
        lit.append(np.array([np.mean(forward * c - right * s), np.mean(forward * s + right * c)]))
        at.append(np.mean(right))
    assert lit[0] == pytest.approx((14.0, ROW_CM), abs=0.25)
    assert lit[1] == pytest.approx(lit[0], abs=0.25)        # in the world it has not moved...
    assert at[0] - at[1] == pytest.approx(14.0 * math.sin(math.radians(8.0)), abs=0.3)   # ... in the view it has


def test_a_line_under_a_reflection_is_broken_until_mended():
    img, valid = bev(picture(SimParams(**ONE), sheet()))
    p = Params()
    px = lambda f: (round(img.shape[0] - (f - p.bev_near_cm) * p.bev_px_per_cm),
                    round(img.shape[1] / 2 + ROW_CM * p.bev_px_per_cm))

    def one_line(mend):
        mask = line_mask(img, valid, dataclasses.replace(p, mend_gap_cm=mend))
        _, lab = cv2.connectedComponents(mask.astype(np.uint8), connectivity=8)
        near, gap, far = (lab[px(f)] for f in (9.0, 14.0, 20.0))
        assert near and far
        return near == far, gap != 0

    assert one_line(0.0) == (False, False)
    assert one_line(9.0) == (True, True)


# --- a surface that is not flat, and the lit room -------------------------------------------------

def test_a_rough_surface_draws_a_lamp_out_along_the_view():
    # the reflection of the lamp 14 cm ahead: a flat mirror's is 2.4 cm long and 0.6 cm wide. The
    # slopes make it a streak away from the camera, not a wider one
    ahead, side = np.linspace(5.0, 30.0, 501), np.linspace(-2.0, 2.0, 161)
    lamp = (0.0, 60.0)                                      # the right row, abreast of the origin
    cam = np.array([-600.0, 60.0])                          # straight behind it, looking at it
    one = dataclasses.replace(EASY, lamp_step_cm=5000.0)    # no other lamp of the row in reach

    def size(sim):
        along = strength(sim, np.stack([cam[0] + ahead, 0 * ahead + cam[1]], axis=1), cam)
        d = ahead[np.argmax(along)]
        across = strength(sim, np.stack([0 * side + cam[0] + d, cam[1] + side], axis=1), cam)
        return np.sum(along > 0.3) * 0.05, np.sum(across > 0.3) * 0.025

    flat, rough = size(one), size(dataclasses.replace(one, lamp_rough_deg=2.0))
    assert rough[0] > 2 * flat[0]
    assert rough[1] == pytest.approx(flat[1], abs=0.4)


def test_the_marker_shines_in_a_lit_room():
    # a sheet of 40 x 20 cm in a floor of 60 x 40, one ink line across both
    image = np.full((400, 600, 3), PAPER, np.uint8)
    image[195:205] = INK
    tex = Texture(image, 10.0, (-10.0, -10.0), PAPER, sheet_bgr=PAPER, sheet_cm=(40.0, 20.0))
    seen = Camera(SimParams(ink_shine=0.2), tex, np.random.default_rng(1)).mips[0]
    assert seen[200, 300] == pytest.approx(0.8 * np.array(INK) + 0.2 * np.array(PAPER), abs=1)
    assert (seen[200, 550] == INK).all() and (seen[150, 300] == PAPER).all()     # beyond the sheet; the paper
    assert (tex.image == image).all() and (image[200, 300] == INK).all()         # the track's own picture stays


def test_exposure_darkens_the_whole_picture():
    quiet = dict(effects=True, brightness_jitter=0.0, vignette=0.0, noise_std=0.0, motion_blur=0.0, bounce_pitch_deg=0.0,
                 bounce_roll_deg=0.0, jpeg_quality=100)
    full, dim = (Camera(SimParams(exposure=e, **quiet), sheet(), np.random.default_rng(1)).render(state_at(SimParams()))
                 for e in (1.0, 0.5))
    assert np.median(dim.astype(float) / np.maximum(full, 1)) == pytest.approx(0.5, abs=0.03)


# --- off means off ----------------------------------------------------------------------------

def test_off_by_default_and_the_lamps_are_never_worked_out(monkeypatch):
    def fail(*args, **kwargs):
        raise AssertionError("lamp_strength called with lamp_glare = 0")

    sim = SimParams()
    assert sim.lamp_glare == 0.0
    track = load_track("real_mat")
    tex = render_texture(track, 8.0, seed=3)
    x, y, heading = track.pose_at(20.0)
    state = CarState(x=x, y=y, heading=heading, speed=30.0)
    plain = Texture(tex.image, tex.ppc, tex.origin_cm, tex.floor_bgr)    # as before the lamps
    want = Camera(sim, plain, np.random.default_rng(5)).render(state)
    monkeypatch.setattr(camera_module, "lamp_strength", fail)
    cam = Camera(sim, tex, np.random.default_rng(5))
    assert (cam.render(state) == want).all()


def test_glare_draws_no_random_numbers():
    rngs = [np.random.default_rng(1), np.random.default_rng(1)]
    for rng, params in zip(rngs, (SimParams(), SimParams(**ONE))):
        Camera(params, sheet(), rng).render(state_at(params))
    assert rngs[0].random() == rngs[1].random()


def test_the_paper_tracks_know_their_sheet():
    for name in ("real_mat", "white_board"):
        track = load_track(name)
        tex = render_texture(track, 8.0, seed=3)
        assert tex.sheet_cm == tuple(track.sheet_cm)
        assert max(tex.sheet_bgr) > 200


# --- the parameters file -----------------------------------------------------------------------

def load(tmp_path, data):
    path = tmp_path / "sim.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    return load_sim_params(path)


def test_the_loader_takes_the_lamps(tmp_path):
    data = dict(lamp_glare=1, lamp_height_cm=300, lamp_step_cm=200, lamp_rows_cm=100,
                lamp_length_cm=60, lamp_width_cm=20, lamp_heading_deg=-90)
    sim = load(tmp_path, data)
    assert {k: getattr(sim, k) for k in data} == data
    assert load(tmp_path, {"lamp_glare": 0, "lamp_heading_deg": 0}).lamp_glare == 0.0


@pytest.mark.parametrize("name, value", [("lamp_glare", -0.1), ("lamp_glare", 1.5), ("lamp_height_cm", 0),
                                         ("lamp_step_cm", 0), ("lamp_width_cm", -1)])
def test_the_loader_refuses(tmp_path, name, value):
    with pytest.raises(ValueError, match=name):
        load(tmp_path, {name: value})
