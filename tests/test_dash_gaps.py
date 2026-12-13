"""A solid line that the camera sees broken into short pieces is not a row of dashes:
dashes have real gaps between them, the pieces of a broken line almost touch."""
import numpy as np

from driver.lane import LaneFinder
from tests.traced_world import traced_params

PPC = 4.0                                    # 4 px per cm: 1.5 cm = 6 px
ON = traced_params(dash_gap_check=True)
OFF = traced_params()


def shapes(p, pieces):
    """pieces: (row0, row1, col0, col1) blobs on an empty sheet; the kept dash pixels."""
    h, w = round(p.bev_length_cm * PPC), round(p.bev_width_cm * PPC)
    mask = np.zeros((h, w), bool)
    for r0, r1, c0, c1 in pieces:
        mask[r0:r1, c0:c1] = True
    return LaneFinder(p, PPC, p.bev_near_cm)._dash_shapes(mask, 30.0 * PPC, np.ones((h, w), bool))


BROKEN = [(200, 220, 158, 161), (222, 242, 158, 161)]   # two 5 cm pieces, 0.5 cm apart
DASHES = [(200, 220, 158, 161), (236, 256, 158, 161)]   # two 5 cm dashes, 4 cm apart


def test_pieces_of_a_broken_line_are_not_dashes():
    assert not shapes(ON, BROKEN).any()


def test_dashes_with_real_gaps_are_dashes():
    out = shapes(ON, DASHES)
    assert out[200:220, 158:161].all() and out[236:256, 158:161].all()


def test_a_speck_next_to_a_dash_does_not_count():
    out = shapes(ON, [(200, 220, 158, 161), (221, 223, 158, 160)])   # a 0.5 cm speck 0.25 cm away
    assert out[200:220, 158:161].all()


def test_switch_off_keeps_the_old_rule():
    assert shapes(OFF, BROKEN)[200:220, 158:161].all()
