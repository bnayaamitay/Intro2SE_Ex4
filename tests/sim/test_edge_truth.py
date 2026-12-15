from sim.edge_truth import EdgeProbe
from sim.params import SimParams, old_car_driver, old_speed_params
from sim.race import Race
from sim.track import load_track


def test_label_points_on_a_straight_drive():
    """Normal driving on the oval: the finder's edge points lie on the track's edge lines."""
    r = Race(load_track("oval"), old_speed_params(), old_car_driver(), seed=0)
    probe = EdgeProbe(r)
    points = []
    for _ in range(round(1.0 * r.sim.fps)):
        _, pts = probe.step()
        points += pts
    assert len(points) > 100
    assert sum(p.true for p in points) / len(points) >= 0.95


def test_the_probe_learns_the_line_thickness():
    """After some both-edge frames the probe knows the typical line thickness, and a
    point's ratio to it is about 1 on a normal road."""
    r = Race(load_track("oval"), old_speed_params(), old_car_driver(), seed=0)
    probe = EdgeProbe(r)
    ratios = []
    for _ in range(round(1.0 * r.sim.fps)):
        _, pts = probe.step()
        ratios += [p.ratio for p in pts if p.ratio is not None]
    assert probe.learned is not None and 0.3 < probe.learned < 3.0
    import numpy as np
    assert 0.7 < float(np.median(ratios)) < 1.4
