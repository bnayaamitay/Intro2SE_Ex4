from sim.edge_truth import EdgeProbe
from sim.params import SimParams
from sim.race import Race
from sim.track import load_track


def test_label_points_on_a_straight_drive():
    """Normal driving on the oval: the finder's edge points lie on the track's edge lines."""
    r = Race(load_track("oval"), SimParams(), seed=0)
    probe = EdgeProbe(r)
    points = []
    for _ in range(round(1.0 * r.sim.fps)):
        _, pts = probe.step()
        points += pts
    assert len(points) > 100
    assert sum(p.true for p in points) / len(points) >= 0.95
