import pytest
from sim import floors
from sim.benchmark import benchmark_scenarios
from sim.draw import FLOORS
from sim.scenarios import Scenario, Summary


def test_benchmark_has_new_groups():
    groups = benchmark_scenarios("all")
    assert [s.track for s in groups["narrow"]] == [f"narrow:{2000 + i}" for i in range(20)]
    assert [s.track for s in groups["real_mat"]] == ["real_mat"] * 10
    assert [s.seed for s in groups["real_mat"]] == list(range(10))


def test_sweep_puts_each_group_on_each_floor():
    groups = {g: benchmark_scenarios("all")[g] for g in ("narrow", "real_mat", "board")}
    sweep = floors.sweep_scenarios(groups, list(FLOORS))
    assert list(sweep) == list(FLOORS)
    for floor, by_group in sweep.items():
        assert list(by_group) == list(groups)
        for g, scen in by_group.items():
            assert [s.track for s in scen] == [f"{s.track}@{floor}" for s in groups[g]]
            assert [s.seed for s in scen] == [s.seed for s in groups[g]]


def test_sweep_replaces_an_existing_floor():
    sweep = floors.sweep_scenarios({"g": [Scenario("real_mat@tiles", 3)]}, ["dark_carpet"])
    assert sweep["dark_carpet"]["g"][0] == Scenario("real_mat@dark_carpet", 3)


def _summary(progress, exits, stuck):
    return Summary(progress, int(progress), None, None, 0.0, None, exits, stuck, progress - 0.25 * exits)


def test_table_has_a_row_per_floor_and_group():
    results = {"light_wood": {"narrow": [_summary(0.5, 2, True), _summary(1.5, 0, False)]},
               "tiles": {"narrow": [_summary(2.0, 1, False)]}}
    text = floors.table(results)
    rows = [line for line in text.splitlines() if line.startswith("| light_wood") or line.startswith("| tiles")]
    assert len(rows) == 2
    assert "| light_wood | narrow | 2 | 1.00 | 1.00 | 50% |" in rows[0]
    assert "| tiles | narrow | 1 | 2.00 | 1.00 | 0% |" in rows[1]


def test_workers_capped_at_4(capsys):
    assert floors.main(["--workers", "9"]) != 0


def test_unknown_floor_refused(capsys):
    assert floors.main(["--floors", "lava"]) != 0


def test_one_tiny_sweep_runs(capsys, tmp_path):
    out = tmp_path / "t.md"
    assert floors.main(["--floors", "light_wood", "--groups", "real_mat", "--seconds", "2",
                        "--workers", "1", "--out", str(out)]) == 0
    assert "| light_wood | real_mat | 10 |" in capsys.readouterr().out
    assert out.read_text(encoding="utf-8").startswith("# ")


def test_table_has_best_lap_column():
    text = floors.table({"wood": {"board": [Summary(1.5, 1, 12.0, None, 0.0, None),
                                            Summary(0.4, 0, None, 3.0, 0.0, None, 1, True)]},
                         "tiles": {"board": [Summary(0.4, 0, None, 3.0, 0.0, None, 1, True)]}})
    assert "| Best lap (s) |" in text.splitlines()[4]
    assert "| wood | board | 2 | 0.95 | 0.50 | 50% | 12.0 |" in text
    assert "| tiles | board | 1 | 0.40 | 1.00 | 100% | - |" in text


def test_marshal_mode_reaches_the_race(capsys):
    assert floors.main(["--groups", "real_mat", "--floors", "wood", "--seconds", "3",
                        "--workers", "1", "--mode", "marshal"]) == 0
    with pytest.raises(SystemExit) as e:
        floors.main(["--mode", "bogus"])
    assert e.value.code == 2


def test_mode_is_passed_to_the_race(monkeypatch):
    seen = []
    import sim.scenarios as scenarios

    class FakeRace:
        def __init__(self, *a, mode="headless", **kw):
            seen.append(mode)

        def run(self):
            raise RuntimeError("stop here")

    monkeypatch.setattr(scenarios, "Race", FakeRace)
    with pytest.raises(RuntimeError):
        scenarios.run_scenario(None, Scenario("real_mat", 0), 1.0, mode="marshal")
    assert seen == ["marshal"]
