from sim import floors
from sim.benchmark import benchmark_scenarios
from sim.draw import FLOORS
from sim.scenarios import Scenario, Summary


def test_benchmark_has_new_groups():
    groups = benchmark_scenarios()
    assert [s.track for s in groups["narrow"]] == [f"narrow:{2000 + i}" for i in range(20)]
    assert [s.track for s in groups["real_mat"]] == ["real_mat"] * 10
    assert [s.seed for s in groups["real_mat"]] == list(range(10))


def test_sweep_puts_each_group_on_each_floor():
    groups = {g: benchmark_scenarios()[g] for g in ("narrow", "real_mat", "board")}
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
