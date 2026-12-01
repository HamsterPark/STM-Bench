"""The P8 development scenario: loadable by name, invisible to everything that lists the benchmark's
scenarios, and the only scenario of any folder with the electrostatics switch on."""
from __future__ import annotations

from pathlib import Path

from stmbench.instrument import Instrument
from stmbench.instrument.core import SCENARIO_DIR
from stmsim.scenario import Scenario

NAME = "P8_gross2009_charge_nacl"


def test_the_dev_scenario_loads_and_builds_a_world_with_the_model(tmp_path):
    sc = Scenario.load(SCENARIO_DIR / "dev" / f"{NAME}.yaml")
    assert sc.id == NAME and sc.family == "P8" and sc.physics_switches().electrostatics
    w = sc.build_world(0, tmp_path / "s", virtual_clock=True)
    assert w.kpfm is not None and w.pll.phas_bw_hz == 10.0
    assert -0.8 <= w.tip.wf_offset_ev <= 0.0
    assert w.hidden["draws"]["kpfm.tip_wf_offset_ev"] == w.tip.wf_offset_ev
    assert w.truth()["physics"]["electrostatics"] is True


def test_the_instrument_finds_it_by_name_from_the_dev_folder(tmp_path):
    inst = Instrument(NAME, 0, tmp_path / "o")
    assert inst.scenario.id == NAME and inst.world.kpfm is not None


def test_no_listing_of_the_benchmark_sees_it():
    assert not list(SCENARIO_DIR.glob("P8*.yaml"))
    assert NAME not in {p.stem for p in SCENARIO_DIR.glob("P*.yaml")}
    assert NAME not in {p.stem for p in SCENARIO_DIR.glob("*.yaml")}


def test_no_scenario_of_any_folder_but_this_one_switches_electrostatics_on():
    on = {p.stem for p in SCENARIO_DIR.rglob("*.yaml") if Scenario.load(p).physics_switches().electrostatics}
    assert on == {NAME}
    # and none of the benchmark's own scenarios carries a kpfm block
    for p in SCENARIO_DIR.glob("*.yaml"):
        sc = Scenario.load(p)
        assert "kpfm" not in (sc.initial or {}) and "kpfm" not in (sc.hidden or {}), p.stem


def test_the_calibrated_constants_are_in_the_scenario(tmp_path):
    sc = Scenario.load(SCENARIO_DIR / "dev" / f"{NAME}.yaml")
    assert sc.initial["force"]["sigma_df_hz"] == 0.079 and "sigma_df_hz" not in sc.hidden["force"]
    assert "bg_c2_f_per_m2" not in sc.initial["kpfm"] and sc.initial["kpfm"]["tip_wf_range_ev"] == [-0.8, 0.0]
    assert sc.hidden["kpfm"]["tip_wf_offset_ev"] == [-0.8, 0.0] and sc.hidden["kpfm"]["dphi_nacl_ev"] == [0.85, 1.05]
    assert sc.hidden["qplus"]["f0_hz"] == [22000.0, 32000.0] and sc.hidden["qplus"]["q"] == [20000.0, 60000.0]
    assert sc.hidden["force"]["hamaker_zj"] == [35.0, 60.0] and sc.hidden["force"]["z0_nm"] == [0.30, 0.40] and sc.initial["tip"]["radius_nm"] == 4.0
    assert sc.initial["surface"]["nacl"]["thickness_nm"] == 0.564
    assert sc.hidden["kpfm"]["tip_protrusion_nm"] == {"range": [7.0, 12.0], "log": True}
    assert sc.initial["kpfm"]["body_radius_nm"] == 500.0 and sc.hidden["kpfm"]["nacl_coverage"] == [0.05, 0.12]
    assert sc.initial["surface"]["nacl"]["eps_r"] == 5.9
    for seed in range(1):
        w = sc.build_world(seed, tmp_path / f"s{seed}", virtual_clock=True)
        assert -0.8 <= w.tip.wf_offset_ev <= 0.0 and 0.0 <= w.vstar_bare_v() <= 0.8
        assert w.force.sigma_df_hz == 0.079
        t = w.truth()["kpfm"]
        assert t["nacl"]["n_islands"] > 100 and 7.0 <= t["params"]["tip_protrusion_nm"] <= 12.0
        assert 0.05 <= t["nacl"]["coverage_target"] <= 0.12
