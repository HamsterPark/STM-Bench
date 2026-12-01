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
    assert -0.3 <= w.tip.wf_offset_ev <= 0.3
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
