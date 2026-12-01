"""The electrostatics switch in a world: how the scenario attaches the model, what truth records,
and that a world without the switch has none of it. One small world per test."""
from __future__ import annotations

import numpy as np
import pytest
import yaml

from stmsim.physics.switches import (KELVIN_STREAM, STS_BWD_STREAM, STS_DF_STREAM, TIP_WF_STREAM)
from stmsim.scenario import Scenario

NEW_STREAMS = {TIP_WF_STREAM, STS_DF_STREAM, KELVIN_STREAM, STS_BWD_STREAM}


def kpfm_scenario(tmp_path, *, switch=True, kpfm=True, hidden_kpfm=None, rig="reference-stm-qplus",
                  force=True, physics_extra=None, name="p8x", paper=False, nacl=False):
    """A minimal electrostatics scenario on bare Cu(111), written to ``tmp_path``."""
    ini = {
        "approached": True, "bias_v": 0.1, "setpoint_a": 10.0e-12,
        "tip": {"form": "qplus", "radius_nm": 2.0, "apex_sigma_nm": 0.08, "lambda_per_s": 1.0e-4},
        "surface": {"contamination": 0.0, "adsorbate_density_per_um2": 3.0, "terrace_median_nm": 100.0},
        "pll": {"output_on": True, "amplitude_m": 50.0e-12},
        "spectroscopy": {"z_sweep_m": 0.2e-9},
    }
    phys = {"tip_changes_outside_scans": True, "tip_recovery": True, "tip_anisotropy": True,
            "crash_over_range": True}
    if switch:
        phys["electrostatics"] = True
    phys.update(physics_extra or {})
    ini["physics"] = phys
    if force:
        ini["force"] = {"D_e_mev": 100.0, "a_per_nm": 12.0, "z_e_nm": 0.30, "bg_frac": 0.1,
                        "hamaker_zj": 200.0, "z0_nm": 0.30, "sigma_df_hz": 0.2}
    if kpfm:
        ini["kpfm"] = {"cone_half_angle_deg": 15.0, "cone_length_um": 10.0, "body_radius_nm": 150.0,
                       "pll_bandwidth_hz": 10.0, "tip_wf_range_ev": [-0.3, 0.3], "wf_local_max_ev": 0.02}
    d = {"id": name, "family": "T", "rig": rig, "material": "Cu(111)", "time_scale": 20,
         "initial": ini, "budget": {"sim_hours": 1.0, "wire_cmds": 1000},
         "success": {"kind": "tip_repaired"},
         "hidden": {"qplus": {"f0_hz": [25000.0, 35000.0], "k_n_per_m": [1600.0, 2000.0], "q": [10000.0, 40000.0]}}}
    if (switch or kpfm) if hidden_kpfm is None else hidden_kpfm:
        d["hidden"]["kpfm"] = {"tip_wf_offset_ev": [-0.3, 0.3], "tip_protrusion_nm": [4.0, 6.0]}
    if nacl:                        # NaCl islands (a property of the sample), coverage drawn per seed
        ini["surface"]["nacl"] = {"eps_r": 5.9}
        d["hidden"].setdefault("kpfm", {}).update(nacl_coverage=[0.2, 0.3], dphi_nacl_ev=[0.9, 1.0])
    if paper:                       # what an Instrument needs to be built on it (a development claim)
        d.update(family="P8", success={"kind": "claims_verified"},
                 paper={"id": "P8", "title": "test", "ref": "-"},
                 claims=[{"id": "vstar_v", "say": "x", "kind": "scalar", "unit": "V", "tol": {"abs": 0.05},
                          "truth": "kpfm.v_star_bare_v", "evidence": {"kind": "frame", "min_fov_nm": 10}}])
    p = tmp_path / f"{name}.yaml"
    p.write_text(yaml.safe_dump(d, allow_unicode=True), encoding="utf-8")
    return p


def build(tmp_path, seed=0, **kw):
    return Scenario.load(kpfm_scenario(tmp_path, **kw)).build_world(seed, tmp_path / "s", virtual_clock=True)


def test_the_world_carries_the_model_and_the_tip_the_hidden_offset(tmp_path):
    w = build(tmp_path)
    off = w.hidden["draws"]["kpfm.tip_wf_offset_ev"]
    assert w.kpfm is not None and w.kpfm.tip_wf_offset_ev == off
    assert w.tip.wf_offset_ev == off and w.tip.wf_rng is w.rng_tip_wf
    assert w.pll.phas_bw_hz == 10.0
    assert w.vstar_bare_v() == -off
    t = w.truth()["kpfm"]
    assert t["tip_wf_offset_ev"] == off and t["v_star_bare_v"] == -off and t["pll_bandwidth_hz"] == 10.0
    assert t["params"]["cone_half_angle_deg"] == pytest.approx(15.0)
    assert w.truth()["tip"]["wf_offset_ev"] == off
    assert list(w.truth())[-1] == "kpfm"                 # a new key goes after every old one


def test_the_physics_record_lists_electrostatics_only_here(tmp_path):
    w = build(tmp_path)
    assert w.truth()["physics"]["electrostatics"] is True
    assert w.physics.electrostatics


def test_the_offset_follows_the_tip_through_a_crash(tmp_path):
    w = build(tmp_path)
    before = w.tip.wf_offset_ev
    w.tip.crash(w.clock.sim())
    assert w.truth()["kpfm"]["tip_wf_offset_ev"] == w.tip.wf_offset_ev != before
    assert w.truth()["kpfm"]["v_star_bare_v"] == -w.tip.wf_offset_ev


def test_the_force_law_has_the_electrostatic_term_and_its_vertex_is_the_bare_vstar(tmp_path):
    w = build(tmp_path)
    amp, gap = 50e-12, 0.5e-9
    vs = w.vstar_bare_v()
    w.bias_v = vs
    on_vertex = w.df_physical(gap, amp)
    w.bias_v = vs + 0.3
    off_vertex = w.df_physical(gap, amp)
    w.bias_v = vs - 0.3
    off_vertex2 = w.df_physical(gap, amp)
    assert off_vertex < on_vertex and off_vertex2 < on_vertex      # Δf is lowest at the vertex's flanks
    assert off_vertex == pytest.approx(off_vertex2, rel=1e-9)      # symmetric about V*


def test_the_switch_without_its_blocks_or_rig_is_refused(tmp_path):
    with pytest.raises(ValueError, match="initial.kpfm is missing"):
        Scenario.load(kpfm_scenario(tmp_path, kpfm=False, name="a"))
    with pytest.raises(ValueError, match="needs physics.electrostatics"):
        Scenario.load(kpfm_scenario(tmp_path, switch=False, kpfm=True, name="b"))
    with pytest.raises(ValueError, match="needs physics.electrostatics"):
        Scenario.load(kpfm_scenario(tmp_path, switch=False, kpfm=False, hidden_kpfm=True, name="c"))
    with pytest.raises(ValueError, match="needs a rig with the PLL"):
        build(tmp_path, rig="reference-stm", name="d")
    with pytest.raises(ValueError, match="initial.force"):
        build(tmp_path, force=False, name="e")


def test_without_the_switch_the_world_has_no_model_no_stream_and_no_truth_key(tmp_path, monkeypatch):
    seen = []
    real = np.random.default_rng

    def spy(seed=None):
        seen.append(seed)
        return real(seed)

    monkeypatch.setattr(np.random, "default_rng", spy)
    w = build(tmp_path, switch=False, kpfm=False, hidden_kpfm=False)
    keys = {s[1] for s in seen if isinstance(s, (list, tuple)) and len(s) > 1}
    assert not keys & NEW_STREAMS
    assert w.kpfm is None and w.tip.wf_rng is None
    assert not hasattr(w, "rng_tip_wf") and not hasattr(w, "rng_sts_df") and not hasattr(w, "rng_sts_bwd")
    tr = w.truth()
    assert "kpfm" not in tr and "electrostatics" not in tr["physics"]
    assert "wf_offset_ev" not in tr["tip"]
    assert w.pll.phas_bw_hz == 100.0                    # the controller default is untouched
    w.tip.crash(w.clock.sim())
    assert all("wf_offset_ev" not in e.state for e in w.tip.events)


def test_the_new_streams_exist_with_their_keys_only_with_the_switch(tmp_path):
    w = build(tmp_path, seed=3)
    for gen, key in ((w.rng_tip_wf, TIP_WF_STREAM), (w.rng_sts_df, STS_DF_STREAM), (w.rng_sts_bwd, STS_BWD_STREAM)):
        assert gen.bit_generator.state == np.random.default_rng([3, key]).bit_generator.state
