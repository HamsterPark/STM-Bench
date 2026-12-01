"""Bias sweeps of a world with the electrostatic model: Δf through the PLL's lag, the retrace, the
jump of an unstable tip, contact, and what the agent can and cannot see. One small world per test
unless the test says otherwise."""
from __future__ import annotations

import dataclasses
import math
from pathlib import Path

import numpy as np
import pytest

from stmbench.instrument import Instrument
from stmsim.scenario import Scenario
from tests.test_kpfm_world import build, kpfm_scenario


def ready(tmp_path, seed=0, noiseless=False, **kw):
    """A world with the sensor oscillating at its setpoint amplitude (the ring-up takes ~0.3 s)."""
    w = build(tmp_path, seed=seed, **kw)
    w.clock.advance(5.0)
    if noiseless:
        w.force = dataclasses.replace(w.force, sigma_df_hz=0.0)
    return w


def _vertex(v, y, sl=slice(None)):
    c = np.polyfit(v[sl], y[sl], 2)
    return -c[1] / (2 * c[0])


def test_a_sweep_with_the_sensor_on_has_df_and_amp_and_a_retrace_of_the_same_length(tmp_path):
    w = ready(tmp_path)
    cur = w.sts_curve(-0.5, 0.5, 60, settle_s=0.005, integ_s=0.005, backward=True)
    n = 60
    for k in ("v", "i", "didv", "df", "amp", "i_bwd", "didv_bwd", "df_bwd"):
        assert len(cur[k]) == n, k
    assert np.allclose(cur["amp"], 50e-12)
    assert w.sts_records[-1]["df_bwd"].shape == (n,)


def test_a_sweep_without_the_sensor_on_has_no_df_and_a_forward_only_sweep_no_retrace(tmp_path):
    w = build(tmp_path)
    w.pll.set_output(False, w.clock.wall())
    cur = w.sts_curve(-0.5, 0.5, 40, settle_s=0.005, integ_s=0.005, backward=True)
    assert "df" not in cur and "amp" not in cur and "df_bwd" not in cur
    assert len(cur["i_bwd"]) == 40 and len(cur["didv_bwd"]) == 40
    ev = w.events[-1]
    assert ev["oscillating"] is False and ev["amplitude_m"] == 0.0 and ev["backward"] is True
    w2 = ready(tmp_path, name="fwd")
    cur2 = w2.sts_curve(-0.5, 0.5, 40, settle_s=0.005, integ_s=0.005)
    assert "df" in cur2 and "i_bwd" not in cur2 and "df_bwd" not in cur2


def test_a_forward_only_sweep_draws_nothing_from_the_retrace_stream(tmp_path):
    w = ready(tmp_path)
    state = w.rng_sts_bwd.bit_generator.state
    w.sts_curve(-0.5, 0.5, 40, settle_s=0.005, integ_s=0.005, backward=False)
    assert w.rng_sts_bwd.bit_generator.state == state
    w.sts_curve(-0.5, 0.5, 40, settle_s=0.005, integ_s=0.005, backward=True)
    assert w.rng_sts_bwd.bit_generator.state != state


def test_the_sts_event_keeps_its_old_fields_in_order_and_adds_the_new_ones_after(tmp_path):
    w = ready(tmp_path)
    w.sts_curve(-0.5, 0.5, 40, settle_s=0.005, integ_s=0.01, backward=True)
    ev = w.events[-1]
    old = ["sim_s", "wall_s", "kind", "n", "v0", "v1", "z_off_m", "jump", "phi_ev", "idx", "x_m", "y_m", "sx_m",
           "sy_m", "near_kind", "near_nm", "corral_centre_dist_nm", "bias_v", "setpoint_a", "lockin_on",
           "lockin_amp_v"]
    new = ["feedback_on", "z_n_m", "duration_s", "oscillating", "amplitude_m", "backward", "settle_s", "integ_s",
           "pll_bw_hz", "contact", "gap_m"]
    assert list(ev) == old + new + ["vstar_model_v", "dfstar_model_hz", "curv_model_hz_v2"]
    assert ev["duration_s"] == pytest.approx(0.3 + 40 * 0.015 * 2 + 0.1)
    assert ev["oscillating"] and ev["pll_bw_hz"] == 10.0 and ev["amplitude_m"] == pytest.approx(50e-12)
    assert ev["gap_m"] == pytest.approx(w.sts_last["gap_m"]) and ev["contact"] is False


def test_averaging_the_sweep_and_the_retrace_puts_the_vertex_at_minus_the_tip_offset(tmp_path):
    """Seed 0, 121 points, 0.12 s per point. The residual noise of the averaged curve is 0.03 Hz
    (sigma_df 0.2 Hz scaled by sqrt(5 ms / 100 ms) and by 1/sqrt(2)), the curvature -0.68 Hz/V^2 and
    the span +-0.6 V, so the vertex is good to ~6 mV (1 sigma): 30 mV is 5 sigma. The lag (about
    1 mV here) cancels in the mean."""
    w = ready(tmp_path)
    cur = w.sts_curve(-0.6, 0.6, 121, settle_s=0.02, integ_s=0.1, backward=True)
    avg = 0.5 * (cur["df"] + cur["df_bwd"])
    assert abs(_vertex(cur["v"], avg) - w.vstar_bare_v()) < 0.03


def test_without_noise_the_sweep_is_shifted_by_tau_times_the_rate_and_the_mean_is_exact(tmp_path):
    w = ready(tmp_path, noiseless=True)
    cur = w.sts_curve(-0.6, 0.6, 121, settle_s=0.0, integ_s=0.02, backward=True)
    v, vs0 = cur["v"], w.vstar_bare_v()
    tau = 1.0 / (2 * math.pi * 10.0)
    rate = (v[1] - v[0]) / 0.02
    assert _vertex(v, cur["df"], slice(40, None)) - vs0 == pytest.approx(tau * rate, rel=0.01)
    assert _vertex(v, cur["df_bwd"], slice(0, 80)) - vs0 == pytest.approx(-tau * rate, rel=0.01)
    assert abs(_vertex(v, 0.5 * (cur["df"] + cur["df_bwd"]), slice(40, 80)) - vs0) < 1e-3


def test_a_jump_of_an_unstable_tip_steps_delta_f_where_the_current_stepped_and_stays_in_the_retrace(tmp_path):
    w = ready(tmp_path, noiseless=True)
    w.tip.lambda_per_s = 0.01                          # the unstable tip's hazard
    base = hit = None
    for _ in range(40):
        cur = w.sts_curve(-0.5, 0.5, 40, settle_s=0.005, integ_s=0.005, backward=True)
        if cur["jump"]:
            hit = cur
            if base is not None:
                break
        elif base is None:
            base = cur
    assert hit is not None and base is not None, "no jump and no jump-free sweep in 40 sweeps"
    d = hit["df"] - base["df"]
    c = d[-1]
    assert 0.2 <= abs(c) <= 1.0 and d[0] == 0.0 and np.allclose(d[d != 0], c)
    assert np.allclose(hit["df_bwd"] - base["df_bwd"], c)        # the whole retrace carries the step


def test_a_sweep_pressed_into_the_surface_is_a_contact_and_pokes_the_tip(tmp_path):
    w = ready(tmp_path)
    n_events = len(w.tip.events)
    cur = w.sts_curve(-0.3, 0.3, 40, z_offset_m=-0.5e-9, settle_s=0.005, integ_s=0.005, backward=True)
    assert w.events[-1]["contact"] is True
    assert np.all(cur["df"] >= 50.0) and np.all(cur["df_bwd"] >= 50.0)
    assert np.allclose(cur["amp"], 0.05 * 50e-12)
    assert len(w.tip.events) > n_events and w.tip.events[n_events].kind == "poke"


def test_a_retrace_moves_no_draw_of_the_next_sweep(tmp_path, monkeypatch):
    """The retrace has its own generator: two worlds of one seed, one with the retrace's draws removed,
    take the same second sweep. Builds two worlds, so it is run on the cluster."""
    for sub in ("a", "b"):                               # each world writes its scenario file in its own folder
        (tmp_path / sub).mkdir()
    a = ready(tmp_path / "a", seed=2)
    b = ready(tmp_path / "b", seed=2)

    def no_draws(*args, **kw):
        n = len(args[0])
        out = {"i_bwd": np.zeros(n), "didv_bwd": np.zeros(n)}
        if args[11]:                                     # osc
            out["df_bwd"] = np.zeros(n)
        return out

    monkeypatch.setattr(b, "_sts_backward", no_draws)
    for w in (a, b):
        w.sts_curve(-0.5, 0.5, 50, settle_s=0.005, integ_s=0.005, backward=True)
    sa = a.sts_curve(-0.5, 0.5, 50, settle_s=0.005, integ_s=0.005, backward=True)
    sb = b.sts_curve(-0.5, 0.5, 50, settle_s=0.005, integ_s=0.005, backward=True)
    for k in ("v", "i", "didv", "df", "amp"):
        assert np.array_equal(sa[k], sb[k]), k


def test_nothing_true_reaches_what_the_agent_sees(tmp_path):
    """The spectrum observation, the action's reply, info and the .dat file carry no key or word of
    the hidden quantities (the gap, the work function, the contact potential, the NaCl block)."""
    sc = Scenario.load(kpfm_scenario(tmp_path, paper=True))
    inst = Instrument(sc, 0, tmp_path / "out")
    inst.act("wait", seconds=3.0)
    reply = inst.act("sts", v_start=-0.4, v_end=0.4, points=30, backward=True)
    spec = inst.spectrum(reply["spectrum"])
    keys = list(spec)
    assert {"df", "amp", "i_bwd", "didv_bwd", "df_bwd"} <= set(spec)
    assert keys[-1] == "t_s" and keys[keys.index("didv") + 1] == "df"
    text = Path(inst.world.dats_saved[-1]).read_text(encoding="ascii").lower()
    blob = " ".join([text, " ".join(keys), " ".join(reply), str(reply), str(inst.info())]).lower()
    for word in ("gap", "wf_", "work function", "workfunction", "dphi", "coverage", "v_star", "vstar", "dfstar", "curv_model", "nacl", "kpfm"):
        assert word not in blob, word
    assert inst.info()["qplus"]["pll_bandwidth_hz"] == 10.0
    assert "oc m1 freq. shift [bwd] (hz)" in text and "oc d1 amplitude (m)" in text
    # the ledger side does hold the truth
    assert any("gap_m" in e for e in inst.world.events if e["kind"] == "sts")


def test_the_model_truth_in_the_event_matches_a_noiseless_unlagged_sweep_and_stays_out_of_sight(tmp_path):
    w = ready(tmp_path, noiseless=True)
    w.pll.phas_bw_hz = 1.0e9                              # tau -> 0: no lag
    cur = w.sts_curve(-0.6, 0.6, 61, settle_s=0.005, integ_s=0.005, backward=False)
    ev = w.events[-1]
    assert list(ev)[-4] == "gap_m"
    assert ev["vstar_model_v"] == pytest.approx(-w.tip.wf_offset_ev, rel=1e-9)
    c = np.polyfit(cur["v"], cur["df"], 2)
    assert 2 * c[0] / 2 == pytest.approx(ev["curv_model_hz_v2"], rel=1e-6)
    assert np.polyval(c, -c[1] / (2 * c[0])) == pytest.approx(ev["dfstar_model_hz"], rel=1e-6, abs=1e-9)
    assert -c[1] / (2 * c[0]) == pytest.approx(ev["vstar_model_v"], abs=1e-6)
    w.pll.set_output(False, w.clock.wall())
    w.sts_curve(-0.6, 0.6, 20, settle_s=0.005, integ_s=0.005)
    assert "vstar_model_v" not in w.events[-1]            # no oscillation, no Δf, no model truth


def test_a_contact_sweep_schedules_the_loops_transient_when_feedback_is_on(tmp_path):
    w = ready(tmp_path)
    assert w.zctrl.on
    w.transients.clear()
    w.sts_curve(-0.3, 0.3, 40, z_offset_m=-0.5e-9, settle_s=0.005, integ_s=0.005)
    assert [t.label for t in w.transients].count("sts_contact") == 1
    w.zctrl.on = False
    w.transients.clear()
    w.sts_curve(-0.3, 0.3, 40, z_offset_m=-0.5e-9, settle_s=0.005, integ_s=0.005)
    assert all(t.label != "sts_contact" for t in w.transients)
