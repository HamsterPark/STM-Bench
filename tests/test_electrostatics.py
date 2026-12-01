"""The electrostatic force model and the PLL lag: pure functions, no world."""
from __future__ import annotations

import math

import numpy as np
import pytest

from stmsim.physics.electrostatics import (EPS0, ElectrostaticLaw, ElectrostaticModel, KpfmParams,
                                           c_background, c_cone, c_sphere, df_parabola, pll_lag)
from stmsim.physics.forces import ForceLaw, ForceParams, delta_f

TH = math.radians(15.0)
F0, K = 30000.0, 1800.0


def _model(radius=2e-9, apexes=((0.0, 1.0),), **kw):
    return ElectrostaticModel(KpfmParams(tip_wf_offset_ev=0.1, **kw), radius, 0.3e-9, apexes)


def test_sphere_tends_to_minus_two_pi_eps0_r_over_d_for_d_much_smaller_than_r():
    R, d = 1.0e-6, 0.1e-9
    assert c_sphere(d, R, TH) == pytest.approx(-2 * math.pi * EPS0 * R / d, rel=1e-3)
    # and the truncation only ever lowers the magnitude
    assert abs(c_sphere(0.6e-9, 2e-9, TH)) < 2 * math.pi * EPS0 * 2e-9 / 0.6e-9


def test_cone_at_one_point_matches_a_hand_calculation():
    """R = 2 nm, theta = 15 deg, H = 10 um, d = 0.6 nm.
    zeta = 0.6 + 2 (1 - sin 15) = 2.0824 nm; ln(H/zeta) = 8.4768; R cos^2/(sin zeta) = 3.463;
    bracket = 10.94; K^2 = 1/ln^2(tan 7.5 deg) = 0.2432; 2 pi eps0 = 5.563e-11 F/m
    -> C' = -1.480e-10 F/m."""
    assert c_cone(0.6e-9, 2e-9, TH, 10e-6) == pytest.approx(-1.4803e-10, rel=2e-3)


def test_the_background_is_a_constant_curvature_and_negative_at_small_d():
    assert c_background(0.5e-9, 0.015) < 0
    d = np.array([0.4e-9, 0.9e-9])
    assert np.diff(c_background(d, 0.015))[0] == pytest.approx(0.015 * 0.5e-9)


def test_a_receded_second_apex_adds_its_weighted_sphere_term():
    one = _model().c_prime(0.6e-9)[0]
    two = _model(apexes=((0.0, 1.0), (-0.2354e-9, 0.5))).c_prime(0.6e-9)[0]
    extra = 0.5 * c_sphere(0.6e-9 + 0.2354e-9, 2e-9, TH)
    assert two == pytest.approx(one + extra, rel=1e-12)


def test_the_moments_reduce_to_a_plain_parabola_for_one_vstar():
    m = _model()
    d = np.array([0.5e-9, 0.8e-9])
    m0, m1, m2 = m.moments(d, -0.1)
    assert m1 == pytest.approx(-0.1 * m0) and m2 == pytest.approx(0.01 * m0)
    for v in (-0.5, 0.0, 0.3):
        assert m.force(d - m.z0_m, v, -0.1) == pytest.approx(0.5 * m0 * (v + 0.1) ** 2)


def test_small_amplitude_curvature_is_minus_f0_over_4k_times_c_second():
    m = _model()
    z = np.array([0.3e-9])
    r = df_parabola(m, -0.1, z, 1e-14, F0, K)
    d, h = 0.6e-9, 1e-13
    c2 = sum((a - b) for a, b in zip(m.c_prime(d + h), m.c_prime(d - h))) / (2 * h)
    assert float(r["d0"][0]) == pytest.approx(-F0 / (4 * K) * float(c2), rel=0.01)


def test_the_vertex_is_vstar_for_a_uniform_contact_potential_at_any_amplitude():
    m = _model()
    for vs in (-0.21, 0.0, 0.17):
        for amp in (1e-14, 20e-12, 100e-12):
            r = df_parabola(m, vs, np.array([0.25e-9, 0.6e-9]), amp, F0, K)
            assert r["vertex"] == pytest.approx([vs, vs], abs=1e-9)


def test_delta_f_through_the_law_is_the_parabola_the_coefficients_describe():
    m = _model()
    base = ForceLaw(ForceParams(), radius_m=2e-9, w_lat=0.0)
    z, amp, vs = np.array([0.3e-9]), 50e-12, [0.2, -0.1, -0.1]     # the sphere sees another V*
    r = df_parabola(m, vs, z, amp, F0, K)
    base_df = float(delta_f(base.F, z, amp, F0, K)[0])
    for v in (-0.6, -0.1, 0.0, 0.4, 0.9):
        direct = float(delta_f(ElectrostaticLaw(base, m, v, vs).F, z, amp, F0, K)[0])
        parab = base_df + float(r["d0"][0]) * v * v - 2 * float(r["d1"][0]) * v + float(r["d2"][0])
        assert direct == pytest.approx(parab, rel=1e-9, abs=1e-9)
    # a vertex between the pieces' potentials, pulled toward the dominant (cone) term
    assert -0.1 < float(r["vertex"][0]) < 0.2


def test_magnitude_of_the_curvature_for_an_r_2nm_tip_at_0p3nm_closest_approach():
    """FEASIBILITY 2.1: R = 2 nm, d = 0.6 nm, f0 = 30 kHz, k = 1800 N/m, sphere alone, untruncated:
    -f0/(4k) * 2 pi eps0 R / d^2 = -1.29 Hz/V^2 (the table's 1.3). The truncated sphere is 15 % lower
    and the cone and background make up the difference in the full model."""
    assert -F0 / (4 * K) * 2 * math.pi * EPS0 * 2e-9 / 0.6e-9 ** 2 == pytest.approx(-1.29, abs=0.01)
    r = df_parabola(_model(), 0.0, np.array([0.3e-9]), 1e-14, F0, K)
    assert -1.5 < float(r["d0"][0]) < -1.0


def test_from_yaml_reads_units_rejects_unknown_keys_and_needs_the_offset():
    p = KpfmParams.from_yaml({"tip_wf_offset_ev": 0.05, "cone_half_angle_deg": 20.0, "cone_length_um": 5.0,
                              "pll_bandwidth_hz": 8.0, "tip_wf_range_ev": [-0.2, 0.2]})
    assert p.cone_half_angle_rad == pytest.approx(math.radians(20.0)) and p.cone_length_m == pytest.approx(5e-6)
    assert p.tip_wf_range_ev == (-0.2, 0.2) and p.pll_bandwidth_hz == 8.0
    assert p.as_truth()["cone_half_angle_deg"] == pytest.approx(20.0)
    with pytest.raises(ValueError, match="unknown"):
        KpfmParams.from_yaml({"tip_wf_offset_ev": 0.0, "typo": 1})
    with pytest.raises(ValueError, match="tip_wf_offset_ev"):
        KpfmParams.from_yaml({})


# -- the PLL lag ---------------------------------------------------------------------------------
def _ode_reference(x, settle, integ, tau, y0, sub=4000):
    """Integrate dy/dt = (x - y)/tau by RK4 and average the window by Simpson, point by point."""
    out, y = [], y0
    T = settle + integ
    dt = T / sub
    n_settle = int(round(settle / dt))
    for xk in x:
        ys = [y]
        for _ in range(sub):
            f = lambda yy: (xk - yy) / tau
            k1 = f(y)
            k2 = f(y + 0.5 * dt * k1)
            k3 = f(y + 0.5 * dt * k2)
            k4 = f(y + dt * k3)
            y += dt * (k1 + 2 * k2 + 2 * k3 + k4) / 6.0
            ys.append(y)
        ys = np.array(ys)
        if integ > 0:
            w = ys[n_settle:]
            m = len(w) - 1
            assert m % 2 == 0
            out.append((w[0] + w[-1] + 4 * w[1:-1:2].sum() + 2 * w[2:-1:2].sum()) / (3 * m))
        else:
            out.append(ys[n_settle])
    return np.array(out), y


@pytest.mark.parametrize("settle,integ", [(0.005, 0.005), (0.02, 0.0), (0.0, 0.03), (0.01, 0.04)])
def test_the_closed_form_matches_a_fine_integration_of_the_ode(settle, integ):
    tau = 1.0 / (2 * math.pi * 10.0)
    x = np.array([0.0, 1.0, 1.0, -0.5, 0.3, 0.9])
    got, y_end = pll_lag(x, settle, integ, tau, 0.0)
    ref, y_ref = _ode_reference(x, settle, integ, tau, 0.0)
    assert np.max(np.abs(got - ref)) <= 1e-6
    assert y_end == pytest.approx(y_ref, abs=1e-6)


def test_no_lag_returns_the_input_and_no_state_is_lost_between_calls():
    x = np.linspace(0, 1, 7)
    got, y = pll_lag(x, 0.01, 0.01, 0.0, 0.3)
    assert np.array_equal(got, x) and y == 1.0
    tau = 0.016
    whole, y_all = pll_lag(x, 0.01, 0.01, tau, 0.0)
    a, ya = pll_lag(x[:3], 0.01, 0.01, tau, 0.0)
    b, yb = pll_lag(x[3:], 0.01, 0.01, tau, ya)
    assert np.allclose(np.concatenate([a, b]), whole) and yb == pytest.approx(y_all)


def _vertex(x, y):
    c = np.polyfit(x, y, 2)
    return -c[1] / (2 * c[0])


def test_a_steady_sweep_shifts_the_vertex_by_tau_times_the_sweep_rate():
    """A first-order lag of a parabola sampled on a ramp moves its vertex by tau * dV/dt (exact for
    a continuous ramp; the readings here are window means centred on the point, settle = 0)."""
    tau = 1.0 / (2 * math.pi * 10.0)
    integ, n = 0.02, 201
    v = np.linspace(-0.5, 0.5, n)
    rate = (v[1] - v[0]) / integ
    f = -(v - 0.1) ** 2
    r, _ = pll_lag(f, 0.0, integ, tau, f[0])
    assert _vertex(v[40:], r[40:]) - 0.1 == pytest.approx(tau * rate, rel=0.15)


def test_forward_and_backward_averaging_cancels_the_lag_to_below_a_millivolt():
    tau = 1.0 / (2 * math.pi * 10.0)
    settle, integ, n = 0.005, 0.015, 151
    v = np.linspace(-0.5, 0.5, n)
    f = -(v - 0.1) ** 2
    fwd, y = pll_lag(f, settle, integ, tau, f[0])
    bwd_rev, _ = pll_lag(f[::-1], settle, integ, tau, y)       # from v_end back to v_start
    bwd = bwd_rev[::-1]                                         # stored in v order: same index, same bias
    shift_f = _vertex(v, fwd) - 0.1
    shift_b = _vertex(v, bwd) - 0.1
    assert shift_f > 0.003 and shift_b < -0.003                 # each sweep alone is off by several mV (4.4 mV here)
    assert abs(_vertex(v, 0.5 * (fwd + bwd)) - 0.1) < 1e-3


def test_d1_over_d0_is_vstar_to_rounding_for_a_uniform_contact_potential():
    m = _model()
    r = df_parabola(m, -0.123456, np.array([0.3e-9]), 50e-12, F0, K)
    assert float(r["d1"][0] / r["d0"][0]) == pytest.approx(-0.123456, rel=1e-12)


def test_expected_kelvin_gives_the_vertex_the_vertex_shift_and_the_curvature():
    from stmsim.physics.electrostatics import expected_kelvin
    m = _model()
    base = ForceLaw(ForceParams(), radius_m=2e-9, w_lat=0.0)
    z, amp = np.array([0.3e-9]), 50e-12
    vs, dfs, curv = expected_kelvin(m, -0.17, base.F, z, amp, F0, K)
    assert vs == pytest.approx(-0.17, rel=1e-12)
    # the total at the vertex, and the curvature, from Delta f itself
    law = lambda v: float(delta_f(ElectrostaticLaw(base, m, v, -0.17).F, z, amp, F0, K)[0])
    assert dfs == pytest.approx(law(vs), rel=1e-9)
    h = 0.05
    assert curv == pytest.approx((law(vs + h) + law(vs - h) - 2 * law(vs)) / (2 * h * h), rel=1e-6)
    assert curv < 0
