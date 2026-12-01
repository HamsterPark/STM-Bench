"""The contact-potential map under the tip and its kernel averaging (quadrature over each sphere's
footprint, with the film's dielectric). Pure model tests, plus one world over real islands."""
from __future__ import annotations

import math

import numpy as np
import pytest

from stmsim.physics.electrostatics import (ElectrostaticModel, IslandCpd, KpfmParams, df_parabola,
                                           expected_kelvin)
from stmsim.physics.forces import ForceLaw, ForceParams
from tests.test_kpfm_world import build

F0, K, A = 30000.0, 1800.0, 50e-12
VB, DPHI, COV = -0.10, 0.9, 0.2


def _chi(kind):
    if kind == "metal":
        return lambda x, y: np.zeros_like(np.asarray(x, float))
    if kind == "film":
        return lambda x, y: np.ones_like(np.asarray(x, float))
    return kind                                                # a callable


def _island(half_m=25e-9):
    """A square film of side 2 half_m centred on the origin, with the layout's smooth edge."""
    def chi(x, y):
        s = lambda t: 1.0 / (1.0 + np.exp(-np.clip(t / 0.3e-9, -60, 60)))
        x, y = np.asarray(x, float), np.asarray(y, float)
        return s(half_m - np.abs(x)) * s(half_m - np.abs(y))
    return chi


def _model(chi, radius=4e-9, hp=5e-9, eps_r=5.9, apex_xy=((0.0, 0.0),), apexes=((0.0, 1.0),), shift=0.0, cov=COV):
    p = KpfmParams(tip_wf_offset_ev=-VB, tip_protrusion_m=hp)
    cpd = IslandCpd(chi_fn=_chi(chi), apex_xy=apex_xy, vstar_bare_v=VB, dphi_v=DPHI, coverage=cov,
                    thickness_m=0.564e-9, eps_r=eps_r, shift_m=shift)
    return ElectrostaticModel(p, radius, 0.3e-9, apexes, cpd=cpd)


def _vertex(m, z_close=0.3e-9):
    return float(df_parabola(m, None, np.array([z_close]), A, F0, K)["vertex"][0])


def test_over_bare_metal_the_quadrature_reproduces_the_closed_forms():
    for radius in (2e-9, 4e-9):
        m = _model("metal", radius=radius)
        m1 = ElectrostaticModel(m.p, radius, 0.3e-9)             # the closed forms of milestone 1
        d = np.array([0.5e-9, 0.8e-9, 1.5e-9, 3e-9])
        quad, closed = m.moments_by_piece(d), m1.c_prime(d)
        for k in (0, 2):                                         # the apex sphere and the body
            assert quad[k][0] == pytest.approx(closed[k], rel=1e-3)
        assert quad[1][0] == pytest.approx(closed[1], rel=1e-12)  # the cone is the same function


def test_a_world_without_islands_keeps_the_closed_forms(tmp_path):
    w = build(tmp_path)
    assert w.electrostatic_model().cpd is None


def test_far_from_any_film_the_vertex_is_minus_the_tip_offset_when_nothing_is_averaged_in():
    m = _model("metal", cov=0.0)
    assert _vertex(m) == pytest.approx(VB, abs=1e-12)
    assert expected_kelvin(m, None, None, 0.3e-9, A, F0, K)[0] == pytest.approx(VB, abs=1e-12)


def test_the_cone_averages_the_whole_sites_coverage_into_the_vertex_even_far_from_a_film():
    """Task-sheet deviation: the cone sees a wide average, so over bare metal the vertex is lower than
    -wf_offset by dphi * coverage * (the cone's share of the curvature), about 10 mV at 20 % coverage."""
    m = _model("metal")
    d = np.array([0.6e-9])
    m0 = [float(p[0][0]) for p in m.moments_by_piece(d)]
    w_cone = m0[1] / sum(m0)
    m0_, m1_, _ = m.moments(d)
    assert float(m1_[0] / m0_[0]) == pytest.approx(VB - DPHI * COV * w_cone, rel=1e-9)
    assert VB - 0.02 < _vertex(m) < VB


def test_over_a_big_film_close_in_the_vertex_is_the_footprint_average_of_the_drop():
    m = _model("film", shift=0.3e-9)
    d = np.array([0.6e-9])
    parts = m.moments_by_piece(d)
    m0 = [float(p[0][0]) for p in parts]
    tot = sum(m0)
    w_tip, w_cone, w_body = (x / tot for x in m0)
    assert w_tip > 0.1                                           # the apex has a real share even of C' (more of its gradient)
    # the apex and body sit on the film, the cone sees only the coverage
    expect = VB - DPHI * (w_tip + w_body + w_cone * COV)
    m0_, m1_, _ = m.moments(d)
    assert float(m1_[0] / m0_[0]) == pytest.approx(expect, rel=1e-9)
    v = _vertex(m, 0.3e-9)
    assert VB - DPHI < v < VB - DPHI * (w_tip - 0.1)             # a Δf-weighted vertex, near the same value


def test_lifting_the_tip_shrinks_the_difference_between_the_film_and_the_metal():
    # a 50 nm island: the apex sits on it, the 145 nm body sees it only in part. z is measured from the
    # apparent surface, 0.264 nm below the film's top, so the closest gap to the film is z - 0.264 nm
    film, metal = _model(_island(), shift=0.3e-9), _model("metal")
    zs = (0.6e-9, 0.7e-9, 0.9e-9, 1.3e-9, 2.0e-9, 3.0e-9)
    diffs = [abs(_vertex(film, z) - _vertex(metal, z)) for z in zs]
    assert all(b < a for a, b in zip(diffs, diffs[1:])), diffs
    assert diffs[0] > 1.5 * diffs[-1]


def test_the_film_dielectric_makes_the_curvature_a_little_larger_on_the_film():
    with_diel = _model("film", eps_r=5.9, shift=0.3e-9)
    without = _model("film", eps_r=1.0, shift=0.3e-9)            # film_gap = 0: no dielectric effect
    z = np.array([0.7e-9])                                       # 0.44 nm above the film's top
    d0_a = float(df_parabola(with_diel, None, z, 1e-14, F0, K)["d0"][0])
    d0_b = float(df_parabola(without, None, z, 1e-14, F0, K)["d0"][0])
    assert d0_a < d0_b < 0                                       # more negative = larger curvature
    assert 1.0 < d0_a / d0_b < 1.6


def test_a_double_tip_over_the_edge_gives_a_value_between_the_two():
    step = lambda x, y: 1.0 / (1.0 + np.exp(-np.clip(np.asarray(x, float) / 0.3e-9, -60, 60)))   # film at x > 0
    two = ((0.0, 1.0), (-0.2354e-9, 0.7))
    both_on = _vertex(_model("film", apexes=two, apex_xy=((15e-9, 0.0), (20e-9, 0.0))))
    both_off = _vertex(_model("metal", apexes=two, apex_xy=((-15e-9, 0.0), (-20e-9, 0.0))))
    split = _vertex(_model(step, apexes=two, apex_xy=((15e-9, 0.0), (-20e-9, 0.0))))
    assert both_on < split < both_off


def test_the_apparent_height_shift_moves_the_distance_to_the_metal_plane():
    flat, lifted = _model("film", shift=0.0), _model("film", shift=0.3e-9)
    d = np.array([0.6e-9])
    assert abs(lifted.moments(d)[0][0]) < abs(flat.moments(d)[0][0])        # the metal is further away


def test_over_real_islands_the_world_sees_the_drop_shrink_with_height(tmp_path):
    w = build(tmp_path, nacl=True)
    lay = w.surface.nacl_layout()
    i = int(np.argmax(lay.len_a * lay.len_b))
    ox, oy, _ = w.drift_offset(w.clock.sim())
    dphi = float(w.kpfm.dphi_nacl_ev)

    def v_at(x, y, gap):
        w.tip_x, w.tip_y = x - ox, y - oy
        return w.expected_kelvin_now(gap, A)[0]

    # a bare spot: no film within 30 nm
    g = np.linspace(-30e-9, 30e-9, 9)
    gx, gy = np.meshgrid(g, g)
    xb = yb = None
    for r in range(0, 1400, 20):
        for ang in np.linspace(0, 2 * math.pi, 24, endpoint=False):
            x, y = r * 1e-9 * math.cos(ang), r * 1e-9 * math.sin(ang)
            if np.all(lay.chi(x + gx, y + gy) < 1e-9):
                xb, yb = x, y
                break
        if xb is not None:
            break
    assert xb is not None
    on = [v_at(float(lay.cx[i]), float(lay.cy[i]), gap) for gap in (0.6e-9, 1.0e-9, 2.0e-9)]
    off = [v_at(xb, yb, gap) for gap in (0.6e-9, 1.0e-9, 2.0e-9)]
    # over bare metal V* is the tip's own, lowered a little by the cone's coverage average and by islands
    # in the body's footprint, never raised
    assert all(w.vstar_bare_v() - dphi < o <= w.vstar_bare_v() for o in off)
    diffs = [a - b for a, b in zip(on, off)]
    assert all(-dphi < d < 0 for d in diffs)
    assert diffs[0] < diffs[1] < diffs[2] < 0                    # the drop shrinks as the tip is lifted
