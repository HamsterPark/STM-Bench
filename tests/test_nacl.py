"""NaCl islands: the layout, the smooth indicator, how they image and tunnel, and the forces over them.
One small world per test."""
from __future__ import annotations

import math

import numpy as np
import pytest

from stmsim.physics.forces import ForceLaw, ForceParams, morse_force, vdw_force
from stmsim.physics.nacl import IslandForceLaw, NaClLayout, NaClParams
from stmsim.physics.tip import Apex, Tip
from tests.test_kpfm_world import build


def _big_island(w):
    lay = w.surface.nacl_layout()
    i = int(np.argmax(lay.len_a * lay.len_b))
    return lay, i


def _bare_spot(w, lay, near=(0.0, 0.0)):
    """A sample point with no film within 30 nm of it (a 9 x 9 grid of the indicator is zero)."""
    g = np.linspace(-30e-9, 30e-9, 9)
    gx, gy = np.meshgrid(g, g)
    for r in range(0, 1400, 20):
        for ang in np.linspace(0, 2 * math.pi, 24, endpoint=False):
            x, y = near[0] + r * 1e-9 * math.cos(ang), near[1] + r * 1e-9 * math.sin(ang)
            if np.all(lay.chi(x + gx, y + gy) < 1e-9):
                return x, y
    raise AssertionError("no bare spot")


def test_the_parameters_have_their_sources_and_validate():
    p = NaClParams.from_yaml({})
    assert p.thickness_m == pytest.approx(0.564e-9) and p.eps_r == 5.9
    assert p.h_app_m(0.1) == pytest.approx(0.30e-9)
    assert p.h_app_m(-4.0) == pytest.approx(0.30e-9) and p.h_app_m(-9.0) == pytest.approx(0.30e-9)
    assert p.h_app_m(2.0) == pytest.approx(0.38e-9) and p.h_app_m(3.0) == pytest.approx(0.50e-9)
    assert p.h_app_m(4.0) == pytest.approx(0.90e-9) and p.h_app_m(9.0) == pytest.approx(0.90e-9)
    with pytest.raises(ValueError, match="unknown"):
        NaClParams.from_yaml({"typo": 1})
    with pytest.raises(ValueError, match="aspect"):
        NaClParams.from_yaml({"aspect": [2, 1]})


def test_the_layout_is_fixed_by_the_site_seed_and_differs_between_sites():
    p = NaClParams()
    a, b, c = (NaClLayout(s, p, 0.25, 3e-6) for s in (11, 11, 12))
    assert a.n == b.n and np.array_equal(a.cx, b.cx) and np.array_equal(a.phi, b.phi)
    assert a.n != c.n or not np.array_equal(a.cx, c.cx)
    # the number follows the coverage: 0.25 of 9 um^2 with a mean island of ~1500 nm^2
    assert 1000 < a.n < 2200


def test_without_a_nacl_block_no_stream_is_made_and_no_layout_is_built(tmp_path, monkeypatch):
    seen = []
    real = np.random.default_rng

    def spy(seed=None):
        seen.append(seed)
        return real(seed)

    monkeypatch.setattr(np.random, "default_rng", spy)
    w = build(tmp_path)
    w.surface_height_here()
    w.truth()
    assert w.surface.nacl is None and w.surface.site.nacl_layout is None
    assert not any(isinstance(s, (list, tuple)) and len(s) > 1 and s[1] == 0xC1A1 for s in seen)
    assert "nacl" not in w.truth()["kpfm"]


def test_the_indicator_is_smooth_between_zero_and_one_and_a_union(tmp_path):
    lay = NaClLayout(5, NaClParams(), 0.25, 3e-6)
    i = int(np.argmax(lay.len_a * lay.len_b))
    # across the middle of the biggest island, along its axis
    t = np.linspace(-0.5 * lay.len_a[i] - 3e-9, 0.5 * lay.len_a[i] + 3e-9, 4001)
    x = lay.cx[i] + t * math.cos(lay.phi[i])
    y = lay.cy[i] + t * math.sin(lay.phi[i])
    chi = lay.chi(x, y)
    assert chi.min() >= 0.0 and chi.max() <= 1.0
    assert chi[len(chi) // 2] > 0.99
    d = np.diff(chi[: len(chi) // 2])                       # the left edge only (islands may overlap on the right)
    assert np.all(d >= -0.02) and chi[0] < 0.5              # rises through the edge, no jump
    assert np.max(np.abs(np.diff(chi))) < 0.1               # smooth on a 3 nm / 4000 grid
    # two overlapping islands give the union, never more than 1
    assert lay.chi(np.array([lay.cx[i]]), np.array([lay.cy[i]]))[0] <= 1.0


def test_the_realised_coverage_is_a_little_below_the_target():
    lay = NaClLayout(7, NaClParams(), 0.25, 3e-6)
    cov = lay.coverage_realised()
    assert 0.15 < cov < 0.25                                  # union of overlapping islands (Boolean model: ~0.22)


def test_height_parts_is_bitwise_what_it_was_without_islands(tmp_path):
    w = build(tmp_path)
    x = np.linspace(-5e-9, 5e-9, 41)
    y = np.linspace(-2e-9, 3e-9, 41)
    tip = w.tip
    smooth, _ = tip.height_parts(w.surface, x, y, w.kappa_m(), bias_v=0.1)
    assert np.array_equal(smooth, w.surface.height_smooth(x, y) + tip.apexes[0].dz + tip.length_m)
    tip.apexes = [Apex(0.0, 0.0, 0.0, 1.0), Apex(1.5e-9, 0.5e-9, -0.2354e-9, 0.6)]
    two, _ = tip.height_parts(w.surface, x, y, w.kappa_m(), bias_v=0.1)
    hs = np.stack([w.surface.height_smooth(x + a.dx, y + a.dy) + a.dz for a in tip.apexes])
    hmax = hs.max(axis=0)
    ws = np.array([a.w for a in tip.apexes])[:, None]
    k = w.kappa_m()
    assert np.array_equal(two, hmax + np.log(np.sum(ws * np.exp(2 * k * (hs - hmax)), axis=0)) / (2 * k) + tip.length_m)


def test_at_constant_current_the_island_is_about_h_app_higher_and_at_fixed_height_it_is_a_current_rise(tmp_path):
    w = build(tmp_path, nacl=True)
    lay, i = _big_island(w)
    xb, yb = _bare_spot(w, lay)
    ox, oy, _ = w.drift_offset(w.clock.sim())

    def put(x, y):
        w.tip_x, w.tip_y = x - ox, y - oy

    put(xb, yb)
    z_metal = w.achievable_z_tip()
    put(float(lay.cx[i]), float(lay.cy[i]))
    z_film = w.achievable_z_tip()
    # the film adds h_app (0.30 nm at 0.1 V) to whatever the metal terraces under the two points differ by
    steps = float(w.surface.height_smooth(np.array([lay.cx[i]]), np.array([lay.cy[i]]))[0]
                  - w.surface.height_smooth(np.array([xb]), np.array([yb]))[0])
    assert z_film - z_metal - steps == pytest.approx(0.30e-9, abs=0.02e-9)
    # at one fixed height (feedback off) the gap is measured from the apparent surface, which the film raises
    # by h_app: the gap is h_app smaller than over the same spot without the film and the current larger,
    # by exp(2 kappa h_app). (The task sheet expected the opposite sign; a protruding film is bright at
    # constant height. See the M2 report.)
    w.zctrl.on = False
    w.tip.apexes = [Apex(0.0, 0.0, 0.0, 1.0)]
    i_film = abs(w._dc_current())
    islands, w.surface.nacl = w.surface.nacl, None
    i_bare = abs(w._dc_current())
    w.surface.nacl = islands
    assert i_film > i_bare
    assert i_film / i_bare == pytest.approx(math.exp(2 * w.kappa_m() * 0.30e-9), rel=0.05)


def test_the_truth_reports_the_islands_and_only_there(tmp_path):
    w = build(tmp_path, nacl=True)
    t = w.truth()["kpfm"]["nacl"]
    assert t["n_islands"] > 500 and 0.1 < t["coverage_realised"] <= t["coverage_target"] + 0.05
    assert 0.2 <= t["coverage_target"] <= 0.3 and 0.0 <= t["chi_at_tip"] <= 1.0
    assert t["h_app_nm"] == pytest.approx(0.30) and t["params"]["thickness_nm"] == pytest.approx(0.564)
    assert list(w.truth()["kpfm"])[-1] == "nacl"


def test_the_force_law_over_a_film_measures_from_the_planes_it_names():
    base = ForceLaw(ForceParams(), radius_m=4e-9, w_lat=1.0, bump_m=0.0)
    z = np.array([0.4e-9, 0.7e-9, 1.2e-9])
    # off the film: exactly the base law
    assert np.array_equal(IslandForceLaw(base, 0.0, 0.3e-9, 0.564e-9).F(z), base.F(z))
    p = base.p
    on = IslandForceLaw(base, 1.0, 0.30e-9, 0.564e-9)
    expect = (vdw_force(z + 0.30e-9, p.hamaker_j, 4e-9, p.z0_m)
              + morse_force(z - (0.564e-9 - 0.30e-9), p.D_e_j, p.a_per_m, p.z_e_m))
    assert np.allclose(on.F(z), expect, rtol=1e-12)


def test_the_force_law_of_the_world_over_a_film_has_the_planes_shifted(tmp_path):
    w = build(tmp_path, nacl=True)
    lay, i = _big_island(w)
    ox, oy, _ = w.drift_offset(w.clock.sim())
    w.tip_x, w.tip_y = float(lay.cx[i]) - ox, float(lay.cy[i]) - oy
    xb, yb = _bare_spot(w, lay)
    on = w.force_law_here()
    w.tip_x, w.tip_y = xb - ox, yb - oy
    off = w.force_law_here()
    assert on.base.base.shift_vdw_m == pytest.approx(0.30e-9, rel=1e-3)
    assert on.base.protrusion_m == pytest.approx(w.kpfm.tip_protrusion_m + 0.30e-9, rel=1e-3)
    assert off.base.base.shift_vdw_m == 0.0 and off.base.base.shift_short_m == 0.0     # bare metal: no shift


def test_a_scan_across_an_island_edge_images_the_step(tmp_path):
    """A constant-current frame centred on the end of the biggest island (the renderer reaches the
    islands through Tip.height_parts). The frame shows the film's step as well as the terraces' own."""
    from stmbench.instrument import Instrument
    from stmsim.scenario import Scenario
    from tests.test_kpfm_world import kpfm_scenario

    inst = Instrument(Scenario.load(kpfm_scenario(tmp_path, paper=True, nacl=True)), 0, tmp_path / "o")
    w = inst.world
    lay = w.surface.nacl_layout()
    i = int(np.argmin(np.hypot(lay.cx, lay.cy) + 1e3 * (lay.len_a < 25e-9)))     # the nearest island of some size
    ex = float(lay.cx[i] + 0.5 * lay.len_a[i] * math.cos(lay.phi[i]))
    ey = float(lay.cy[i] + 0.5 * lay.len_a[i] * math.sin(lay.phi[i]))
    assert max(abs(ex), abs(ey)) < 0.45 * w.rig.xy_range_m[0], "the nearest island is out of the piezo's reach"
    inst.act("move_tip", x_nm=ex * 1e9, y_nm=ey * 1e9)
    fr = inst.act("scan", center_x_nm=ex * 1e9, center_y_nm=ey * 1e9, size_nm=30.0, pixels=48, line_time_s=0.05)["frame"]
    z = inst.frame(fr)["array"]
    assert np.all(np.isfinite(z)) and np.ptp(z) > 0.2e-9


def test_a_move_across_an_island_edge_shows_the_step_in_the_trace(tmp_path):
    """Moves are traced through a path surface (trace._PathSurface), not the surface itself: it must carry
    the islands. Feedback on, a move from bare metal onto the film: z_abs rises by h_app (0.30 nm at
    0.1 V) on top of whatever the terraces between the two points do."""
    from stmbench.instrument import Instrument
    from stmsim.scenario import Scenario
    from tests.test_kpfm_world import kpfm_scenario

    inst = Instrument(Scenario.load(kpfm_scenario(tmp_path, paper=True, nacl=True)), 0, tmp_path / "o")
    w = inst.world
    lay = w.surface.nacl_layout()
    ox, oy, _ = w.drift_offset(w.clock.sim())
    reach = 0.4 * w.rig.xy_range_m[0]
    found = None
    for i in np.argsort(np.hypot(lay.cx, lay.cy)):
        if lay.len_a[i] < 25e-9 or np.hypot(lay.cx[i], lay.cy[i]) > reach:
            continue
        c, s = math.cos(lay.phi[i]), math.sin(lay.phi[i])
        out_ = (lay.cx[i] + (0.5 * lay.len_a[i] + 6e-9) * c, lay.cy[i] + (0.5 * lay.len_a[i] + 6e-9) * s)
        in_ = (lay.cx[i] + (0.5 * lay.len_a[i] - 6e-9) * c, lay.cy[i] + (0.5 * lay.len_a[i] - 6e-9) * s)
        if lay.chi(np.array([out_[0]]), np.array([out_[1]]))[0] < 1e-6 and lay.chi(np.array([in_[0]]), np.array([in_[1]]))[0] > 0.99:
            found = (out_, in_)
            break
    assert found, "no island end with bare metal outside and film inside"
    (x0, y0), (x1, y1) = found
    inst.act("move_tip", x_nm=(x0 - ox) * 1e9, y_nm=(y0 - oy) * 1e9)
    r = inst.act("move_tip", x_nm=(x1 - ox) * 1e9, y_nm=(y1 - oy) * 1e9, speed_nm_s=1.0)
    tr = inst.spectrum(r["trace"])
    assert tr["feedback"]
    smooth = w.surface.height_smooth
    terraces = float(smooth(np.array([x1]), np.array([y1]))[0] - smooth(np.array([x0]), np.array([y0]))[0])
    step = float(np.mean(tr["z_abs"][-5:]) - np.mean(tr["z_abs"][:5])) - terraces
    assert step == pytest.approx(0.30e-9, abs=0.04e-9)
