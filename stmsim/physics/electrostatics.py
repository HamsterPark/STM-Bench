"""Electrostatic tip-sample force and what it does to a qPlus sensor's Δf (``electrostatics``).

With a contact potential difference between tip and sample the capacitive force is

    F_el(z, V) = ½ Σ_j C'_j(d) · (V − V*_j)²,        d = z + z0,

a parabola in the sample bias V whose vertex V* is the local contact potential. The sign follows
the sample-bias convention of the rest of the simulator: V* = (φ_sample − φ_tip)/e, so a tip with a
work function ``wf_offset_ev`` above the bare sample puts the vertex at V* = −wf_offset_ev.
``z`` is the closest approach of the oscillating tip (as in :class:`~stmsim.physics.forces.ForceLaw`)
and ``z0`` is the force law's own offset (``ForceParams.z0_m``), which stands for the distance
between the capacitor plane and the atomic cores.

Three capacitive pieces ``j`` carry the force (all C' < 0, i.e. attractive):

* the **sphere** at the apex, a truncated nearest-neighbour approximation (below);
* the **cone** behind it (Hudlet et al., Eur. Phys. J. B 2, 5 (1998)), standing on the body;
* the **body**: a mesoscopic sphere of radius ``body_radius_m`` set back by ``tip_protrusion_m``
  (the tip's sharpness, h_p) behind the apex, so its gap is d + h_p. It replaces the constant-
  curvature background of milestone 1 (gross2009 note 29, CALIBRATION 4.2: the sharper the tip,
  the smaller the background and the larger the shift a charge causes; Fig. 4B needs a strong
  mesoscopic average, CALIBRATION 3.3). The same h_p sets the body's van der Waals force
  (:class:`BodyVdwLaw`), so one parameter fixes both backgrounds.

The force is written through the moments of C'_j(d) and V*_j so that a later milestone can give each
piece its own, distance-dependent V*_j(d) (the sphere averages the local contact potential over its
footprint, the cone and the background see a wide average):

    M0 = Σ C'_j,   M1 = Σ C'_j V*_j,   M2 = Σ C'_j V*_j²,   F_el = ½ (M0 V² − 2 M1 V + M2).

**Δf is exactly a parabola in V.** The large-amplitude integral of
:func:`~stmsim.physics.forces.delta_f` is linear in the force, so with D0, D1, D2 the Δf of the
forces M0/2, M1/2 and M2/2

    Δf(V) = Δf_base + D0·V² − 2·D1·V + D2,        vertex V*_measured = D1 / D0.

(The coefficient convention: D1 is the Δf of the force **M1/2**, so the linear term is −2·D1·V and the
vertex reads D1/D0. With one V* for every piece, D1 = V*·D0 and the vertex is V* exactly.)

The sphere, cone and body constants are modelling assumptions (FEASIBILITY §2.1); h_p is a hidden
draw, calibrated against the curvature and the Fig. 4B differences of Gross et al., Science 324,
1428 (2009).

The PLL's lag is a first-order low-pass of the physical Δf (:func:`pll_lag`), the bandwidth
being a property of the controller (Schuler's thesis, p. 28: ≲ 10 Hz).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Callable, Sequence

import numpy as np

from .forces import delta_f, vdw_force

EPS0 = 8.8541878128e-12             # vacuum permittivity (F/m)


@dataclass(frozen=True)
class KpfmParams:
    """The constants of the electrostatic model; ``from_yaml`` reads ``initial.kpfm`` merged with
    ``hidden.kpfm`` (the draws win). Sources are in the column of the field they belong to."""
    tip_wf_offset_ev: float                                  # hidden draw: φ_tip − φ_bare sample
    #: the tip's sharpness h_p, how far the body sits behind the apex: hidden draw (kpfm.tip_protrusion_nm);
    #: a-priori range 3–7 nm from fits of Gross 2009 Fig. 3 (blunt, ~3.5 nm) and Fig. 4B (sharp, ~6.7 nm)
    tip_protrusion_m: float
    #: modelling assumption: a typical etched-W / PtIr shank is a few-degree to ~15° half-angle cone
    cone_half_angle_rad: float = math.radians(15.0)
    #: modelling assumption: the macroscopic tip length that sets the cone's logarithm
    cone_length_m: float = 10.0e-6
    #: radius of the mesoscopic tip body: modelling assumption (a tip's shank rounds off over ~100 nm)
    body_radius_m: float = 150.0e-9
    #: Schuler's thesis p. 28: the phase-locked loop bandwidth is at most ~10 Hz
    pll_bandwidth_hz: float = 10.0
    #: modelling assumption: the spread of different tips' offsets ("a few hundred mV", Gross 2014)
    tip_wf_range_ev: tuple[float, float] = (-0.3, 0.3)
    #: modelling assumption: how far a local rearrangement of the same apex moves it
    wf_local_max_ev: float = 0.02
    #: species -> shift of V* when that atom is picked up (second phase)
    pickup_vstar_shift_v: dict = field(default_factory=dict)
    dphi_nacl_ev: float = 0.0                                # milestone 2
    nacl_coverage: float = 0.0                               # milestone 2

    _YAML_KEYS = ("cone_half_angle_deg", "cone_length_um", "body_radius_nm", "pll_bandwidth_hz",
                  "tip_wf_offset_ev", "tip_protrusion_nm", "tip_wf_range_ev", "wf_local_max_ev", "pickup_vstar_shift_v",
                  "dphi_nacl_ev", "nacl_coverage")

    @classmethod
    def from_yaml(cls, cfg: dict[str, Any]) -> "KpfmParams":
        unknown = sorted(set(cfg) - set(cls._YAML_KEYS))
        if unknown:
            raise ValueError(f"kpfm: unknown key(s) {unknown} (known: {list(cls._YAML_KEYS)})")
        if "tip_wf_offset_ev" not in cfg:
            raise ValueError("kpfm: tip_wf_offset_ev is missing (a hidden draw or an explicit value)")
        if "tip_protrusion_nm" not in cfg:
            raise ValueError("kpfm: tip_protrusion_nm is missing (a hidden draw or an explicit value)")
        d: dict[str, Any] = {"tip_wf_offset_ev": float(cfg["tip_wf_offset_ev"]),
                             "tip_protrusion_m": float(cfg["tip_protrusion_nm"]) * 1e-9}
        if "body_radius_nm" in cfg:
            d["body_radius_m"] = float(cfg["body_radius_nm"]) * 1e-9
        if "cone_half_angle_deg" in cfg:
            d["cone_half_angle_rad"] = math.radians(float(cfg["cone_half_angle_deg"]))
        if "cone_length_um" in cfg:
            d["cone_length_m"] = float(cfg["cone_length_um"]) * 1e-6
        for k in ("pll_bandwidth_hz", "wf_local_max_ev", "dphi_nacl_ev", "nacl_coverage"):
            if k in cfg:
                d[k] = float(cfg[k])
        if "tip_wf_range_ev" in cfg:
            lo, hi = cfg["tip_wf_range_ev"]
            d["tip_wf_range_ev"] = (float(lo), float(hi))
        if "pickup_vstar_shift_v" in cfg:
            d["pickup_vstar_shift_v"] = {str(k): float(v) for k, v in dict(cfg["pickup_vstar_shift_v"] or {}).items()}
        p = cls(**d)
        if not (0.0 < p.cone_half_angle_rad < math.pi / 2):
            raise ValueError("kpfm: cone_half_angle_deg must be in (0, 90)")
        if p.pll_bandwidth_hz <= 0 or p.cone_length_m <= 0 or p.body_radius_m <= 0 or p.tip_protrusion_m <= 0:
            raise ValueError("kpfm: pll_bandwidth_hz, cone_length_um, body_radius_nm and tip_protrusion_nm "
                             "must be positive")
        if p.tip_wf_range_ev[0] > p.tip_wf_range_ev[1]:
            raise ValueError("kpfm: tip_wf_range_ev must be [lo, hi]")
        return p

    def as_truth(self) -> dict:
        """The constants as plain floats, for ``truth()["kpfm"]["params"]`` (ledger and replay only)."""
        return {"tip_wf_offset_ev": float(self.tip_wf_offset_ev),
                "tip_protrusion_nm": self.tip_protrusion_m * 1e9,
                "body_radius_nm": self.body_radius_m * 1e9,
                "cone_half_angle_deg": math.degrees(self.cone_half_angle_rad),
                "cone_length_um": self.cone_length_m * 1e6,
                "pll_bandwidth_hz": float(self.pll_bandwidth_hz),
                "tip_wf_range_ev": [float(self.tip_wf_range_ev[0]), float(self.tip_wf_range_ev[1])],
                "wf_local_max_ev": float(self.wf_local_max_ev),
                "pickup_vstar_shift_v": {k: float(v) for k, v in self.pickup_vstar_shift_v.items()},
                "dphi_nacl_ev": float(self.dphi_nacl_ev), "nacl_coverage": float(self.nacl_coverage)}


# ── capacitance gradients C'(d) (F/m; negative: the force is attractive) ────────────────────────
def c_sphere(d, radius_m: float, half_angle_rad: float):
    """C' of a sphere of radius R over a plane, nearest-neighbour approximation truncated where the
    sphere meets the cone.

    Every annulus of the sphere acts as a parallel-plate capacitor over its local gap
    g = d + ρ²/(2R); integrating the force of a plate pair from ρ = 0 to ρ_c = R cosθ gives
    C' = −2π ε0 R/d · s/(1+s) with s = R cos²θ / (2d). For d ≪ R this is −2π ε0 R/d."""
    d = np.maximum(np.asarray(d, float), 1e-12)
    s = radius_m * math.cos(half_angle_rad) ** 2 / (2.0 * d)
    return -2.0 * math.pi * EPS0 * radius_m / d * s / (1.0 + s)


def c_cone(d, radius_m: float, half_angle_rad: float, length_m: float):
    """C' of the cone behind the sphere (Hudlet et al. 1998):
    C' = −2π ε0 K² [ln(H/ζ) − 1 + R cos²θ/(sinθ ζ)], ζ = d + R(1 − sinθ), K² = 1/ln²(tan(θ/2))."""
    th = half_angle_rad
    zeta = np.maximum(np.asarray(d, float), 0.0) + radius_m * (1.0 - math.sin(th))
    k2 = 1.0 / math.log(math.tan(th / 2.0)) ** 2
    return -2.0 * math.pi * EPS0 * k2 * (np.log(length_m / zeta) - 1.0
                                         + radius_m * math.cos(th) ** 2 / (math.sin(th) * zeta))


VStar = Any   # a float, or a callable d -> V*(d) for one piece


def _vstar_at(v, d):
    return v(d) if callable(v) else v


class ElectrostaticModel:
    """C'_j(d) of the three pieces for one tip, and the moments of the force.

    ``apexes`` is a sequence of ``(dz, w)``: the leading apex has dz = 0 and w = 1, a secondary
    apex sits ``-dz`` further back (dz ≤ 0) and carries the weight ``w`` of the sphere term; the
    body and the cone belong to the tip as a whole (the cone stands on the body)."""

    def __init__(self, params: KpfmParams, radius_m: float, z0_m: float,
                 apexes: Sequence[tuple[float, float]] = ((0.0, 1.0),)):
        self.p = params
        self.radius_m = float(radius_m)
        self.z0_m = float(z0_m)
        self.apexes = tuple((float(dz), float(w)) for dz, w in apexes)

    def c_prime(self, d):
        """(C'_apex sphere, C'_cone, C'_body sphere) at gap-plus-offset ``d`` (arrays). The body
        and the cone are seen from d + h_p: the body is set back by the tip's protrusion."""
        d = np.asarray(d, float)
        p = self.p
        sph = np.zeros_like(d)
        for dz, w in self.apexes:
            sph = sph + w * c_sphere(d - dz, self.radius_m, p.cone_half_angle_rad)
        db = d + p.tip_protrusion_m
        return (sph,
                c_cone(db, p.body_radius_m, p.cone_half_angle_rad, p.cone_length_m),
                c_sphere(db, p.body_radius_m, p.cone_half_angle_rad))

    def moments(self, d, vstar: VStar | Sequence[VStar]):
        """(M0, M1, M2). ``vstar`` is one V* for every piece, or one entry per piece
        (apex sphere, cone, body sphere), each a float or a callable d -> V*(d)."""
        parts = self.c_prime(d)
        vs = list(vstar) if isinstance(vstar, (tuple, list)) else [vstar] * 3
        m0 = m1 = m2 = 0.0
        for c, v in zip(parts, vs):
            vj = _vstar_at(v, d)
            m0 = m0 + c
            m1 = m1 + c * vj
            m2 = m2 + c * vj * vj
        return m0, m1, m2

    def force(self, z, bias_v: float, vstar: VStar | Sequence[VStar]):
        """F_el (N) at closest approach ``z``: ½ (M0 V² − 2 M1 V + M2)."""
        m0, m1, m2 = self.moments(np.asarray(z, float) + self.z0_m, vstar)
        return 0.5 * (m0 * bias_v * bias_v - 2.0 * m1 * bias_v + m2)

    def moment_force(self, which: int, vstar: VStar | Sequence[VStar]) -> Callable:
        """The force ½·M_which(z) as a function of z, so that the (linear) Δf integral can be taken
        on each moment separately."""
        def f(z):
            return 0.5 * self.moments(np.asarray(z, float) + self.z0_m, vstar)[which]
        return f


class BodyVdwLaw:
    """A force law plus the van der Waals force of the tip body: F = base.F(z) − A_H R_b / (6 (z + h_p + z0)²).

    The body is a sphere of radius R_b set back by h_p, the same sphere that carries the capacitive
    background, so the sharpness h_p fixes both backgrounds (4a). A_H and z0 are the force block's
    own (the body is the same metal as the apex). Hand check: A_H = 200 zJ, R_b = 150 nm,
    z = 0.5 nm, h_p = 5 nm, z0 = 0.3 nm gives −2e-19·1.5e-7 / (6·(5.8e-9)²) = −0.149 nN."""

    def __init__(self, base, hamaker_j: float, body_radius_m: float, protrusion_m: float, z0_m: float):
        self.base = base
        self.hamaker_j = float(hamaker_j)
        self.body_radius_m = float(body_radius_m)
        self.protrusion_m = float(protrusion_m)
        self.z0_m = float(z0_m)

    def F(self, z):
        return self.base.F(z) + vdw_force(np.asarray(z, float) + self.protrusion_m, self.hamaker_j,
                                          self.body_radius_m, self.z0_m)


class ElectrostaticLaw:
    """A force law with the electrostatic term added at one bias: ``F(z) = base.F(z) + F_el(z, V)``.

    Same call signature as :class:`~stmsim.physics.forces.ForceLaw`, so it goes to
    :func:`~stmsim.physics.forces.delta_f` unchanged. ``vstar`` is the contact potential (see the
    module docstring); ``base`` may be None for the electrostatic force alone."""

    def __init__(self, base, model: ElectrostaticModel, bias_v: float, vstar: VStar | Sequence[VStar]):
        self.base = base
        self.model = model
        self.bias_v = float(bias_v)
        self.vstar = vstar

    def F(self, z):
        f = self.model.force(z, self.bias_v, self.vstar)
        if self.base is not None:
            f = self.base.F(z) + f
        return f


def df_parabola(model: ElectrostaticModel, vstar: VStar | Sequence[VStar], z_close, amplitude_m: float,
                f0_hz: float, k_n_per_m: float) -> dict:
    """The electrostatic part of Δf as a parabola in V at closest approach ``z_close``.

    Returns ``{"d0", "d1", "d2", "vertex"}``: Δf_el(V) = d0·V² − 2·d1·V + d2 (Hz) and the vertex
    d1/d0 (V). The base force's Δf is added separately (it does not depend on V)."""
    z = np.atleast_1d(np.asarray(z_close, float))
    d0, d1, d2 = (delta_f(model.moment_force(i, vstar), z, amplitude_m, f0_hz, k_n_per_m)
                  for i in range(3))
    return {"d0": d0, "d1": d1, "d2": d2, "vertex": d1 / d0}


def expected_kelvin(model: ElectrostaticModel, vstar, base_force, z_close, amplitude_m: float,
                    f0_hz: float, k_n_per_m: float) -> tuple[float, float, float]:
    """The truth a Kelvin parabola is judged against: ``(v_star_v, df_star_hz, curv_hz_v2)`` at one
    closest approach, with no noise and no PLL lag.

    From Δf(V) = Δf_base + D0 V² − 2 D1 V + D2: the vertex V* = D1/D0, the frequency shift at the
    vertex Δf* = Δf_base + D2 − D1²/D0, and the curvature D0 (Hz/V²). ``base_force`` is the force
    law without the electrostatic term (a callable F(z), or None)."""
    z = np.atleast_1d(np.asarray(z_close, float))
    par = df_parabola(model, vstar, z, amplitude_m, f0_hz, k_n_per_m)
    d0, d1, d2 = (float(par[k][0]) for k in ("d0", "d1", "d2"))
    base = float(delta_f(base_force, z, amplitude_m, f0_hz, k_n_per_m)[0]) if base_force is not None else 0.0
    return d1 / d0, base + d2 - d1 * d1 / d0, d0


# ── the PLL's lag ───────────────────────────────────────────────────────────────────────────────
def pll_lag(x, settle_s: float, integ_s: float, tau_s: float, y0: float):
    """What a first-order low-pass (time constant ``tau_s``) reads when the true value steps to
    ``x[k]`` at point k and is read as the mean over the window [settle, settle + integ] of the
    point (the value at t = settle for integ = 0). Returns ``(readings, y_end)`` where ``y_end`` is
    the filter's state after the last point, so a retrace can carry on from it.

    Closed form per point, with y the state at the point's start and T = settle + integ:
        reading = x + (y − x)·e^(−settle/τ)·(τ/integ)(1 − e^(−integ/τ))
        y'      = x + (y − x)·e^(−T/τ)
    ``tau_s <= 0`` means no lag."""
    x = np.asarray(x, float)
    if tau_s <= 0:
        return x.copy(), float(x[-1]) if x.size else float(y0)
    T = settle_s + integ_s
    a_settle = math.exp(-settle_s / tau_s)
    a_T = math.exp(-T / tau_s)
    avg = (tau_s / integ_s) * (-math.expm1(-integ_s / tau_s)) if integ_s > 0 else 1.0
    out = np.empty_like(x)
    y = float(y0)
    for k in range(x.size):
        out[k] = x[k] + (y - x[k]) * a_settle * avg
        y = x[k] + (y - x[k]) * a_T
    return out, y
