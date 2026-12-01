"""NaCl bilayer islands on a metal surface: where they are, how they image, how they change the forces.

A scenario with an ``initial.surface.nacl`` block has islands. The islands are a property of the
sample, so they do not depend on the ``electrostatics`` switch; the electrostatic effects
(work-function drop, dielectric film) are in :mod:`stmsim.physics.electrostatics`.

**Layout.** Every coarse-motion site draws its own map, lazily and from a stream of its own,
``default_rng([site.seed, 0xC1A1])``: a Poisson number of rotated rectangles scattered over the
site's whole extent, sized so that their mean area times their number is ``coverage`` times the area.
Where they overlap the map is their union, so the realised coverage is a little below the target
(:meth:`NaClLayout.coverage_realised` reports it). The edge of an island is smooth: its indicator is
the product of two logistic profiles, one per axis, of scale ``edge_width_m``; the union is
χ = 1 − Π(1 − χ_i).

**Imaging.** The film is ``thickness_m`` thick (a bilayer: Bombis et al. 2010) but at low bias the
tip images it only ``h_app`` above the metal, because the film's tunnelling decay is slower than the
vacuum's: constant-current STM follows the apparent surface, so the gap in the junction is measured
from it and the current needs no further correction (the decay ratio of the film is
κ_film/κ_vac = 1 − h_app/t ≈ 0.45 at low bias, CALIBRATION 8.1). The apparent height rises with bias
as the tip's Fermi level reaches the film's conduction band.

**Which way the current goes.** The film's apparent height ``h_app`` is *positive* at low bias: at constant
current the tip rises over an island. Seen the other way, at one fixed tip height (relative to the metal) an
island is a *current rise*, by exp(2 κ h_app) (the film replaces part of the vacuum gap by a medium that
decays more slowly: exp(2 (κ_vac − κ_film) t) = exp(2 κ h_app) since h_app = t (1 − κ_film/κ_vac)); a
constant-height image shows an island bright. At constant current the apex is also *closer* to the film's
top than to the metal it left, by t − h_app. Do not read "an island lowers the current" into the positive
apparent height.

**Forces** (only where the electrostatic model is attached): the van der Waals force is measured from
the metal plane, the short-range chemical force from the film's top (:class:`IslandForceLaw`).

Parameter sources: bilayer thickness 0.564 nm (Bombis et al. 2010, the (100) interlayer spacing of
two NaCl layers); ε_r = 5.9 (NaCl static dielectric constant, literature); the apparent-height table
is read off Ag(100) data (CALIBRATION 8.1) and moved to Cu(111), a modelling assumption, held at the
end values outside −4…+4 V (assumption); the island size (median 30 nm: Gross 2009 shows islands
"of a few hundred Å"), the log-normal width 0.5, the 1…2 aspect and the 0.3 nm edge scale are
modelling assumptions.

ε_r = 5.9 is the bulk static dielectric constant: the Kelvin force is a DC and kHz electrostatic force and
the ions' polarisation follows it. Another reading exists: Ploigt's thesis (Table 2.1) fits an effective ε of
the NaCl film from field-emission resonances, 2.0, 3.2 and 3.5 for 1, 2 and 3 ML; that is a quantity of a
tunnelling-barrier model and not necessarily the one the capacitance needs. With 3.2 the film's t/ε_r term
would be about 0.08 nm larger (0.176 against 0.096 nm) and the dielectric effect on the tip's weight
correspondingly smaller. Kept at 5.9; listed as uncertain in the M2 report.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .forces import morse_force, vdw_force

NACL_STREAM = 0xC1A1                 # [site.seed, NACL_STREAM]: the island map of a site

#: (bias V, apparent height nm), CALIBRATION 8.1 (Ag(100) readings, assumed for Cu(111)); np.interp
#: holds the end values outside the table
APPARENT_HEIGHT_TABLE = ((-4.0, 0.30), (1.0, 0.30), (2.0, 0.38), (3.0, 0.50), (4.0, 0.90))


@dataclass(frozen=True)
class NaClParams:
    thickness_m: float = 0.564e-9
    eps_r: float = 5.9
    apparent_height_table: tuple = APPARENT_HEIGHT_TABLE
    island_median_m: float = 30.0e-9
    island_sigma_ln: float = 0.5
    aspect: tuple[float, float] = (1.0, 2.0)
    edge_width_m: float = 0.3e-9

    _YAML_KEYS = ("thickness_nm", "eps_r", "apparent_height_nm", "island_median_nm", "island_sigma_ln",
                  "aspect", "edge_width_nm", "coverage")

    @classmethod
    def from_yaml(cls, cfg: dict[str, Any]) -> "NaClParams":
        unknown = sorted(set(cfg) - set(cls._YAML_KEYS))
        if unknown:
            raise ValueError(f"nacl: unknown key(s) {unknown} (known: {list(cls._YAML_KEYS)})")
        d: dict[str, Any] = {}
        if "thickness_nm" in cfg:
            d["thickness_m"] = float(cfg["thickness_nm"]) * 1e-9
        if "island_median_nm" in cfg:
            d["island_median_m"] = float(cfg["island_median_nm"]) * 1e-9
        if "edge_width_nm" in cfg:
            d["edge_width_m"] = float(cfg["edge_width_nm"]) * 1e-9
        for k in ("eps_r", "island_sigma_ln"):
            if k in cfg:
                d[k] = float(cfg[k])
        if "aspect" in cfg:
            lo, hi = cfg["aspect"]
            d["aspect"] = (float(lo), float(hi))
        if "apparent_height_nm" in cfg:
            tab = tuple((float(v), float(h)) for v, h in cfg["apparent_height_nm"])
            if len(tab) < 1 or any(b[0] <= a[0] for a, b in zip(tab, tab[1:])):
                raise ValueError("nacl: apparent_height_nm must be [[V, nm], ...] with rising V")
            d["apparent_height_table"] = tab
        p = cls(**d)
        if p.thickness_m <= 0 or p.eps_r < 1 or p.island_median_m <= 0 or p.edge_width_m <= 0:
            raise ValueError("nacl: thickness_nm, island_median_nm and edge_width_nm must be positive, eps_r >= 1")
        if not (0 < p.aspect[0] <= p.aspect[1]):
            raise ValueError("nacl: aspect must be [lo, hi] with 0 < lo <= hi")
        return p

    def h_app_m(self, bias_v: float) -> float:
        """The film's apparent height (m) at this sample bias."""
        v = np.array([t[0] for t in self.apparent_height_table])
        h = np.array([t[1] for t in self.apparent_height_table])
        return float(np.interp(bias_v, v, h)) * 1e-9

    def as_truth(self) -> dict:
        return {"thickness_nm": self.thickness_m * 1e9, "eps_r": float(self.eps_r),
                "apparent_height_nm": [[float(v), float(h)] for v, h in self.apparent_height_table],
                "island_median_nm": self.island_median_m * 1e9, "island_sigma_ln": float(self.island_sigma_ln),
                "aspect": [float(self.aspect[0]), float(self.aspect[1])],
                "edge_width_nm": self.edge_width_m * 1e9}


def _logistic(t):
    return 1.0 / (1.0 + np.exp(-np.clip(t, -60.0, 60.0)))


class NaClLayout:
    """The islands of one site and the smooth indicator of their union."""

    def __init__(self, seed: int, params: NaClParams, coverage: float, extent_m: float):
        self.p = params
        self.extent_m = float(extent_m)
        self.target_coverage = float(coverage)
        r = np.random.default_rng([int(seed), NACL_STREAM])
        med, sg = params.island_median_m, params.island_sigma_ln
        mean_area = med * med * math.exp(2.0 * sg * sg)          # E[s²], s the geometric-mean side
        n = int(r.poisson(max(coverage, 0.0) * extent_m * extent_m / mean_area))
        half = extent_m / 2.0
        self.cx = r.uniform(-half, half, n)
        self.cy = r.uniform(-half, half, n)
        s = med * np.exp(sg * r.normal(0.0, 1.0, n))
        asp = r.uniform(params.aspect[0], params.aspect[1], n)
        self.len_a = s * np.sqrt(asp)                             # full side along the island's axis
        self.len_b = s / np.sqrt(asp)
        self.phi = r.uniform(0.0, math.pi, n)
        # a bounding circle (with the edge's tail) for the pre-filter
        self.rb = 0.5 * np.hypot(self.len_a, self.len_b) + 40.0 * params.edge_width_m
        self._cos, self._sin = np.cos(self.phi), np.sin(self.phi)
        self._realised: float | None = None

    @property
    def n(self) -> int:
        return int(self.cx.size)

    def chi(self, x, y) -> np.ndarray:
        """The smooth indicator (0 metal … 1 film) at sample-frame points, any shape."""
        x = np.asarray(x, float)
        y = np.asarray(y, float)
        if self.n == 0 or x.size == 0:
            return np.zeros(x.shape)
        x0, x1 = float(x.min()), float(x.max())
        y0, y1 = float(y.min()), float(y.max())
        near = np.flatnonzero((self.cx + self.rb >= x0) & (self.cx - self.rb <= x1)
                              & (self.cy + self.rb >= y0) & (self.cy - self.rb <= y1))
        if near.size == 0:
            return np.zeros(x.shape)
        w = self.p.edge_width_m
        rest = np.ones(x.shape)
        for i in near:
            dx, dy = x - self.cx[i], y - self.cy[i]
            u = dx * self._cos[i] + dy * self._sin[i]
            v = -dx * self._sin[i] + dy * self._cos[i]
            rest *= 1.0 - _logistic((0.5 * self.len_a[i] - np.abs(u)) / w) * _logistic((0.5 * self.len_b[i] - np.abs(v)) / w)
        return 1.0 - rest

    def coverage_realised(self, cell_m: float = 3.0e-9) -> float:
        """The fraction of the site the islands' union covers (hard edges, on a ``cell_m`` raster)."""
        if self._realised is not None:
            return self._realised
        half = self.extent_m / 2.0
        n = int(round(self.extent_m / cell_m))
        grid = np.zeros((n, n), bool)
        edge = (np.arange(n) + 0.5) * cell_m - half
        for i in range(self.n):
            lo_x, hi_x = np.searchsorted(edge, [self.cx[i] - self.rb[i], self.cx[i] + self.rb[i]])
            lo_y, hi_y = np.searchsorted(edge, [self.cy[i] - self.rb[i], self.cy[i] + self.rb[i]])
            if hi_x <= lo_x or hi_y <= lo_y:
                continue
            X, Y = np.meshgrid(edge[lo_x:hi_x], edge[lo_y:hi_y], indexing="ij")
            dx, dy = X - self.cx[i], Y - self.cy[i]
            u = dx * self._cos[i] + dy * self._sin[i]
            v = -dx * self._sin[i] + dy * self._cos[i]
            grid[lo_x:hi_x, lo_y:hi_y] |= (np.abs(u) <= 0.5 * self.len_a[i]) & (np.abs(v) <= 0.5 * self.len_b[i])
        self._realised = float(grid.mean())
        return self._realised


class IslandForceLaw:
    """:class:`~stmsim.physics.forces.ForceLaw` over a film of indicator χ_c under the tip's centre.

    ``z`` is the closest approach above the *apparent* surface, which sits ``h_app χ_c`` above the
    metal and ``(t − h_app) χ_c`` below the film's top. The van der Waals force is measured from the
    metal plane, so its argument is ``z + h_app χ_c``; the Morse (short-range) terms from the film's
    top, ``z − (t − h_app) χ_c``. The pieces are the ones of ``ForceLaw.F`` (same helpers), only the
    reference planes differ; ``ForceLaw`` itself is not changed."""

    def __init__(self, base, chi_c: float, h_app_m: float, thickness_m: float):
        self.base = base
        self.chi_c = float(chi_c)
        self.shift_vdw_m = float(h_app_m) * self.chi_c
        self.shift_short_m = -(float(thickness_m) - float(h_app_m)) * self.chi_c

    def F(self, z):
        b = self.base
        p = b.p
        z = np.asarray(z, float)
        f = vdw_force(z + b.bump_m + self.shift_vdw_m, p.hamaker_j, b.radius_m, p.z0_m)
        zs = z + self.shift_short_m
        if b.w_lat > 0:
            f = f + b.w_lat * morse_force(zs, p.D_e_j, p.a_per_m, p.z_e_m)
        if p.bg_frac > 0 and b.w_lat < 1.0:
            f = f + (1.0 - b.w_lat) * morse_force(zs + b.bump_m, p.bg_frac * p.D_e_j, p.a_per_m, p.z_e_m)
        return f
