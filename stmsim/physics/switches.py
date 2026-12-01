"""Physics a scenario switches on: mechanisms that most scenarios do not have.

A scenario's ``initial`` block may hold::

    physics: {tip_changes_outside_scans: true, tip_recovery: true,
              tip_anisotropy: true, crash_over_range: true}

Every key is optional and false when missing, so a scenario without the block builds the world
it always built: same draws, same records. An unknown key raises: a typo would otherwise switch
nothing, which looks exactly like "the mechanism had no effect".

* ``tip_changes_outside_scans`` — the tip's spontaneous-change hazard also runs while the
  instrument tunnels outside scans and drags (spectroscopy, waiting, moving, settling);
* ``tip_recovery`` — the tip also gets better on its own (a metastable apex settles, a
  secondary apex is lost, an adsorbate desorbs, a crashed cluster stops flickering);
* ``tip_anisotropy`` — the tip's ``axis_ratio`` and ``angle`` shape the images, and a blunt
  tip, a crash, a bad pulse or a deep poke make it anisotropic;
* ``crash_over_range`` — a setpoint above the preamplifier's range cannot be reached, and the
  loop drives the tip into the sample;
* ``electrostatics`` — the tip-sample contact potential difference and the capacitive force it
  drives, so a qPlus sensor's Δf depends on the sample bias (a Kelvin parabola); the tip also
  carries a work function that jumps when the apex changes, and a bias spectrum records Δf and a
  retrace through a lag-limited PLL. Added after the other four: it is listed by
  :meth:`PhysicsSwitches.as_dict` only when true (see there).

Each stochastic mechanism draws only from its own generator, seeded
``default_rng([seed, KEY])`` with the keys below, so that switching one on moves no other
stream (AGENTS.md invariant 1). The move trace's noise has the key ``0x7ACE`` (not used here).
"""
from __future__ import annotations

from dataclasses import dataclass, fields

#: tip changes (and, with ``tip_recovery`` on, improvements) in the intervals outside scans
TIP_OUTSCAN_STREAM = 0x71D1
#: tip recovery: when a tip improves, and which way
TIP_RECOVERY_STREAM = 0x71D2
#: the anisotropy a crash, a pulse or a deep poke leaves on the tip
TIP_ANISO_STREAM = 0x71D3
#: ``electrostatics``: the tip's work-function offset and its jumps
TIP_WF_STREAM = 0x71D4
#: ``electrostatics``: Δf noise and Δf jumps of a forward bias sweep
STS_DF_STREAM = 0xDF01
#: reserved for a Kelvin loop; not used yet
KELVIN_STREAM = 0xDF02
#: ``electrostatics``: every noise draw of a bias sweep's retrace (current, dI/dV, Δf), a stream
#: of its own so that asking for a retrace moves no draw of the next sweep
STS_BWD_STREAM = 0xDF03


@dataclass(frozen=True)
class PhysicsSwitches:
    tip_changes_outside_scans: bool = False
    tip_recovery: bool = False
    tip_anisotropy: bool = False
    crash_over_range: bool = False
    electrostatics: bool = False

    @classmethod
    def keys(cls) -> tuple[str, ...]:
        return tuple(f.name for f in fields(cls))

    @classmethod
    def from_config(cls, cfg, *, where: str = "initial.physics") -> "PhysicsSwitches":
        """The switches a scenario's ``initial.physics`` block names; all off for no block."""
        if cfg is None:
            return cls()
        if not isinstance(cfg, dict):
            raise ValueError(f"{where} must be a mapping of switch -> true/false, got {type(cfg).__name__}")
        unknown = sorted(set(cfg) - set(cls.keys()))
        if unknown:
            raise ValueError(f"{where}: unknown physics switch(es) {unknown} (known: {list(cls.keys())})")
        for k, v in cfg.items():
            if not isinstance(v, bool):
                raise ValueError(f"{where}.{k} must be true or false, got {v!r}")
        return cls(**cfg)

    def any(self) -> bool:
        return any(getattr(self, k) for k in self.keys())

    #: the keys a world's truth and ledger have always listed; a later switch joins them only when
    #: true, so a scenario that does not use it keeps the record it had (it would otherwise gain
    #: an ``"electrostatics": false`` and change every ledger that writes the switches)
    _LEGACY_KEYS = ("tip_changes_outside_scans", "tip_recovery", "tip_anisotropy", "crash_over_range")

    def as_dict(self) -> dict[str, bool]:
        out = {k: bool(getattr(self, k)) for k in self._LEGACY_KEYS}
        for k in self.keys():
            if k not in self._LEGACY_KEYS and getattr(self, k):
                out[k] = True
        return out
