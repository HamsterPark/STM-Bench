"""The tip's work-function offset (``electrostatics``): inert without ``wf_rng``, and with it
re-drawn, nudged, shifted by a picked-up atom and restored by the drop. Pure Tip objects."""
from __future__ import annotations

import numpy as np
import pytest

from stmsim.physics.tip import Tip

JUMPS = {"range_ev": (-0.3, 0.3), "local_max_ev": 0.02, "pickup_vstar_shift_v": {"CO": 0.05}}


def _tip(wf: bool, offset: float = 0.1) -> Tip:
    t = Tip(rng=np.random.default_rng(3))
    if wf:
        t.wf_offset_ev = offset
        t.wf_rng = np.random.default_rng([0, 0x71D4])
        t.wf_jumps = {**JUMPS, "pickup_vstar_shift_v": dict(JUMPS["pickup_vstar_shift_v"])}
    return t


def test_without_wf_rng_nothing_changes_and_the_snapshot_has_no_key():
    t = _tip(False)
    t.crash(0.0)
    t.pick_up(1.0, "CO")
    t.drop(2.0)
    t.spontaneous_change(3.0)
    assert t.wf_offset_ev == 0.0
    assert all("wf_offset_ev" not in e.state for e in t.events)
    assert "wf_offset_ev" not in t.snapshot()


def test_the_snapshot_records_the_value_after_the_event():
    t = _tip(True)
    t.crash(0.0)
    assert t.events[-1].state["wf_offset_ev"] == t.wf_offset_ev
    assert t.snapshot()["wf_offset_ev"] == t.wf_offset_ev


def test_a_crash_redraws_inside_the_range_and_clears_the_pickup_backup():
    t = _tip(True)
    t.pick_up(0.0, "CO")
    assert t._wf_backup is not None
    t.crash(1.0)
    assert t._wf_backup is None
    assert -0.3 <= t.wf_offset_ev <= 0.3
    assert t.wf_offset_ev != pytest.approx(0.1 - 0.05)


@pytest.mark.parametrize("kind,outcome", [("pulse", "reshaped_better"), ("pulse", "reshaped_multi"),
                                          ("pulse", "reshaped_blunt"), ("pulse", "destroyed"),
                                          ("poke", "ring_up"), ("poke", "cluster"), ("poke", "pit")])
def test_a_whole_tip_replacement_redraws_from_the_range(kind, outcome):
    seen = set()
    for seed in range(20):
        t = _tip(True)
        t.wf_rng = np.random.default_rng(seed)
        t._log(0.0, kind, outcome=outcome)
        assert -0.3 <= t.wf_offset_ev <= 0.3
        seen.add(round(t.wf_offset_ev, 6))
    assert len(seen) > 10                      # a fresh draw each time, not a constant


@pytest.mark.parametrize("kind,outcome", [("pulse", "no_effect"), ("poke", "no_change"),
                                          ("spontaneous_change", None), ("recovery_settle", None)])
def test_a_local_rearrangement_moves_the_offset_by_at_most_the_local_bound(kind, outcome):
    moved = 0
    for seed in range(50):
        t = _tip(True)
        t.wf_rng = np.random.default_rng(seed)
        t._log(0.0, kind, **({"outcome": outcome} if outcome else {}))
        d = abs(t.wf_offset_ev - 0.1)
        assert d <= 0.02 + 1e-15
        moved += d > 0
    assert moved == 50


def test_pickup_shifts_vstar_by_the_species_amount_and_drop_restores_exactly():
    t = _tip(True, offset=0.1)
    draws_before = t.wf_rng.bit_generator.state
    t.pick_up(0.0, "CO")
    assert -t.wf_offset_ev == pytest.approx(-0.1 + 0.05)       # V* rose by the shift
    assert t.wf_rng.bit_generator.state == draws_before        # a pick-up draws nothing
    t.drop(1.0)
    assert t.wf_offset_ev == 0.1                               # exact, not a round trip of sums
    assert t.wf_rng.bit_generator.state == draws_before


def test_an_unlisted_species_shifts_nothing():
    t = _tip(True, offset=0.1)
    t.pick_up(0.0, "Cu")
    assert t.wf_offset_ev == 0.1
