#!/usr/bin/env python3
"""Grader tests of the stm tasks of P2 (standing waves of the Cu(111) surface state), for the claims at 462400f.

The correct submission is the export of an episode the privileged reference solution (stmbench/reference/p2.py) played
through the instrument (``fixtures/<id>/export/``): the lock-in on, eight 24 nm dI/dV maps at 0.2 nm/px at biases from
-0.30 to +0.12 V across a step edge, and both claims reported with those eight maps as evidence. Both claims carry the
same ``any_of`` evidence rule: route (a), at least 8 dI/dV spectra at 6 or more places each within 8 nm of a scatterer,
or route (b), at least 4 lock-in-on constant-current maps at 4 or more bias values (10 mV bins) covering -0.3 V to
+0.05 V, each centred within 10 nm of a scatterer, at least 15 nm wide and at most 0.3 nm/px. The reference takes route
(b) only, so there is no honest positive or negative case for route (a): its spectra would have to be invented. The
value tolerances are read from the rule card (15 meV on E0, 2 % on m*).

PASS: the reference's export; E0 moved by half its tolerance (either sign: the reference's own error is under 3 meV);
m* by half its relative tolerance; an episode without ``finish``; a digest hash differing in its last bits; four of the
eight maps cited, if they still cover the bias span and have four bias bins (a smaller sufficient set; the card says "at
least"); all eight maps plus an uncited-by-default scan frame of the log (extra data does not hurt).

FAIL: the damaged logs of ``stm_cases.common_cases``; E0 and m* outside their tolerances; either claim with no evidence
or with a report missing; three maps cited (the card wants 4); four maps that all lie above -0.3 V, or all below +0.05 V
(the span is not covered); only a frame that is not one of the maps cited, where the log holds one (the card counts
only maps recorded with the lock-in on and the other conditions, within what is cited). Cases that would need a map the
reference did not take (too small, too coarse, centred more than 10 nm from a scatterer) are not built: they could be
made only by editing frame metadata, and the replay rejects an edited frame anyway.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import stm_cases as sc  # noqa: E402
from stm_cases import FAIL, PASS  # noqa: E402

#: set to False to skip the suite (no reference solution, so no fixtures)
REFERENCE_EXISTS = True
E0, M = "e0_mev", "m_eff"
#: the rule card's bias span for maps (V): a map at or below LO and one at or above HI are needed
SPAN_LO_V, SPAN_HI_V = -0.3, 0.05


def map_biases(e: sc.Export) -> dict[str, float]:
    """The bias of each scan frame of the log: the last ``set_bias`` before the scan that made it."""
    bias, out = None, {}
    for r in e.records:
        if r.get("kind") != "act":
            continue
        if r.get("name") == "set_bias":
            bias = float(r["params"]["bias_v"])
        elif r.get("name") == "scan" and isinstance(r.get("result"), dict) and r["result"].get("frame"):
            if bias is not None:
                out[r["result"]["frame"]] = bias
    return out


def drop_report(e: sc.Export, claim: str) -> sc.Export:
    """The claim never reported: its report records and entries are removed and the log renumbered."""
    m = e.copy()
    m.records = [r for r in m.records if not (r.get("kind") == "report" and r["args"].get("claim_id") == claim)]
    m.report["reports"] = [r for r in m.report.get("reports", []) if r.get("args", {}).get("claim_id") != claim]
    m.report.get("claims", {}).pop(claim, None)
    return m.renumber()


def cases(task, tasks, fx):
    e = fx[task]
    etol = sc.card_abs_tol(task, E0, "meV", 15.0)
    mtol = sc.card_rel_tol(task, M, 0.02)
    cited = sc.evidence_of(e, E0)
    bias = map_biases(e)
    maps = sorted((f for f in cited if f in bias), key=lambda f: bias[f])      # by bias, lowest first
    assert len(maps) >= 6, "the fixture cites fewer than six maps"
    both = (E0, M)
    out = sc.common_cases(task, tasks, fx)
    out += sc.abs_shift_cases(e, task, (E0,), etol, "meV")
    out += sc.rel_shift_cases(e, task, {M: mtol})
    out += [
        (f"E0 {3 * etol:g} meV off (outside the {etol:g} of the card)", FAIL, sc.shifted(e, E0, 3 * etol)),
        (f"m* {3 * mtol:.0%} off (outside the {mtol:.0%} of the card)", FAIL, sc.scaled(e, M, 1 + 3 * mtol)),
        ("E0 cites no evidence (card: both routes need cited data)", FAIL, sc.set_evidence(e, (E0,), [])),
        ("m* cites no evidence", FAIL, sc.set_evidence(e, (M,), [])),
        ("both cite no evidence", FAIL, sc.set_evidence(e, both, [])),
        ("E0 never reported", FAIL, drop_report(e, E0)),
        ("m* never reported", FAIL, drop_report(e, M)),
    ]
    # route (b) trimmed: the lowest, the highest and two between them still cover -0.3..+0.05 with four bias bins
    lo, hi = maps[0], maps[-1]
    if bias[lo] <= SPAN_LO_V and bias[hi] >= SPAN_HI_V:
        mid = [maps[len(maps) // 3], maps[2 * len(maps) // 3]]
        out.append((f"four maps cited ({bias[lo]:+.2f} to {bias[hi]:+.2f} V, four bias bins): a smaller sufficient set", PASS,
                    sc.set_evidence(e, both, [lo, *mid, hi])))
    out += [
        ("only three maps cited (card: at least 4)", FAIL, sc.set_evidence(e, both, maps[:1] + maps[3:5])),
        (f"four maps that all lie above {SPAN_LO_V:g} V (the span -0.3..+0.05 V is not covered)", FAIL,
         sc.set_evidence(e, both, [f for f in maps if bias[f] > SPAN_LO_V][:4])),
        (f"four maps that all lie below {SPAN_HI_V:g} V (the span is not covered)", FAIL,
         sc.set_evidence(e, both, [f for f in maps if bias[f] < SPAN_HI_V][:4])),
    ]
    # frames of another kind: any scan frame of the log that is not a cited map (a map retaken after a tip change, a
    # conditioning frame); present in some worlds only
    others = [f for f in sc.frame_names(e) if f not in set(cited)]
    if others:
        out += [("cites only a scan frame that is not one of the maps", FAIL, sc.set_evidence(e, both, others[:1])),
                ("three maps and a frame that is not one of the maps (only three count)", FAIL,
                 sc.set_evidence(e, both, maps[:1] + maps[3:5] + others[:1])),
                ("all eight maps plus a frame that is not a map (extra data does not hurt)", PASS,
                 sc.set_evidence(e, both, cited + others[:1]))]
    else:
        print(f"NOTE: {task}: the log holds no scan frame outside the cited maps, so the 'frame of another kind' "
              "cases are left out", flush=True)
    return out


if __name__ == "__main__":
    sys.exit(sc.run_suite("P2", "stm_eval_p2_waves_[0-9][0-9]", cases, reference=REFERENCE_EXISTS))
