#!/usr/bin/env python3
"""Grader tests of the stm tasks of P1 (the herringbone reconstruction of Au(111)), for the claims at 639db47.

The correct submission is the export of an episode the privileged reference solution (stmbench/reference/p1.py) played
through the instrument (``fixtures/<id>/export/``, see reference_export.py). It reports the period (evidence: the one
large frame) and three directions read from that frame: ``stripe_orientation_deg`` and ``domain_a_orientation_deg`` at one
place, ``domain_b_orientation_deg`` at a place on a neighbouring arm. The three angle claims are judged locally: the
true value is the direction of the lines at the reported place, within 3 degrees modulo 180, and the true directions at
A's and B's places must differ by at least 30 degrees. Every tolerance is read from the rule card in the task file.

PASS (each follows from the card): the reference's export; the period moved by half its tolerance; each direction moved
by half of its (only where the reference's own error, which fixture records without sign, leaves both signs inside); each
direction plus 180 degrees (angles are taken modulo 180); A and B swapped as whole reports (value and place: each is still
the line direction at its place and the two places still differ); the damaged-log cases that only change what the grader
tolerates (no ``finish``, a digest hash differing in its last bits).

FAIL: the damaged logs of ``stm_cases.common_cases``; the period outside its tolerance, or citing a frame that is too small
(a 12 nm drift frame; the card wants 100 nm) or no frame; each direction outside 3 degrees; A's direction reported at B's
place and the other way (the value is not the line direction there); B's report copied into A (one domain reported twice:
the distance requirement fails); a direction without its position, without its frame field, citing only a
12 nm frame (the card wants 40 nm), or with its position moved far outside the frame.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import stm_cases as sc  # noqa: E402
from stm_cases import FAIL, PASS  # noqa: E402

#: set to False to skip the suite (no reference solution, so no fixtures)
REFERENCE_EXISTS = True
PERIOD, STRIPE, A, B = "stripe_period_nm", "stripe_orientation_deg", "domain_a_orientation_deg", "domain_b_orientation_deg"
ANGLES = (STRIPE, A, B)


def card_tol(task: str, claim: str, unit: str) -> float:
    """The tolerance of ``claim`` as the rule card states it ("... by at most N <unit>")."""
    m = re.search(rf"{claim}:.*?by at most ([0-9.]+)\s*{re.escape(unit)}", sc.rule_card(task), re.S)
    assert m, f"the rule card of {task} states no tolerance for {claim} in {unit}"
    return float(m.group(1))


def angle_error(task: str, claim: str) -> float | None:
    """The reference's own |error| for a direction (fixtures record it without sign), or None."""
    p = sc.FIXTURES / task / "reference_run.json"
    if not p.is_file():
        return None
    v = (json.loads(p.read_text(encoding="utf-8")).get("abs_err") or {}).get(claim)
    return None if v is None else abs(float(v))


def set_report(e: sc.Export, claim: str, **kw) -> sc.Export:
    m = e.copy()
    sc.edit_reports(m, claim, **kw)
    return m


def args_of(e: sc.Export, claim: str) -> dict:
    return dict(sc.reports(e, claim)[-1]["args"])


def swap_reports(e: sc.Export) -> sc.Export:
    """A and B reported the other way round as whole reports: value, place (the frame is shared)."""
    a, b = args_of(e, A), args_of(e, B)
    m = e.copy()
    for claim, src in ((A, b), (B, a)):
        sc.edit_reports(m, claim, value=src["value"], x_nm=src["x_nm"], y_nm=src["y_nm"])
    return m


def small_frames(e: sc.Export) -> list[str]:
    """Frames of the log other than the one the period cites: the reference's 12 nm drift frames."""
    big = set(sc.evidence_of(e, PERIOD))
    return [f for f in sc.frame_names(e) if f not in big]


def cases(task, tasks, fx):
    e = fx[task]
    ptol, atol = card_tol(task, PERIOD, "nm"), card_tol(task, A, "°")
    big = sc.evidence_of(e, PERIOD)
    small = small_frames(e)
    assert big and small, "the fixture holds no large frame or no small frame"
    aa, ab = args_of(e, A), args_of(e, B)
    out = sc.common_cases(task, tasks, fx)

    # the period: tolerance in nm, with the sign of the reference's own error
    out += sc.abs_shift_cases(e, task, (PERIOD,), ptol, "nm")
    out += [
        (f"period {3 * ptol:g} nm off (outside the {ptol:g} nm of the card)", FAIL, sc.shifted(e, PERIOD, 3 * ptol)),
        (f"period cites a 12 nm drift frame (card: at least 100 nm)", FAIL, sc.set_evidence(e, (PERIOD,), small[:1])),
        ("period cites no frame", FAIL, sc.set_evidence(e, (PERIOD,), [])),
    ]

    # the directions: tolerance in degrees; the reference's error is recorded without sign, so a half-tolerance shift is
    # in tolerance for both signs only if error + shift stays inside
    for c in ANGLES:
        err = angle_error(task, c)
        for sign in (+1, -1):
            d = sign * atol / 2
            if err is not None and err + abs(d) <= 0.95 * atol:
                out.append((f"{c} moved by {d:+g} degrees (half of the {atol:g} the card allows)", PASS, sc.shifted(e, c, d)))
        out += [
            (f"{c} plus 180 degrees (angles are taken modulo 180)", PASS, sc.shifted(e, c, 180.0)),
            (f"{c} {2 * atol:g} degrees off (outside the {atol:g} of the card)", FAIL, sc.shifted(e, c, 2 * atol)),
            (f"{c} without its position (the card requires x_nm, y_nm)", FAIL, set_report(e, c, x_nm=None, y_nm=None)),
            (f"{c} without the frame field (the card: name the frame the place was read from)", FAIL,
             set_report(e, c, frame=None)),
            # the card's rule for a direction is about "the frame named in the frame field", not about the evidence list
            # (the judge's frame_covers rule reads the frame field), so an empty list with the frame named still passes
            (f"{c} with an empty evidence list but its frame named in the frame field (the card's rule is on the named frame)",
             PASS, set_report(e, c, evidence=[])),
            (f"{c} citing only a 12 nm frame (card: at least 40 nm)", FAIL,
             set_report(e, c, frame=small[0], evidence=[small[0]])),
            (f"{c} with its position 300 nm outside the frame (card: inside the frame named)", FAIL,
             set_report(e, c, x_nm=float(args_of(e, c)["x_nm"]) + 300.0)),
        ]

    # one place, two domains
    out += [
        ("A and B swapped as whole reports (value and place)", PASS, swap_reports(e)),
        ("A's direction reported at B's place (not the line direction there)", FAIL,
         set_report(e, A, x_nm=ab["x_nm"], y_nm=ab["y_nm"])),
        ("B's direction reported at A's place (not the line direction there)", FAIL,
         set_report(e, B, x_nm=aa["x_nm"], y_nm=aa["y_nm"])),
        ("B's report copied into A: one domain reported twice (card: the two places differ by at least 30 degrees)", FAIL,
         set_report(e, A, value=ab["value"], x_nm=ab["x_nm"], y_nm=ab["y_nm"])),
        ("A's report copied into B: one domain reported twice (card: the two places differ by at least 30 degrees)", FAIL,
         set_report(e, B, value=aa["value"], x_nm=aa["x_nm"], y_nm=aa["y_nm"])),
    ]
    return out


if __name__ == "__main__":
    sys.exit(sc.run_suite("P1", "stm_eval_p1_herringbone_[0-9][0-9]", cases, reference=REFERENCE_EXISTS))
