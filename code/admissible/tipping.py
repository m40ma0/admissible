"""Deterministic decision margins for funded candidates."""

from __future__ import annotations

from fractions import Fraction
from typing import Any

from .metrics import Candidate


def build_tipping_points(request: dict[str, str], candidates: list[Candidate], allocations: list[dict[str, Any]]) -> list[dict[str, Any]]:
    points = []
    funded = {(row["ad_variant_id"], row["scope"]["scope_id"]) for row in allocations}
    operator = request.get("secondary_operator", "<=")
    limit = Fraction(str(float(request.get("secondary_limit_pct") or 0))) / 100
    for candidate in candidates:
        if (candidate.ad_id, candidate.scope_id) not in funded:
            continue
        secondary = candidate.secondary
        numerator, denominator = secondary.get("numerator"), secondary.get("denominator")
        if numerator is not None and denominator:
            numerator, denominator = int(numerator), int(denominator)
            threshold = limit * denominator
            if operator == "<=":
                allowed = threshold.numerator // threshold.denominator
                k = max(1, allowed - numerator + 1)
                new_value = numerator + k
            else:
                minimum = -((-threshold.numerator) // threshold.denominator)
                k = max(1, numerator - minimum + 1)
                new_value = numerator - k
            points.append({
                "kind": "secondary_margin",
                "statement": f"{candidate.ad_id}@{candidate.scope_id} becomes unfundable after {k} additional secondary failures/success reversals.",
                "mutation": {"table": "secondary_reports", "record_id": candidate.secondary_rows[-1]["report_id"], "field": "numerator", "new_value": new_value, "k": k},
                "expected_effect": "candidate becomes unfundable",
            })
    if allocations:
        points.append({
            "kind": "next_dollar",
            "statement": "The current rollout has no additional booked dollar; the next eligible allocation requires remaining cap or budget.",
            "mutation": None,
            "expected_effect": "plan changes only when a budget or cap increases",
        })
    return points
