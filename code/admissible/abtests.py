"""Summarize cutoff-visible campaign comparisons from their source records."""

from __future__ import annotations

from typing import Any

from .canons import choose_outcome, choose_secondary
from .casespec import CaseSpec
from .clerk import tag_ab
from .data import DataStore
from .metrics import Candidate


def _id_key(value: Any) -> tuple[str, int]:
    text = str(value)
    suffix = "".join(char for char in text if char.isdigit())
    return text.rstrip("0123456789"), int(suffix or -1)


def _ordered_union(values: list[list[str]]) -> list[str]:
    result: list[str] = []
    for group in values:
        for value in group:
            if value not in result:
                result.append(value)
    return result


def _arm_result(store: DataStore, request: dict[str, str], arm: dict[str, Any], read_ids: set[str]) -> dict[str, Any]:
    delivery_id = str(arm["delivery_id"])
    delivery = store.row("delivery_report", delivery_id) or {}
    ad_id = str(delivery.get("ad_id") or "")
    ad = store.row("ads", ad_id) or {}
    outcomes, _, outcome_status = choose_outcome(
        store.index("outcomes_by_delivery", delivery_id),
        request["success_event"],
        request["as_of"],
    )
    secondary, secondary_status = choose_secondary(
        store.index("secondary_by_delivery", delivery_id),
        request["secondary_metric"],
        request["as_of"],
    )

    ids = [str(arm["arm_id"]), delivery_id]
    if outcomes:
        ids.append(str(outcomes["report_id"]))
    if secondary:
        ids.append(str(secondary["report_id"]))
    read_ids.update(ids)

    return {
        "arm_id": str(arm["arm_id"]),
        "delivery_id": delivery_id,
        "ad_variant_id": ad_id,
        "ad_copy": ad.get("ad_copy"),
        "spend_usd": delivery.get("spend_usd"),
        "outcome": {
            "report_id": outcomes.get("report_id") if outcomes else None,
            "event": outcomes.get("event") if outcomes else request["success_event"],
            "stage": outcomes.get("stage") if outcomes else None,
            "count": outcomes.get("count") if outcomes else None,
            "status": outcome_status,
        },
        "secondary": {
            "report_id": secondary.get("report_id") if secondary else None,
            "metric": secondary.get("metric") if secondary else request["secondary_metric"],
            "numerator": secondary.get("numerator") if secondary else None,
            "denominator": secondary.get("denominator") if secondary else None,
            "status": secondary_status,
        },
    }


def analyze_visible_comparisons(
    store: DataStore,
    request: dict[str, str],
    case_spec: CaseSpec,
    candidates: list[Candidate],
    read_ids: set[str],
) -> list[dict[str, Any]]:
    """Return complete comparison groups for the requested campaign by `as_of`.

    A comparison may have been delivered in a different case scope. It remains
    campaign evidence when its ad belongs to this request's campaign and all
    arm, delivery, outcome, and secondary records are visible by the cutoff.
    The selected reports use the same event, stage, authority, and cutoff rules
    as candidate metrics (see case_91 and case_374).
    """
    if not case_spec.wants_ab_analysis:
        return []

    campaign_rows: list[dict[str, Any]] = []
    scoped_delivery_ids = {delivery_id for candidate in candidates for delivery_id in candidate.delivery_ids}
    for row in store.table("ab_tests"):
        if row.get("reported_on") and str(row["reported_on"])[:10] > request["as_of"][:10]:
            continue
        delivery = store.row("delivery_report", str(row.get("delivery_id"))) or {}
        ad = store.row("ads", str(delivery.get("ad_id"))) or {}
        if ad.get("campaign_id") != request["campaign_id"]:
            continue
        campaign_rows.append(row)

    scoped_rows = [row for row in campaign_rows if str(row.get("delivery_id")) in scoped_delivery_ids]
    scoped_groups: dict[str, list[dict[str, Any]]] = {}
    for row in scoped_rows:
        scoped_groups.setdefault(str(row["comparison_id"]), []).append(row)
    # Prefer the case's own delivered arms when a complete comparison is
    # present. Fall back to cutoff-visible campaign arms when this case has no
    # complete scoped group, as in case_91 and case_374.
    chosen_rows = scoped_rows if any(len(rows) >= 2 for rows in scoped_groups.values()) else campaign_rows
    grouped: dict[str, list[dict[str, Any]]] = {}
    for row in chosen_rows:
        grouped.setdefault(str(row["comparison_id"]), []).append(row)

    results: list[dict[str, Any]] = []
    for comparison_id, rows in sorted(grouped.items(), key=lambda item: _id_key(item[0])):
        rows = sorted(rows, key=lambda row: _id_key(row["arm_id"]))
        if len(rows) < 2:
            continue
        read_ids.add(comparison_id)
        for row in rows:
            read_ids.add(str(row["arm_id"]))

        changed_tags = [tag_ab(str(row.get("changed_element") or ""), "changed_element")["varied"] for row in rows]
        fixed_tags = [tag_ab(str(row.get("held_fixed") or ""), "held_fixed")["held_fixed"] for row in rows]
        arm_results = [_arm_result(store, request, row, read_ids) for row in rows]
        results.append({
            "status": "analyzed",
            "comparison_id": comparison_id,
            "arms": [str(row["arm_id"]) for row in rows],
            "varied": _ordered_union(changed_tags),
            "held_fixed": _ordered_union(fixed_tags),
            "finding": None,
            "arm_results": arm_results,
        })
    return results


def propose_test(
    store: DataStore,
    request: dict[str, str],
    case_spec: CaseSpec,
    candidates: list[Candidate],
    allocations: list[dict[str, Any]],
) -> None:
    """Do not invent proposed arms before the model layer can ground them.

    Existing `ab_tests` rows can be analyzed, but they cannot establish the
    content of a new creative arm. Until model-authored proposals are enabled,
    requests such as case_221 and case_500 therefore produce no proposal.
    """
    return None
