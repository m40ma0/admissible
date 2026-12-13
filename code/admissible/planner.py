"""Offline plan construction, evidence citations, and rationale templates."""

from __future__ import annotations

import json
import re
from typing import Any

from .allocator import allocate
from .canons import visible
from .abtests import analyze_visible_comparisons, propose_test
from .casespec import compile_case
from .creative import recommend_creatives
from .data import DataStore
from .metrics import Candidate, build_candidates
from .receipts import build_case_receipts
from .tipping import build_tipping_points


def _id_key(value: Any) -> tuple[str, int]:
    text = str(value)
    digits = "".join(char for char in text if char.isdigit())
    return text.rstrip("0123456789"), int(digits or -1)


def _amount(value: float) -> int | float:
    return int(value) if float(value).is_integer() else round(float(value), 2)


def _json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def _report_detail(candidate: Candidate, row: dict[str, Any], kind: str) -> str:
    report_id = str(row.get("report_id"))
    if kind == "outcome":
        return f"{candidate.region} qualifying outcome report for {candidate.ad_id}"
    name = str(candidate.secondary.get("name") or "secondary metric")
    if row.get("numerator") is None:
        settle = row.get("settles_on")
        if settle:
            try:
                from datetime import date
                expected = date.fromisoformat(str(settle)[:10]).strftime("%b %-d")
            except (ValueError, TypeError):
                expected = str(settle)
            return f"{name} is pending. Expected {expected}."
        return f"{name} is unavailable at the cutoff."
    numerator = row.get("numerator")
    denominator = row.get("denominator")
    window = row.get("window_days")
    return f"{name} was {numerator} of {denominator} over {window} days."


def _candidate_metric(candidate: Candidate) -> dict[str, Any]:
    return {
        "ad_variant_id": candidate.ad_id,
        "scope": {"scope_id": candidate.scope_id},
        "spend_usd": _amount(candidate.spend_usd),
        "qualifying_outcomes": candidate.qualifying_outcomes,
        "primary": candidate.primary,
        "secondary": candidate.secondary,
    }


def _evidence(
    store: DataStore,
    request: dict[str, str],
    candidates: list[Candidate],
    allocations: list[dict[str, Any]],
    read_ids: set[str],
    extra_refs: list[dict[str, str]],
) -> list[dict[str, str]]:
    refs: list[dict[str, str]] = []
    seen: set[str] = set()

    def add(source_id: Any, detail: str) -> None:
        if source_id is None:
            return
        source = str(source_id)
        if source not in seen:
            refs.append({"source_id": source, "detail": detail})
            seen.add(source)

    case_id = request["case_id"]
    objective = request["objective"]
    budget = _amount(float(request.get("budget_usd") or 0))
    limit = request.get("secondary_limit_pct") or "0"
    add(case_id, f"{objective.replace('_', ' ')}; budget ${budget}; evidence cutoff {request['as_of']}")

    scopes = sorted(store.index("scopes_by_case", case_id), key=lambda row: _id_key(row["scope_id"]))
    for scope in scopes:
        if scope.get("eligible") == 1:
            cap = _amount(float(scope.get("max_spend_usd") or 0))
            add(scope["scope_id"], f"Eligible placement in {scope.get('region')}. Spend cap ${cap}.")

    candidate_by_pair = {(candidate.ad_id, candidate.scope_id): candidate for candidate in candidates}
    for candidate in sorted(candidates, key=lambda row: (_id_key(row.scope_id), _id_key(row.ad_id))):
        for row in sorted(candidate.outcome_rows, key=lambda item: _id_key(item.get("report_id"))):
            add(row.get("report_id"), _report_detail(candidate, row, "outcome"))
        for row in sorted(candidate.secondary_rows, key=lambda item: _id_key(item.get("report_id"))):
            add(row.get("report_id"), _report_detail(candidate, row, "secondary"))

    for allocation in allocations:
        pair = (allocation["ad_variant_id"], allocation["scope"]["scope_id"])
        candidate = candidate_by_pair[pair]
        for delivery_id in candidate.delivery_ids:
            delivery = store.row("delivery_report", delivery_id)
            if not delivery:
                continue
            scope = store.row("case_scopes", candidate.scope_id) or {}
            add(delivery_id, f"{candidate.ad_id} ran in {candidate.region} on {delivery.get('delivery_date')} and spent ${_amount(float(delivery.get('spend_usd') or 0))}.")

    # Cite ineligible look-alikes mentioned in the request, such as case_02's Chicago decoy.
    question = request.get("question", "").lower()
    for scope in scopes:
        if scope.get("eligible") == 1:
            continue
        region = str(scope.get("region") or "")
        if region and region.lower() in question:
            for delivery in sorted(store.index("deliveries_by_scope", scope["scope_id"]), key=lambda row: _id_key(row["delivery_id"])):
                delivery_id = str(delivery["delivery_id"])
                add(delivery_id, f"{delivery.get('ad_id')} ran in the ineligible {region} audience on {delivery.get('delivery_date')}.")

    for candidate in sorted(candidates, key=lambda row: (_id_key(row.scope_id), _id_key(row.ad_id))):
        for ruling in candidate.rulings:
            if ruling.verdict == "controls" and ruling.record_id not in seen:
                limit_row = store.row("ad_limits", ruling.record_id)
                if limit_row:
                    add(ruling.record_id, str(limit_row.get("reason") or "Controlling placement limit."))
        for row in candidate.limit_rows:
            if visible(row, request["as_of"]) and visible(row, request["as_of"], "effective_on"):
                if row.get("limit_id") not in seen:
                    add(row.get("limit_id"), str(row.get("reason") or "Visible placement limit."))

    for ref in extra_refs:
        add(ref.get("source_id"), ref.get("detail", "Supports the recommendation."))

    return refs


def _rationale(request: dict[str, str], candidates: list[Candidate], allocations: list[dict[str, Any]], unallocated: float, store: DataStore) -> str:
    by_pair = {(candidate.ad_id, candidate.scope_id): candidate for candidate in candidates}
    budget = float(request.get("budget_usd") or 0)
    objective = request["objective"]
    limit = float(request.get("secondary_limit_pct") or 0)
    operator = request.get("secondary_operator") or "<="
    if not allocations:
        if budget == 0:
            return "No additional media budget is available for booking. The observed cohort can still inform a future test after the client reopens a budget."
        pending = [candidate for candidate in candidates if candidate.secondary.get("status") == "pending"]
        if pending:
            row = pending[0].secondary_rows[0] if pending[0].secondary_rows else None
            settle = row.get("settles_on") if row else None
            return f"Keep ${_amount(unallocated)} unallocated because no candidate has a settled secondary result within the limit. Revisit the plan when the pending report settles{f' on {settle}' if settle else ''}."
        return f"Keep ${_amount(unallocated)} unallocated because no eligible placement has confirmed evidence that meets the secondary limit. Reopen a qualifying cap or resolve the missing evidence before booking."

    phrases: list[str] = []
    for allocation in allocations:
        candidate = by_pair[(allocation["ad_variant_id"], allocation["scope"]["scope_id"])]
        amount = allocation["allocation_usd"]
        metric = candidate.primary.get("value")
        if objective == "cost_per_outcome":
            primary_phrase = f"${metric} per outcome" if metric is not None else "confirmed outcomes"
        elif objective == "net_value":
            primary_phrase = f"${metric} net value" if metric is not None else "confirmed net value"
        else:
            primary_phrase = f"{metric} confirmed outcomes" if metric is not None else "confirmed outcomes"
        sec = candidate.secondary.get("value")
        secondary_phrase = f"{sec}% {candidate.secondary.get('name')} against {operator} {limit}%" if sec is not None else "a settled secondary result"
        phrases.append(f"Fund {candidate.ad_id} in {candidate.region} with ${amount}: {primary_phrase}, and {secondary_phrase} meets the limit")
    if len(phrases) > 2:
        placements = [f"{allocation['ad_variant_id']} in {by_pair[(allocation['ad_variant_id'], allocation['scope']['scope_id'])].region} (${allocation['allocation_usd']})" for allocation in allocations]
        lead = by_pair[(allocations[0]["ad_variant_id"], allocations[0]["scope"]["scope_id"])]
        primary_value = lead.primary.get("value")
        metric = f"${primary_value} per outcome" if objective == "cost_per_outcome" and primary_value is not None else "the strongest confirmed primary result"
        secondary_value = lead.secondary.get("value")
        secondary = f"{secondary_value}% {lead.secondary.get('name')}" if secondary_value is not None else "the settled secondary result"
        first_sentence = f"Fund {', '.join(placements)}; the leading placement records {metric}, and {secondary} meets the limit."
    else:
        first_sentence = ". ".join(phrases) + "."
    if unallocated > 0:
        limited = [candidate for candidate in candidates if candidate.limit and candidate.cap_usd is not None and candidate.cap_usd <= 0]
        if limited:
            name = limited[0].ad_id
            tail = f"Leave ${_amount(unallocated)} unallocated; reopening the cap on {name} is the next change that could absorb it."
        else:
            tail = f"Leave ${_amount(unallocated)} unallocated because eligible scope or ad caps bind; raise the next binding cap to use it."
        return f"{first_sentence} {tail}"
    return first_sentence


def plan_case(store: DataStore, request: dict[str, str]) -> tuple[dict[str, str], dict[str, Any]]:
    """Construct one fully deterministic plan and a compact case trace payload."""
    read_ids: set[str] = set()
    candidates = build_candidates(store, request, read_ids)
    allocations, unallocated = allocate(store, request, candidates, read_ids)
    scope_regions = [str(row.get("region") or "") for row in store.index("scopes_by_case", request["case_id"])]
    case_spec = compile_case(request, scope_regions)
    comparisons = analyze_visible_comparisons(store, request, case_spec, candidates, read_ids)
    proposal = propose_test(store, request, case_spec, candidates, allocations)
    if proposal:
        comparisons.append(proposal)
    creatives, extra_refs = recommend_creatives(store, request, case_spec, candidates, allocations)
    for comparison in comparisons:
        comparison_id = comparison.get("comparison_id")
        if comparison_id:
            extra_refs.append({"source_id": comparison_id, "detail": str(comparison_id)})
        for arm_result in comparison.get("arm_results", []):
            delivery_id = str(arm_result.get("delivery_id") or "")
            if delivery_id:
                extra_refs.append({"source_id": delivery_id, "detail": str(arm_result.get("ad_copy") or delivery_id)})
            for metric_name in ("outcome", "secondary"):
                report_id = (arm_result.get(metric_name) or {}).get("report_id")
                if report_id:
                    report_table = "outcome_reports" if metric_name == "outcome" else "secondary_reports"
                    report = store.row(report_table, str(report_id)) or {}
                    extra_refs.append({
                        "source_id": str(report_id),
                        "detail": json.dumps(report, ensure_ascii=False, separators=(",", ":")),
                    })
    evidence = _evidence(store, request, candidates, allocations, read_ids, extra_refs)
    rationale = _rationale(request, candidates, allocations, unallocated, store)
    row = {
        "case_id": request["case_id"],
        "allocations_json": _json(allocations),
        "unallocated_budget_usd": str(_amount(unallocated)),
        "decision_metrics_json": _json([_candidate_metric(candidate) for candidate in sorted(candidates, key=lambda row: (_id_key(row.scope_id), _id_key(row.ad_id)))]),
        "creative_recommendations_json": _json(creatives),
        "comparisons_json": _json(comparisons),
        "evidence_refs_json": _json(evidence),
        "rationale": rationale,
    }
    trace = {
        "case_id": request["case_id"],
        "as_of": request["as_of"],
        "records_read": sorted(read_ids, key=_id_key),
        "allocations": allocations,
        "unallocated_budget_usd": unallocated,
        "candidate_count": len(candidates),
        "fallback": True,
        "receipts": build_case_receipts(request, candidates),
        "tipping_points": build_tipping_points(request, candidates, allocations),
        "rendered_row": row,
    }
    return row, trace
