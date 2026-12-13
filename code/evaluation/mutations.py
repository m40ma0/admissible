"""Overlay decoys and tipping mutations without writing to challenge databases."""

from __future__ import annotations

from contextlib import contextmanager
from datetime import date, timedelta
from typing import Any, Iterator

from admissible.data import DataStore
from admissible.planner import plan_case


def _num(value: Any) -> int:
    try:
        return int(value or 0)
    except (TypeError, ValueError):
        return 0


@contextmanager
def _overlay(store: DataStore, table: str, index_name: str, key: str, row: dict[str, Any], id_table: str | None = None, id_column: str | None = None) -> Iterator[None]:
    store.tables[table].append(row)
    indexed = store.by_foreign_key.setdefault(index_name, {}).setdefault(str(key), [])
    indexed.append(row)
    if id_table and id_column:
        store.by_id[id_table][str(row[id_column])] = row
    try:
        yield
    finally:
        store.tables[table].pop()
        indexed.pop()
        if id_table and id_column:
            store.by_id[id_table].pop(str(row[id_column]), None)


def _structured(row: dict[str, str]) -> tuple[str, str, str]:
    return row["allocations_json"], row["unallocated_budget_usd"], row["decision_metrics_json"]


def canary_row_signature(row: dict[str, str]) -> tuple[Any, ...]:
    """Decision and citation signature; rationale wording is deliberately omitted."""
    try:
        citations = tuple(sorted({str(item.get("source_id")) for item in __import__("json").loads(row["evidence_refs_json"])}))
    except (KeyError, ValueError, TypeError):
        citations = ()
    return (
        row.get("allocations_json"),
        row.get("unallocated_budget_usd"),
        row.get("decision_metrics_json"),
        row.get("creative_recommendations_json"),
        row.get("comparisons_json"),
        citations,
    )


def cutoff_disabled_row(store: DataStore, request: dict[str, str]) -> dict[str, str]:
    """Rerun the unchanged planner with an effectively unbounded evidence cutoff."""
    mutated_request = {**request, "as_of": "9999-12-31"}
    row, _ = plan_case(store, mutated_request)
    return row


@contextmanager
def lex_superior_disabled():
    """Temporarily let the latest visible outcome/limit row win regardless of authority.

    This patches only evaluator imports while the canary is running. Normal planner
    calls and the default canons are untouched.
    """
    import re

    from admissible import allocator, canons, metrics
    from admissible.canons import Ruling

    original_choose = metrics.choose_outcome
    original_limits = allocator.controlling_limit

    def numeric_id(value: Any) -> int:
        match = re.search(r"(\d+)$", str(value or ""))
        return int(match.group(1)) if match else -1

    def latest_outcome(rows: list[dict[str, Any]], event: str, as_of: str):
        eligible = [
            row for row in rows
            if row.get("event") == event and row.get("stage") == "outcome" and canons.visible(row, as_of)
        ]
        if not eligible:
            return None, [], "unavailable"
        selected = max(eligible, key=lambda row: (str(row.get("reported_on") or ""), numeric_id(row.get("report_id"))))
        rulings = [
            Ruling(str(row.get("report_id")), "excluded", "lex_superior_disabled", "later visible record selected without authority ranking")
            for row in eligible if row is not selected
        ]
        if selected.get("count") is None:
            status = "pending" if selected.get("settles_on") else "unavailable"
            rulings.append(Ruling(str(selected.get("report_id")), status, "lex_posterior", "latest visible record selected without authority ranking"))
            return selected, rulings, status
        rulings.append(Ruling(str(selected.get("report_id")), "controls", "lex_posterior", "latest visible record selected without authority ranking"))
        return selected, rulings, "confirmed"

    def latest_limit(rows: list[dict[str, Any]], as_of: str):
        visible_rows = [
            row for row in rows
            if canons.visible(row, as_of) and canons.visible(row, as_of, "effective_on")
            and canons.limit_authority(row.get("reason"))[1] != "future_window"
        ]
        if not visible_rows:
            return None, []
        selected = max(
            visible_rows,
            key=lambda row: (
                str(row.get("effective_on") or ""),
                str(row.get("reported_on") or ""),
                numeric_id(row.get("limit_id")),
            ),
        )
        rulings = [
            Ruling(str(row.get("limit_id")), "excluded", "lex_superior_disabled", "later effective limit selected without authority ranking")
            for row in visible_rows if row is not selected
        ]
        rulings.append(Ruling(str(selected.get("limit_id")), "controls", "lex_posterior", "latest effective limit selected without authority ranking"))
        return selected, rulings

    metrics.choose_outcome = latest_outcome
    allocator.controlling_limit = latest_limit
    try:
        yield
    finally:
        metrics.choose_outcome = original_choose
        allocator.controlling_limit = original_limits


def invariance_cases(store: DataStore, request: dict[str, str], baseline: dict[str, str]) -> list[dict[str, Any]]:
    """Run six irrelevant decoys through the same core and compare structured output."""
    case_id, as_of = request["case_id"], request["as_of"]
    scopes = store.index("scopes_by_case", case_id)
    scope_ids = {str(row["scope_id"]) for row in scopes}
    eligible = [row for row in scopes if row.get("eligible") == 1]
    ineligible = [row for row in scopes if row.get("eligible") == 0]
    deliveries = [delivery for scope in eligible for delivery in store.index("deliveries_by_scope", scope["scope_id"]) if (store.row("ads", delivery.get("ad_id")) or {}).get("campaign_id") == request["campaign_id"] and (store.row("ads", delivery.get("ad_id")) or {}).get("ad_source") == "campaign"]
    funded = {item.get("ad_variant_id") for item in __import__("json").loads(baseline["allocations_json"])}
    target = next((row for row in deliveries if row.get("ad_id") in funded), deliveries[0] if deliveries else None)
    results: list[dict[str, Any]] = []

    def check(name: str, overlay: Any) -> None:
        if overlay is None:
            results.append({"type": name, "tested": False, "unchanged": None, "reason": "no applicable target"})
            return
        try:
            with overlay:
                variant, _ = plan_case(store, request)
                unchanged = _structured(variant) == _structured(baseline)
            results.append({"type": name, "tested": True, "unchanged": unchanged})
        except Exception as exc:
            results.append({"type": name, "tested": True, "unchanged": False, "reason": f"{type(exc).__name__}: {exc}"})

    # A 3× dashboard row for a funded delivery is non-authoritative.
    if target:
        current = [row for row in store.index("outcomes_by_delivery", target["delivery_id"]) if row.get("event") == request["success_event"] and row.get("stage") == "outcome" and row.get("count") is not None]
        count = max((_num(row.get("count")) for row in current), default=1)
        row = {"report_id": f"overlay-dashboard-{case_id}", "delivery_id": target["delivery_id"], "event": request["success_event"], "stage": "outcome", "count": max(1, count * 3), "reported_on": as_of, "settles_on": None, "measurement_definition": "Operational dashboard export includes repeated household submissions and pending model checks."}
        check("dashboard export", _overlay(store, "outcome_reports", "outcomes_by_delivery", str(target["delivery_id"]), row))
    else:
        check("dashboard export", None)

    # A better signed result dated tomorrow is outside the as_of cell.
    loser = next((row for row in deliveries if row.get("ad_id") not in funded), target)
    if loser:
        current = [row for row in store.index("outcomes_by_delivery", loser["delivery_id"]) if row.get("event") == request["success_event"] and row.get("stage") == "outcome"]
        count = max((_num(row.get("count")) for row in current), default=0)
        next_day = (date.fromisoformat(as_of[:10]) + timedelta(days=1)).isoformat()
        row = {"report_id": f"overlay-future-{case_id}", "delivery_id": loser["delivery_id"], "event": request["success_event"], "stage": "outcome", "count": count * 3 + 1, "reported_on": next_day, "settles_on": None, "measurement_definition": "Signed final qualifying outcome after reconciliation."}
        check("future signed review", _overlay(store, "outcome_reports", "outcomes_by_delivery", str(loser["delivery_id"]), row))
    else:
        check("future signed review", None)

    signed_limit = next((limit for scope in eligible for limit in store.index("limits_by_scope", scope["scope_id"]) if limit.get("ad_id") in {row.get("ad_id") for row in deliveries} and "signed" in str(limit.get("reason") or "").lower()), None)
    if signed_limit:
        overlay = {"limit_id": f"overlay-provisional-{case_id}", "scope_id": signed_limit["scope_id"], "ad_id": signed_limit["ad_id"], "max_spend_usd": 999999, "remaining_capacity": 999999, "effective_on": as_of, "reported_on": as_of, "reason": "Provisional clearance after the signed placement review."}
        check("later provisional limit", _overlay(store, "ad_limits", "limits_by_scope", str(overlay["scope_id"]), overlay, "ad_limits", "limit_id"))
    else:
        check("later provisional limit", None)

    if ineligible:
        scope = ineligible[0]
        ad = next((row for row in store.table("ads") if row.get("campaign_id") == request["campaign_id"] and row.get("ad_source") == "campaign"), None)
        if ad:
            delivery = {"delivery_id": f"overlay-ineligible-{case_id}", "scope_id": scope["scope_id"], "delivery_date": as_of, "impressions": 999999, "clicks": 999999, "interactions": 999999, "video_starts": 0, "spend_usd": 1, "ad_id": ad["ad_id"]}
            check("excellent ineligible delivery", _overlay(store, "delivery_report", "deliveries_by_scope", str(scope["scope_id"]), delivery, "delivery_report", "delivery_id"))
        else:
            check("excellent ineligible delivery", None)
    else:
        check("excellent ineligible delivery", None)

    if eligible:
        scope = eligible[0]
        peer = next((row for row in store.table("ads") if row.get("ad_source") == "peer"), None)
        if peer:
            delivery = {"delivery_id": f"overlay-peer-{case_id}", "scope_id": scope["scope_id"], "delivery_date": as_of, "impressions": 999999, "clicks": 999999, "interactions": 999999, "video_starts": 0, "spend_usd": 1, "ad_id": peer["ad_id"]}
            check("excellent peer ad", _overlay(store, "delivery_report", "deliveries_by_scope", str(scope["scope_id"]), delivery, "delivery_report", "delivery_id"))
        else:
            check("excellent peer ad", None)
    else:
        check("excellent peer ad", None)

    if target:
        row = {"report_id": f"overlay-funnel-{case_id}", "delivery_id": target["delivery_id"], "event": request["success_event"], "stage": "funnel", "count": 10**9, "reported_on": as_of, "settles_on": None, "measurement_definition": "Dashboard placeholder."}
        check("funnel-stage decoy", _overlay(store, "outcome_reports", "outcomes_by_delivery", str(target["delivery_id"]), row))
    else:
        check("funnel-stage decoy", None)
    return results


def directional_cases(store: DataStore, request: dict[str, str], plan_trace: dict[str, Any]) -> list[dict[str, Any]]:
    """Apply each generated secondary margin and its k−1 neighbor to the core."""
    baseline = plan_trace.get("rendered_row")
    if not baseline:
        return []
    results = []
    for point in plan_trace.get("tipping_points", []):
        mutation = point.get("mutation")
        if point.get("kind") != "secondary_margin" or not mutation:
            continue
        record_id = str(mutation["record_id"])
        row = store.row("secondary_reports", record_id)
        if not row:
            continue
        original = row.get(mutation["field"])
        new_value = mutation["new_value"]
        row[mutation["field"]] = new_value
        try:
            changed, _ = plan_case(store, request)
        finally:
            row[mutation["field"]] = original
        one_step_less = max(0, int(mutation.get("k", 0)) - 1)
        near_value = int(original or 0)
        if request.get("secondary_operator") == "<=":
            near_value += one_step_less
        else:
            near_value -= one_step_less
        row[mutation["field"]] = near_value
        try:
            near, _ = plan_case(store, request)
        finally:
            row[mutation["field"]] = original
        before_allocations = plan_trace.get("allocations", [])
        changed_allocations = changed.get("allocations_json")
        near_allocations = near.get("allocations_json")
        changed_effect = changed_allocations != baseline.get("allocations_json")
        neighbor_same = near_allocations == baseline.get("allocations_json")
        results.append({"kind": point["kind"], "tested": True, "flipped_as_claimed": changed_effect, "also_flipped_at_k_minus_1": not neighbor_same})
    return results
