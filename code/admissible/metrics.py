"""Metric reconstruction for each campaign-ad placement candidate."""

from __future__ import annotations

from dataclasses import dataclass, field
from fractions import Fraction
from typing import Any

from .canons import Ruling, choose_outcome, choose_secondary
from .data import DataStore


@dataclass
class Candidate:
    ad_id: str
    scope_id: str
    region: str
    delivery_ids: list[str]
    spend_usd: float
    qualifying_outcomes: int
    primary: dict[str, Any]
    secondary: dict[str, Any]
    outcome_rows: list[dict[str, Any]] = field(default_factory=list)
    secondary_rows: list[dict[str, Any]] = field(default_factory=list)
    rulings: list[Ruling] = field(default_factory=list)
    limit_rows: list[dict[str, Any]] = field(default_factory=list)
    limit: dict[str, Any] | None = None
    cap_usd: float | None = None
    fundable: bool = False
    not_fundable_reason: str | None = None


def _float(value: Any, default: float = 0.0) -> float:
    try:
        return float(value) if value is not None else default
    except (TypeError, ValueError):
        return default


def _rate(numerator: int, denominator: int) -> float | None:
    return round(numerator / denominator * 100, 2) if denominator else None


def build_candidates(store: DataStore, request: dict[str, str], read_ids: set[str]) -> list[Candidate]:
    """Build every campaign ad × eligible scope row; event/stage are the statute check."""
    as_of = request["as_of"]
    event = request["success_event"]
    metric_name = request["secondary_metric"]
    objective = request["objective"]
    operator = request["secondary_operator"]
    secondary_limit = _float(request.get("secondary_limit_pct"))
    outcomes_by_delivery: dict[str, tuple[dict[str, Any] | None, str]] = {}
    secondary_by_delivery: dict[str, tuple[dict[str, Any] | None, str]] = {}
    candidates: list[Candidate] = []

    scopes = sorted(store.index("scopes_by_case", request["case_id"]), key=lambda row: _id_key(row["scope_id"]))
    for scope in scopes:
        read_ids.add(str(scope["scope_id"]))
        if scope.get("eligible") != 1:
            continue
        deliveries = [row for row in store.index("deliveries_by_scope", scope["scope_id"]) if _ad_campaign(store, row.get("ad_id"), request["campaign_id"])]
        grouped: dict[str, list[dict[str, Any]]] = {}
        for delivery in deliveries:
            grouped.setdefault(str(delivery["ad_id"]), []).append(delivery)
        for ad_id, ad_deliveries in sorted(grouped.items(), key=lambda item: _id_key(item[0])):
            delivery_ids = sorted((str(row["delivery_id"]) for row in ad_deliveries), key=_id_key)
            selected_outcomes: list[dict[str, Any] | None] = []
            selected_secondaries: list[dict[str, Any] | None] = []
            outcomes_status: list[str] = []
            secondary_status: list[str] = []
            candidate_rulings: list[Ruling] = []
            for delivery_id in delivery_ids:
                read_ids.add(delivery_id)
                if delivery_id not in outcomes_by_delivery:
                    report_rows = store.index("outcomes_by_delivery", delivery_id)
                    selected, rulings, status = choose_outcome(report_rows, event, as_of)
                    outcomes_by_delivery[delivery_id] = (selected, status)
                    candidate_rulings.extend(rulings)
                    if selected:
                        read_ids.add(str(selected["report_id"]))
                selected, status = outcomes_by_delivery[delivery_id]
                selected_outcomes.append(selected)
                outcomes_status.append(status)

                if delivery_id not in secondary_by_delivery:
                    report_rows = store.index("secondary_by_delivery", delivery_id)
                    selected_secondary, secondary_state = choose_secondary(report_rows, metric_name, as_of)
                    secondary_by_delivery[delivery_id] = (selected_secondary, secondary_state)
                selected_secondary, secondary_state = secondary_by_delivery[delivery_id]
                selected_secondaries.append(selected_secondary)
                secondary_status.append(secondary_state)
                if selected_secondary:
                    read_ids.add(str(selected_secondary["report_id"]))

            spend = sum(_float(row.get("spend_usd")) for row in ad_deliveries)
            known_counts = [int(row["count"]) for row in selected_outcomes if row is not None and row.get("count") is not None]
            outcome_count = sum(known_counts)
            if any(state == "pending" for state in outcomes_status):
                outcome_state = "pending"
            elif any(state == "partial_window" for state in outcomes_status):
                outcome_state = "partial_window"
            elif outcomes_status and all(state == "confirmed" for state in outcomes_status):
                outcome_state = "confirmed"
            elif any(state == "confirmed" for state in outcomes_status):
                outcome_state = "partial_window"
            else:
                outcome_state = "unavailable"

            if objective == "cost_per_outcome":
                primary_value = round(spend / outcome_count, 2) if outcome_count > 0 and outcome_state == "confirmed" else None
                primary = {"name": "cost_per_outcome", "value": primary_value, "unit": "USD", "status": outcome_state if primary_value is not None else ("unavailable" if outcome_count == 0 and outcome_state == "confirmed" else outcome_state)}
            elif objective == "net_value":
                outcome_value = _float(request.get("outcome_value_usd"))
                incentive = _float(request.get("incentive_cost_usd"))
                value = round(outcome_count * (outcome_value - incentive) - spend, 2) if outcome_state == "confirmed" else None
                primary = {"name": "net_value", "value": value, "unit": "USD", "status": outcome_state}
            else:
                value = outcome_count if outcome_state == "confirmed" else None
                primary = {"name": "max_confirmed_outcomes", "value": value, "unit": "count", "status": outcome_state}

            nums = [int(row["numerator"]) for row in selected_secondaries if row is not None and row.get("numerator") is not None]
            dens = [int(row["denominator"]) for row in selected_secondaries if row is not None and row.get("denominator") is not None]
            if any(state == "pending" for state in secondary_status):
                secondary_state = "pending"
                secondary_value = None
            elif any(state == "partial_window" for state in secondary_status):
                secondary_state = "partial_window"
                secondary_value = _rate(sum(nums), sum(dens)) if nums and dens else None
            elif secondary_status and all(state == "confirmed" for state in secondary_status):
                secondary_state = "confirmed"
                secondary_value = _rate(sum(nums), sum(dens)) if len(nums) == len(selected_secondaries) and len(dens) == len(selected_secondaries) else None
                if secondary_value is None:
                    secondary_state = "unavailable"
            elif any(state == "confirmed" for state in secondary_status):
                secondary_state = "partial_window"
                secondary_value = _rate(sum(nums), sum(dens)) if nums and dens else None
            else:
                secondary_state = "unavailable"
                secondary_value = None
            if secondary_value is None:
                meets_limit = None
            else:
                ratio = Fraction(sum(nums), sum(dens)) if sum(dens) else None
                limit_fraction = Fraction(str(secondary_limit)) / 100
                meets_limit = (ratio <= limit_fraction) if operator == "<=" else (ratio >= limit_fraction)
            secondary = {
                "name": metric_name,
                "value": secondary_value,
                "unit": "percent",
                "status": secondary_state,
                "operator": operator,
                "limit": secondary_limit,
                "meets_limit": meets_limit,
            }
            if nums and dens:
                secondary["numerator"] = sum(nums)
                secondary["denominator"] = sum(dens)

            limit_rows = [row for row in store.index("limits_by_scope", scope["scope_id"]) if str(row.get("ad_id")) == ad_id]
            candidate = Candidate(
                ad_id=ad_id,
                scope_id=str(scope["scope_id"]),
                region=str(scope.get("region") or ""),
                delivery_ids=delivery_ids,
                spend_usd=spend,
                qualifying_outcomes=outcome_count,
                primary=primary,
                secondary=secondary,
                outcome_rows=[row for row in selected_outcomes if row],
                secondary_rows=[row for row in selected_secondaries if row],
                rulings=candidate_rulings,
                limit_rows=limit_rows,
            )
            candidates.append(candidate)
    return candidates


def _ad_campaign(store: DataStore, ad_id: Any, campaign_id: str) -> bool:
    ad = store.row("ads", str(ad_id))
    return bool(ad and ad.get("campaign_id") == campaign_id and ad.get("ad_source") == "campaign")


def _id_key(value: Any) -> tuple[str, int]:
    text = str(value)
    suffix = "".join(char for char in text if char.isdigit())
    return text.rstrip("0123456789"), int(suffix or -1)
