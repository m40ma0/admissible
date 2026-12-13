"""Budget allocation under eligibility, scope, and ad-specific caps."""

from __future__ import annotations

import re
from fractions import Fraction
from typing import Any

from .canons import controlling_limit
from .data import DataStore
from .metrics import Candidate


def _money(value: Any) -> float:
    try:
        return float(value) if value is not None else 0.0
    except (TypeError, ValueError):
        return 0.0


def _price_from_reason(reason: str | None) -> float | None:
    match = re.search(r"\$\s*([0-9]+(?:\.[0-9]+)?)", reason or "")
    return float(match.group(1)) if match else None


def _rank(candidate: Candidate, objective: str, outcome_value: float) -> tuple[Any, ...]:
    outcomes = candidate.qualifying_outcomes
    spend = candidate.spend_usd
    if objective == "cost_per_outcome":
        ratio = Fraction(str(spend)) / outcomes if outcomes > 0 else Fraction(10**9, 1)
        return ratio, _id_key(candidate.scope_id), _id_key(candidate.ad_id)
    if objective == "net_value":
        net = outcomes * outcome_value - spend
        rate = Fraction(str(net)) / Fraction(str(spend)) if spend > 0 else Fraction(-10**9, 1)
        return -rate, _id_key(candidate.scope_id), _id_key(candidate.ad_id)
    rate = Fraction(outcomes, 1) / Fraction(str(spend)) if spend > 0 else Fraction(0, 1)
    return -rate, _id_key(candidate.scope_id), _id_key(candidate.ad_id)


def _id_key(value: Any) -> tuple[str, int]:
    text = str(value)
    suffix = "".join(char for char in text if char.isdigit())
    return text.rstrip("0123456789"), int(suffix or -1)


def allocate(
    store: DataStore,
    request: dict[str, str],
    candidates: list[Candidate],
    read_ids: set[str],
) -> tuple[list[dict[str, Any]], float]:
    """Greedily book fundable placements; caps nest and remaining scope room is shared."""
    as_of = request["as_of"]
    budget = _money(request.get("budget_usd"))
    outcome_value = _money(request.get("outcome_value_usd")) - _money(request.get("incentive_cost_usd"))
    scopes = [row for row in store.index("scopes_by_case", request["case_id"]) if row.get("eligible") == 1]
    scope_room = {str(row["scope_id"]): _money(row.get("max_spend_usd")) for row in scopes}
    limits_by_candidate: dict[tuple[str, str], dict[str, Any] | None] = {}

    for candidate in candidates:
        limit, rulings = controlling_limit(candidate.limit_rows, as_of)
        candidate.limit = limit
        candidate.rulings.extend(rulings)
        for row in candidate.limit_rows:
            if row.get("reported_on") is None or str(row.get("reported_on"))[:10] <= as_of[:10]:
                read_ids.add(str(row["limit_id"]))
        if limit:
            read_ids.add(str(limit["limit_id"]))
            # `remaining_capacity` is a fulfillment/slot count, not dollars; the
            # spend cap is max_spend_usd (case_01 and case_16).
            candidate.cap_usd = _money(limit.get("max_spend_usd")) if limit.get("max_spend_usd") is not None else None
            if candidate.cap_usd is None:
                candidate.cap_usd = 0.0
        limits_by_candidate[(candidate.ad_id, candidate.scope_id)] = limit

        if candidate.primary.get("status") != "confirmed":
            candidate.not_fundable_reason = "primary_not_settled"
        elif candidate.secondary.get("status") != "confirmed" or candidate.secondary.get("meets_limit") is not True:
            candidate.not_fundable_reason = "secondary_pending_or_failing"
        elif limit and candidate.cap_usd == 0:
            candidate.not_fundable_reason = "ad_limit_zero"
        elif scope_room.get(candidate.scope_id, 0) <= 0:
            candidate.not_fundable_reason = "scope_closed"
        else:
            candidate.fundable = True

    ranked = sorted(
        (candidate for candidate in candidates if candidate.fundable),
        key=lambda candidate: _rank(candidate, request["objective"], outcome_value),
    )
    remaining = budget
    allocations: list[dict[str, Any]] = []
    booked_blocks: set[tuple[str, str]] = set()
    for candidate in ranked:
        if remaining <= 0:
            break
        scope_available = scope_room.get(candidate.scope_id, 0)
        ad_available = candidate.cap_usd if candidate.cap_usd is not None else remaining
        limit = limits_by_candidate.get((candidate.ad_id, candidate.scope_id))
        reason = (limit or {}).get("reason", "")
        indivisible = any(term in str(reason).lower() for term in ("indivisible", "no partial placement", "book the full block"))
        block_price = _price_from_reason(reason) if indivisible else None
        pair = (candidate.ad_id, candidate.scope_id)
        if indivisible:
            if pair in booked_blocks or block_price is None:
                continue
            if min(remaining, scope_available, ad_available) < block_price:
                continue
            amount = block_price
            booked_blocks.add(pair)
        else:
            amount = min(remaining, scope_available, ad_available)
        amount = round(amount, 2)
        if amount <= 0:
            continue
        allocations.append({
            "ad_variant_id": candidate.ad_id,
            "scope": {"scope_id": candidate.scope_id},
            "allocation_usd": int(amount) if amount.is_integer() else amount,
        })
        remaining = round(remaining - amount, 2)
        scope_room[candidate.scope_id] = round(scope_available - amount, 2)
        if candidate.cap_usd is not None:
            candidate.cap_usd = round(candidate.cap_usd - amount, 2)
            if candidate.cap_usd <= 0:
                candidate.fundable = False
                candidate.not_fundable_reason = "ad_limit_exhausted"
    allocations.sort(key=lambda item: (_id_key(item["scope"]["scope_id"]), _id_key(item["ad_variant_id"])))
    unallocated = round(remaining, 2)
    return allocations, int(unallocated) if unallocated.is_integer() else unallocated
