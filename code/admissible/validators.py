"""Deterministic output, number, evidence, and allocation checks."""

from __future__ import annotations

import json
import re
from decimal import Decimal
from typing import Any

from config import OUTPUT_HEADER
from .data import DataStore


JSON_FIELDS = OUTPUT_HEADER[1:2] + OUTPUT_HEADER[3:7]


def _source_exists(store: DataStore, source_id: str) -> bool:
    if source_id.startswith("case_"):
        return any(row.get("case_id") == source_id for row in store.requests + store.samples)
    for table in ("case_scopes", "delivery_report", "ads", "outcome_reports", "secondary_reports", "ad_limits", "ab_tests", "video_segment_metrics"):
        if store.row(table, source_id):
            return True
    return source_id.startswith("ab-test_") and any(row.get("comparison_id") == source_id for row in store.table("ab_tests"))


def validate_row(row: dict[str, str], request: dict[str, str], store: DataStore) -> list[str]:
    errors: list[str] = []
    if row.get("case_id") != request.get("case_id"):
        errors.append("case_id_mismatch")
    parsed: dict[str, list[dict[str, Any]]] = {}
    for field in JSON_FIELDS:
        try:
            value = json.loads(row.get(field, ""))
            if not isinstance(value, list) or any(not isinstance(item, dict) for item in value):
                errors.append(f"{field}:not_array_of_objects")
            else:
                parsed[field] = value
        except (json.JSONDecodeError, TypeError):
            errors.append(f"{field}:invalid_json")
    try:
        allocated = sum(Decimal(str(item["allocation_usd"])) for item in parsed.get("allocations_json", []))
        unallocated = Decimal(row["unallocated_budget_usd"])
        budget = Decimal(str(request["budget_usd"]))
        if allocated + unallocated != budget:
            errors.append("budget_does_not_reconcile")
    except (KeyError, ArithmeticError, ValueError):
        errors.append("budget_value_invalid")

    scopes = {str(row["scope_id"]): row for row in store.index("scopes_by_case", request["case_id"])}
    ads = store.by_id["ads"]
    for allocation in parsed.get("allocations_json", []):
        ad_id = str(allocation.get("ad_variant_id"))
        scope_id = str((allocation.get("scope") or {}).get("scope_id"))
        scope = scopes.get(scope_id)
        ad = ads.get(ad_id)
        if not scope or scope.get("eligible") != 1:
            errors.append(f"ineligible_scope:{scope_id}")
        if not ad or ad.get("campaign_id") != request.get("campaign_id") or ad.get("ad_source") != "campaign":
            errors.append(f"unfundable_ad:{ad_id}")

    for citation in parsed.get("evidence_refs_json", []):
        source_id = str(citation.get("source_id", ""))
        if not _source_exists(store, source_id):
            errors.append(f"unknown_source:{source_id}")

    rationale = row.get("rationale", "")
    if len(re.findall(r"[.!?](?:\s|$)", rationale)) > 3:
        errors.append("rationale_over_three_sentences")
    return errors
