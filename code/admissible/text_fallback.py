"""Plain factual text used when Claude Code cannot complete a case."""

from __future__ import annotations

import json
from typing import Any


def fill_text_fields(row: dict[str, str], request: dict[str, str]) -> dict[str, str]:
    output = dict(row)
    creatives = json.loads(output.get("creative_recommendations_json") or "[]")
    for creative in creatives:
        ad_id = str(creative.get("ad_variant_id") or "")
        facts = creative.get("evidence") or {}
        copy = facts.get("ad_copy") or ""
        media = facts.get("media_path") or creative.get("reference") or ""
        creative["proposed_change"] = creative.get("proposed_change") or (
            f"Review the source ad copy: {copy}" if copy else f"Review the source media record: {media}."
        )
        creative["reason"] = creative.get("reason") or f"The selected creative facts come from ad record {ad_id}."
    output["creative_recommendations_json"] = json.dumps(creatives, ensure_ascii=False, separators=(",", ":"))

    comparisons = json.loads(output.get("comparisons_json") or "[]")
    for comparison in comparisons:
        if comparison.get("finding"):
            continue
        arms = comparison.get("arm_results") or []
        descriptions = []
        for arm in arms:
            outcome = arm.get("outcome") or {}
            secondary = arm.get("secondary") or {}
            outcome_value = outcome.get("count")
            outcome_text = f"{outcome_value} {outcome.get('event')} outcomes" if outcome_value is not None else f"{outcome.get('status')} {outcome.get('event')} outcome evidence"
            secondary_text = (
                f"{secondary.get('numerator')}/{secondary.get('denominator')} {secondary.get('metric')}"
                if secondary.get("numerator") is not None and secondary.get("denominator") is not None
                else f"{secondary.get('status')} {secondary.get('metric')} evidence"
            )
            descriptions.append(f"{arm.get('arm_id')} ({arm.get('ad_variant_id')}) has {outcome_text} and {secondary_text}")
        comparison["finding"] = "; ".join(descriptions) + "." if descriptions else f"Visible source arms: {', '.join(comparison.get('arms') or [])}."
    output["comparisons_json"] = json.dumps(comparisons, ensure_ascii=False, separators=(",", ":"))

    allocated = json.loads(output.get("allocations_json") or "[]")
    if not output.get("rationale") or (not allocated and "unallocat" not in output.get("rationale", "").lower()):
        if allocated:
            lead = allocated[0]
            output["rationale"] = f"The deterministic plan funds {lead.get('ad_variant_id')} in {lead.get('scope', {}).get('scope_id')} with ${lead.get('allocation_usd')}."
        else:
            output["rationale"] = f"The deterministic plan leaves ${output.get('unallocated_budget_usd', '0')} unallocated at the {request.get('as_of')} evidence cutoff."
    return output
