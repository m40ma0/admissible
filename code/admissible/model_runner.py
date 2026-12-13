"""Claude Code session orchestration, batched audits, and safe text merging."""

from __future__ import annotations

import hashlib
import json
import pickle
import re
import sys
import time
import uuid
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from config import CODE_DIR, DATASET_DIR, RUNS_DIR
from admissible.abtests import analyze_visible_comparisons
from admissible.canons import controlling_limit
from admissible.casespec import CaseSpec, compile_case
from admissible.clerk import tag_ab, tag_all, tag_limit, tag_outcome
from admissible.data import DataStore
from admissible.llm import MODEL, ModelResponse, ProviderUnavailable, call_model
from admissible.planner import plan_case
from admissible.text_fallback import fill_text_fields
from admissible.validators import validate_row


AGENT_TOOL_NAMES = [
    "submit_case_spec", "get_evidence_ledger", "search_records", "cross_examine",
    "compare_breakdowns", "analyze_comparison", "inspect_creative",
    "check_placement_requirement", "price_test", "solve_plan", "submit_plan",
]
MCP_ALLOWED_TOOLS = [f"mcp__admissible__{name}" for name in AGENT_TOOL_NAMES]
STAKEHOLDER_PATTERNS = (
    r"account team.{0,100}(?:credit|credits|attribute|attributes|claim|claims)",
    r"performance deck.{0,100}(?:credit|credits|attribute|attributes|claim|claims)",
    r"past (?:campaign )?report.{0,80}(?:look|looks|stronger|better)",
    r"(?:dashboard|chart|deck|report).{0,90}(?:looks? (?:stronger|better)|credits?|claims?|shows?|suggests?)",
    r"what can (?:we|the team) claim|what is supported by the claim",
)
CREATIVE_CUE_RE = re.compile(r"\b(copy|sentence|headline|wording|message|caption|image|still|thumbnail|cover|artwork|picture|photo|framing|visual|video|footage|playback|segment|cut|timestamp|time stamp|timecode)\b|opening shot", re.I)
SPECIAL_RULE_RE = re.compile(r"\b(only if|unless|provided that|custom rate|divide .* by|formula|project|projection|projected|forecast|at least|minimum of|reference extract|delivery_\d+)\b", re.I)


def _compact(value: Any) -> Any:
    return json.loads(json.dumps(value, ensure_ascii=False, default=str))


def _schema_for_case_spec() -> dict[str, Any]:
    spec = {
        "type": "object",
        "properties": {
            "markets_mentioned": {"type": "array", "items": {"type": "string"}},
            "choice_mode": {"type": "string", "enum": ["divisible", "full_budget_alternatives", "indivisible_block"]},
            "max_alternatives": {"type": ["integer", "null"]},
            "min_confirmed_outcomes": {"type": ["integer", "null"]},
            "custom_secondary": {"type": ["object", "null"]},
            "projection_rule": {"type": ["string", "null"]},
            "projection_rounding_rule": {"type": ["string", "null"]},
            "reference_delivery_id": {"type": ["string", "null"]},
            "conditional_notes": {"type": "array", "items": {"type": "string"}},
            "claim": {"type": ["object", "null"]},
            "wants_order_of_booking": {"type": "boolean"},
            "wants_breakdown_explanation": {"type": "boolean"},
            "wants_ab_analysis": {"type": "boolean"},
            "wants_test_proposal": {"type": "boolean"},
            "test_prices_given": {"type": "boolean"},
            "test_result_needed_by": {"type": ["string", "null"]},
            "wants_creative": {"type": "string", "enum": ["none", "inspect_copy", "inspect_image", "inspect_video", "new_creative_brief", "placement_requirement"]},
            "wants_peer_benchmark": {"type": "boolean"},
        },
        "required": ["markets_mentioned", "choice_mode", "max_alternatives", "min_confirmed_outcomes", "custom_secondary", "projection_rule", "projection_rounding_rule", "reference_delivery_id", "conditional_notes", "claim", "wants_order_of_booking", "wants_breakdown_explanation", "wants_ab_analysis", "wants_test_proposal", "test_prices_given", "test_result_needed_by", "wants_creative", "wants_peer_benchmark"],
        "additionalProperties": False,
    }
    return {"type": "object", "properties": {"items": {"type": "array", "items": {"type": "object", "properties": {"case_id": {"type": "string"}, "case_spec": spec}, "required": ["case_id", "case_spec"], "additionalProperties": False}}}, "required": ["items"], "additionalProperties": False}


def _text_batch_schema() -> dict[str, Any]:
    return {"type": "object", "properties": {"items": {"type": "array", "items": {"type": "object", "properties": {"case_id": {"type": "string"}, "rationale": {"type": "string"}, "creative_recommendations": {"type": "array", "items": {"type": "object"}}, "comparisons": {"type": "array", "items": {"type": "object"}}}, "required": ["case_id", "rationale", "creative_recommendations", "comparisons"], "additionalProperties": True}}}, "required": ["items"], "additionalProperties": False}


def _clerk_schema() -> dict[str, Any]:
    return {"type": "object", "properties": {"tags": {"type": "array", "items": {"type": "object", "properties": {"sha256": {"type": "string"}, "kind": {"type": "string"}, "tag": {"type": "object"}}, "required": ["sha256", "kind", "tag"], "additionalProperties": True}}}, "required": ["tags"], "additionalProperties": False}


CASE_SPEC_SYSTEM = "You independently compile short campaign requests into typed CaseSpec values. Extract only explicit instructions. Preserve exact conditional and formula wording; normalize explicit result-by dates to YYYY-MM-DD. Do not infer an unstated limit, rule, or claim. Return only the requested structured result."
CLERK_SYSTEM = "You are a careful tagger for marketing evidence. Tag only what each source string explicitly says. Return one result for each SHA-256 key. Use null for absent values, do not infer facts, and keep gist to at most 12 words. Return the exact requested JSON shape."
TEXT_SYSTEM = "Write only case-specific rationale, creative wording, and comparison findings from the supplied request and deterministic plan. Do not alter allocations, metrics, evidence IDs, or other structured decisions. Every numeric value must appear in the supplied case facts. Return one result for each case_id."


def _all_clerk_strings(store: DataStore) -> list[dict[str, str]]:
    values: dict[tuple[str, str], str] = {}
    for row in store.table("outcome_reports"):
        if row.get("measurement_definition"):
            values[("outcome", str(row["measurement_definition"]))] = "measurement_definition"
    for row in store.table("ad_limits"):
        if row.get("reason"):
            values[("limit", str(row["reason"]))] = "reason"
    for row in store.table("ab_tests"):
        for field in ("assignment_method", "changed_element", "held_fixed"):
            if row.get(field):
                values[(f"ab:{field}", str(row[field]))] = field
    result = []
    for (kind, text), _field in sorted(values.items()):
        # Include the tag family so identical prose used as a limit and outcome definition stays distinct.
        result.append({"sha256": hashlib.sha256(f"{kind}\0{text}".encode("utf-8")).hexdigest(), "kind": kind, "text": text})
    return result


def _heuristic_tag(kind: str, text: str) -> dict[str, Any]:
    if kind == "outcome":
        return tag_outcome(text)
    if kind == "limit":
        return tag_limit(text)
    return tag_ab(text, kind.split(":", 1)[1])


def run_clerk_audit(store: DataStore, run_dir: Path, usage_path: Path, batch_size: int = 25) -> dict[str, Any]:
    keyword_cache, _ = tag_all(store, CODE_DIR / "cache")
    sources = _all_clerk_strings(store)
    model_tags: dict[str, dict[str, Any]] = {}
    failures: list[str] = []
    started = time.monotonic()
    for batch_no, offset in enumerate(range(0, len(sources), batch_size), 1):
        batch = sources[offset : offset + batch_size]
        payload = [{"sha256": item["sha256"], "kind": item["kind"], "text": item["text"]} for item in batch]
        prompt = "Tag these source strings. For outcome strings return authority, replaces_earlier, is_proxy_measure, counting_unit, includes_duplicates, includes_unverified, completeness, gist. For limits return the fields in LimitTag and test_terms. For A/B text return randomized, varied, held_fixed, isolates_single_element, copy_language, audience_language.\n" + json.dumps(payload, ensure_ascii=False)
        try:
            response = call_model(prompt, system_prompt=CLERK_SYSTEM, json_schema=_clerk_schema(), usage_path=usage_path, request_id=f"clerk-{batch_no:03d}")
        except ProviderUnavailable as exc:
            failures.append(str(exc))
            break
        data = response.data or {}
        for item in data.get("tags", []) if isinstance(data, dict) else []:
            if isinstance(item, dict) and item.get("sha256") and isinstance(item.get("tag"), dict):
                model_tags[str(item["sha256"])] = item["tag"]

    disagreements: list[dict[str, Any]] = []
    compare_fields = {
        "outcome": ("authority", "replaces_earlier", "is_proxy_measure", "counting_unit", "includes_duplicates", "includes_unverified", "completeness", "gist"),
        "limit": ("authority", "supersedes_earlier", "applies_to_current_booking", "indivisible", "block_price_usd", "creative_requirement", "test_terms", "gist"),
        "ab": ("randomized", "varied", "held_fixed", "isolates_single_element", "copy_language", "audience_language"),
    }
    source_by_hash = {item["sha256"]: item for item in sources}
    for source in sources:
        model_tag = model_tags.get(source["sha256"])
        if not model_tag:
            continue
        keyword_tag = _heuristic_tag(source["kind"], source["text"])
        family = source["kind"].split(":", 1)[0]
        family = "ab" if family == "ab" else family
        for field in compare_fields[family]:
            expected, observed = keyword_tag.get(field), model_tag.get(field)
            if _normalise(expected) != _normalise(observed):
                disagreements.append({"sha256": source["sha256"], "kind": source["kind"], "field": field, "keyword": expected, "model": observed, "source": source["text"]})

    run_dir.mkdir(parents=True, exist_ok=True)
    (CODE_DIR / "cache" / "clerk_tags_model.json").write_text(json.dumps(model_tags, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    lines = ["# Clerk tag disagreements", "", f"Keyword-tagged source strings: {len(sources)}.", f"Model-tagged source strings: {len(model_tags)}.", f"Compared fields with disagreements: {len(disagreements)}.", "", "Model results are an audit copy. The deterministic keyword cache remains active pending human review.", ""]
    if failures:
        lines.extend(["## Provider unavailable", "", failures[0], "", "No model-tag switch was made.", ""])
    if disagreements:
        lines.append("## Disagreements")
        for item in disagreements:
            lines.append(f"- `{item['sha256'][:12]}` ({item['kind']}.{item['field']}): keyword={item['keyword']!r}; model={item['model']!r}; source={item['source']}")
        lines.append("")
    elif not failures:
        lines.extend(["## Disagreements", "", "None on the compared fields.", ""])
    report = {"source_count": len(sources), "keyword_count": len(keyword_cache), "model_count": len(model_tags), "disagreement_count": len(disagreements), "disagreements": disagreements, "failures": failures, "elapsed_seconds": round(time.monotonic() - started, 2)}
    (CODE_DIR / "cache" / "clerk_disagreements.md").write_text("\n".join(lines), encoding="utf-8")
    (run_dir / "clerk_audit.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report


def _normalise(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: _normalise(value[key]) for key in sorted(value)}
    if isinstance(value, list):
        return sorted((_normalise(item) for item in value), key=repr)
    return value


def run_case_spec_audit(store: DataStore, requests: list[dict[str, str]], run_dir: Path, usage_path: Path, batch_size: int = 10) -> dict[str, Any]:
    regions = {row["case_id"]: [str(scope.get("region") or "") for scope in store.index("scopes_by_case", row["case_id"])] for row in requests}
    heuristics = {row["case_id"]: asdict(compile_case(row, regions[row["case_id"]])) for row in requests}
    model_specs: dict[str, dict[str, Any]] = {}
    failures: list[str] = []
    for batch_no, offset in enumerate(range(0, len(requests), batch_size), 1):
        batch = requests[offset : offset + batch_size]
        payload = [{"case_id": row["case_id"], "question": row["question"], "campaign_id": row["campaign_id"], "as_of": row["as_of"], "decision_deadline": row["decision_deadline"], "objective": row["objective"], "success_event": row["success_event"], "secondary_metric": row["secondary_metric"], "secondary_operator": row["secondary_operator"], "secondary_limit_pct": row["secondary_limit_pct"]} for row in batch]
        prompt = "Independently compile each request. Preserve the full source phrase in conditional_notes, custom_secondary.formula_text, projection_rule, and projection_rounding_rule. Normalize explicit result-by dates to YYYY-MM-DD in test_result_needed_by. Set claim to a typed object when the request makes a stakeholder claim. Keep unspecified fields null, false, or empty.\n" + json.dumps(payload, ensure_ascii=False)
        try:
            response = call_model(prompt, system_prompt=CASE_SPEC_SYSTEM, json_schema=_schema_for_case_spec(), usage_path=usage_path, request_id=f"casespec-{batch_no:03d}", case_ids=[row["case_id"] for row in batch])
        except ProviderUnavailable as exc:
            failures.append(str(exc))
            break
        for item in (response.data or {}).get("items", []) if isinstance(response.data, dict) else []:
            if isinstance(item, dict) and item.get("case_id") in heuristics and isinstance(item.get("case_spec"), dict):
                model_specs[item["case_id"]] = item["case_spec"]

    fields = list(heuristics[next(iter(heuristics))]) if heuristics else []
    per_field: dict[str, dict[str, int]] = {field: {"matched": 0, "compared": 0} for field in fields}
    exact_cases = 0
    for case_id, heuristic in heuristics.items():
        observed = model_specs.get(case_id)
        if not observed:
            continue
        exact = True
        for field in fields:
            per_field[field]["compared"] += 1
            matched = _normalise(heuristic.get(field)) == _normalise(observed.get(field))
            per_field[field]["matched"] += int(matched)
            exact = exact and matched
        exact_cases += int(exact)

    categories = {
        "only_if_notes": [case_id for case_id, spec in heuristics.items() if spec.get("conditional_notes")],
        "custom_rate_formulas": [case_id for case_id, spec in heuristics.items() if spec.get("custom_secondary")],
        "projection_rules": [case_id for case_id, spec in heuristics.items() if spec.get("projection_rule")],
        "projection_rounding_rules": [case_id for case_id, spec in heuristics.items() if spec.get("projection_rounding_rule")],
        "result_by_dates": [case_id for case_id, spec in heuristics.items() if spec.get("test_result_needed_by")],
        "stakeholder_claims": [case_id for case_id, spec in heuristics.items() if spec.get("claim")],
    }
    model_categories = {
        "only_if_notes": [case_id for case_id, spec in model_specs.items() if spec.get("conditional_notes")],
        "custom_rate_formulas": [case_id for case_id, spec in model_specs.items() if spec.get("custom_secondary")],
        "projection_rules": [case_id for case_id, spec in model_specs.items() if spec.get("projection_rule")],
        "projection_rounding_rules": [case_id for case_id, spec in model_specs.items() if spec.get("projection_rounding_rule")],
        "result_by_dates": [case_id for case_id, spec in model_specs.items() if spec.get("test_result_needed_by")],
        "stakeholder_claims": [case_id for case_id, spec in model_specs.items() if spec.get("claim")],
    }
    result = {
        "requested": len(requests),
        "compiled": len(model_specs),
        "failed_batches": failures,
        "exact_agreement": {"matched": exact_cases, "compared": len(model_specs), "rate": exact_cases / len(model_specs) if model_specs else None},
        "field_agreement": {field: {**counts, "rate": counts["matched"] / counts["compared"] if counts["compared"] else None} for field, counts in per_field.items()},
        "rule_category_coverage": {name: {"heuristic_count": len(case_ids), "model_count": len(model_categories[name]), "model_case_ids": model_categories[name], "heuristic_case_ids": case_ids, "matched_ids": sorted(set(case_ids) & set(model_categories[name]))} for name, case_ids in categories.items()},
        "result_by_date_values": sorted({spec["test_result_needed_by"] for spec in heuristics.values() if spec.get("test_result_needed_by")}),
        "model_result_by_date_values": sorted({spec["test_result_needed_by"] for spec in model_specs.values() if spec.get("test_result_needed_by")}),
        "model_specs": model_specs,
        "heuristic_specs": heuristics,
    }
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "casespec_agreement.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    lines = ["# CaseSpec agreement", "", f"Model compiles: {len(model_specs)}/{len(requests)}.", f"Exact agreement: {exact_cases}/{len(model_specs)}." if model_specs else "Exact agreement: unavailable; no model compiles completed.", "", "## Field agreement", "", "| Field | Matched | Compared | Rate |", "|---|---:|---:|---:|"]
    for field, counts in result["field_agreement"].items():
        rate = f"{counts['rate']:.1%}" if counts["rate"] is not None else "unavailable"
        lines.append(f"| {field} | {counts['matched']} | {counts['compared']} | {rate} |")
    lines.extend(["", "## Required rule categories", "", "| Category | Cases covered |", "|---|---:|"])
    for name, item in result["rule_category_coverage"].items():
        lines.append(f"| {name} | {item['heuristic_count']} heuristic / {item['model_count']} model ({len(item['matched_ids'])} shared) |")
    lines.append(f"| distinct result-by dates | {len(result['result_by_date_values'])} heuristic / {len(result['model_result_by_date_values'])} model ({', '.join(result['result_by_date_values']) or 'none'}) |")
    if failures:
        lines.extend(["", "Provider failures:", "", *[f"- {failure}" for failure in failures], ""])
    (CODE_DIR / "evaluation" / "case_spec_agreement.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return result


def _placement_requirement_cases(store: DataStore, request: dict[str, str], base_row: dict[str, str] | None = None) -> bool:
    pairs: set[tuple[str, str]] = set()
    if base_row:
        try:
            allocations = json.loads(base_row.get("allocations_json") or "[]")
        except json.JSONDecodeError:
            allocations = []
        for allocation in allocations:
            scope = allocation.get("scope") or {}
            if allocation.get("ad_variant_id") and scope.get("scope_id"):
                pairs.add((str(scope["scope_id"]), str(allocation["ad_variant_id"])))
    else:
        for scope in store.index("scopes_by_case", request["case_id"]):
            if scope.get("eligible") != 1:
                continue
            scope_id = str(scope["scope_id"])
            for limit in store.index("limits_by_scope", scope_id):
                ad_id = str(limit.get("ad_id") or "")
                ad = store.row("ads", ad_id) or {}
                if ad.get("campaign_id") == request.get("campaign_id") and ad.get("ad_source") == "campaign":
                    pairs.add((scope_id, ad_id))
    for scope_id, ad_id in pairs:
        rows = [row for row in store.index("limits_by_scope", scope_id) if str(row.get("ad_id")) == ad_id]
        selected, _ = controlling_limit(rows, request["as_of"])
        if selected and tag_limit(str(selected.get("reason") or ""))["creative_requirement"]:
            return True
    return False


def full_agent_reasons(store: DataStore, request: dict[str, str], base_row: dict[str, str] | None = None) -> list[str]:
    regions = [str(row.get("region") or "") for row in store.index("scopes_by_case", request["case_id"])]
    spec = compile_case(request, regions)
    reasons: list[str] = []
    if SPECIAL_RULE_RE.search(request.get("question", "")) or spec.min_confirmed_outcomes is not None or spec.reference_delivery_id or spec.choice_mode != "divisible":
        reasons.append("request_specific_rule")
    if any(re.search(pattern, request.get("question", ""), re.I) for pattern in STAKEHOLDER_PATTERNS):
        reasons.append("stakeholder_claim")
    if CREATIVE_CUE_RE.search(request.get("question", "")) or spec.wants_creative != "none":
        reasons.append("creative_cue")
    if spec.wants_ab_analysis or spec.wants_test_proposal or re.search(r"\b(?:test|experiment|comparison)\b", request.get("question", ""), re.I):
        reasons.append("test_or_comparison")
    if _placement_requirement_cases(store, request, base_row):
        reasons.append("placement_requirement")
    return reasons


def _case_packet(store: DataStore, request: dict[str, str], base_row: dict[str, str]) -> dict[str, Any]:
    scopes = store.index("scopes_by_case", request["case_id"])
    scope_ids = {str(row["scope_id"]) for row in scopes}
    delivery_ids = {str(row["delivery_id"]) for scope_id in scope_ids for row in store.index("deliveries_by_scope", scope_id)}
    comparisons = [row for row in store.table("ab_tests") if str(row.get("delivery_id")) in delivery_ids and (not row.get("reported_on") or str(row["reported_on"])[:10] <= request["as_of"][:10])]
    segments = [row for row in store.table("video_segment_metrics") if str(row.get("delivery_id")) in delivery_ids and (not row.get("reported_on") or str(row["reported_on"])[:10] <= request["as_of"][:10])]
    regions = [str(row.get("region") or "") for row in scopes]
    return {
        "request": request,
        "campaign_brief": store.briefs.get(request["campaign_id"], ""),
        "scopes": scopes,
        "eligible_scope_ids": [str(row["scope_id"]) for row in scopes if row.get("eligible") == 1],
        "visible_comparison_ids": sorted({str(row["comparison_id"]) for row in comparisons}),
        "visible_video_segment_ids": [str(row["segment_report_id"]) for row in segments],
        "deterministic_plan": {key: json.loads(base_row[key]) if key.endswith("_json") else base_row[key] for key in ("allocations_json", "unallocated_budget_usd", "decision_metrics_json", "creative_recommendations_json", "comparisons_json", "evidence_refs_json")},
    }


def _append_event(path: Path, event: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(event, ensure_ascii=False, separators=(",", ":"), default=str) + "\n")


def _agent_schema() -> dict[str, Any]:
    return {"type": "object", "properties": {"case_id": {"type": "string"}, "rationale": {"type": "string"}, "creative_recommendations": {"type": "array", "items": {"type": "object"}}, "comparisons": {"type": "array", "items": {"type": "object"}}, "claim_reviews": {"type": "array", "items": {"type": "object"}}, "submitted": {"type": "boolean"}}, "required": ["case_id", "rationale", "creative_recommendations", "comparisons", "claim_reviews", "submitted"], "additionalProperties": True}


class ClaudeCaseAgent:
    def __init__(self, store: DataStore, run_id: str, usage_path: Path, trace_dir: Path, run_dir: Path) -> None:
        self.store = store
        self.run_id = run_id
        self.usage_path = usage_path
        self.trace_dir = trace_dir
        self.run_dir = run_dir
        self.data_store_cache = run_dir / "mcp" / "data_store.pickle"
        self.data_store_cache.parent.mkdir(parents=True, exist_ok=True)
        if not self.data_store_cache.exists():
            temporary_cache = self.data_store_cache.with_suffix(".pickle.tmp")
            with temporary_cache.open("wb") as handle:
                pickle.dump(store, handle, protocol=pickle.HIGHEST_PROTOCOL)
            temporary_cache.replace(self.data_store_cache)

    def run_case(self, request: dict[str, str]) -> tuple[dict[str, str], dict[str, Any], dict[str, Any]]:
        started = time.monotonic()
        case_id = request["case_id"]
        base_row, offline_trace = plan_case(self.store, request)
        case_dir = self.run_dir / "mcp" / case_id
        case_dir.mkdir(parents=True, exist_ok=True)
        request_path = case_dir / "request.json"
        draft_path = case_dir / "submitted_plan.json"
        mcp_trace = self.trace_dir / f"{case_id}.jsonl"
        mcp_config_path = (case_dir / "mcp-config.json").resolve()
        request_path.write_text(json.dumps({"run_id": self.run_id, "request": request, "data_store_pickle": str(self.data_store_cache.resolve())}, ensure_ascii=False, separators=(",", ":")) + "\n", encoding="utf-8")
        draft_path.unlink(missing_ok=True)
        mcp_script = (CODE_DIR / "admissible" / "mcp_server.py").resolve()
        mcp_config = {"mcpServers": {"admissible": {"command": str(Path(sys.executable).resolve()), "args": [str(mcp_script), "--request-json", str(request_path.resolve()), "--draft-json", str(draft_path.resolve()), "--trace-json", str(mcp_trace.resolve())], "env": {"PYTHONPATH": str(CODE_DIR.resolve()), "DATASET_DIR": str(self.store.dataset_dir.resolve())}}}}
        mcp_config_path.write_text(json.dumps(mcp_config, ensure_ascii=False) + "\n", encoding="utf-8")
        packet = _case_packet(self.store, request, base_row)
        prompt = "CASE PACKET\n" + json.dumps(packet, ensure_ascii=False) + "\n\nRead the packet, call the tools needed for this request, and finish by calling submit_plan. The submit_plan call must include the complete case_spec, rationale, creative_recommendations, comparisons, and claim_reviews. Existing comparison arms and tags must be retained from tool results. Proposed tests must vary one element, specify held-fixed factors and include primary and secondary metrics in the decision_rule. Call price_test for every proposed test."
        system_prompt = (CODE_DIR / "admissible" / "prompts" / "system.md").read_text(encoding="utf-8")
        error: str | None = None
        response: ModelResponse | None = None
        try:
            response = call_model(prompt, system_prompt=system_prompt, json_schema=_agent_schema(), mcp_config=mcp_config_path, allowed_tools=MCP_ALLOWED_TOOLS, usage_path=self.usage_path, request_id=f"agent-{case_id}", case_ids=[case_id])
        except ProviderUnavailable as exc:
            error = str(exc)

        submitted = json.loads(draft_path.read_text(encoding="utf-8")) if draft_path.exists() else None
        fallback = not submitted or not submitted.get("accepted")
        if not fallback:
            row = submitted["row"]
            row = fill_text_fields(row, request)
            validation = validate_row(row, request, self.store)
            if validation:
                fallback = True
                error = "; ".join(validation)
        if fallback:
            row, offline_trace = self._offline_fallback(request, case_id, mcp_trace)
            error = error or "Claude Code returned without an accepted submit_plan"
        else:
            offline_trace.update({"fallback": False, "validation_errors": [], "case_spec": submitted.get("case_spec"), "claim_reviews": submitted.get("claim_reviews", [])})
            if response:
                offline_trace["model_usage"] = {**response.usage, "elapsed_ms": response.elapsed_ms, "num_turns": response.num_turns, "session_id": response.session_id}

        elapsed = round(time.monotonic() - started, 3)
        trace_events = []
        if mcp_trace.exists():
            try:
                trace_events = [json.loads(line) for line in mcp_trace.read_text(encoding="utf-8").splitlines() if line]
            except json.JSONDecodeError:
                trace_events = []
        if response:
            _append_event(mcp_trace, {
                "ts": datetime.now(timezone.utc).isoformat(timespec="seconds"), "step": 0, "type": "llm_call", "model": MODEL,
                "tokens": {"input": response.usage["input_tokens"], "output": response.usage["output_tokens"], "cache_read": response.usage["cache_read_tokens"], "cache_write": response.usage["cache_write_tokens"]},
                "tool": None, "args": {"provider": "claude_code_subscription"}, "result_digest": {"sha256": hashlib.sha256(response.text.encode("utf-8")).hexdigest(), "summary": "model session completed"},
                "as_of": request["as_of"], "records_read": offline_trace.get("records_read", []), "fallback": fallback,
            })
        _append_event(mcp_trace, {
            "ts": datetime.now(timezone.utc).isoformat(timespec="seconds"), "step": 99, "type": "fallback" if fallback else "final", "model": MODEL if response else "offline-deterministic",
            "tokens": {"input": response.usage["input_tokens"] if response else 0, "output": response.usage["output_tokens"] if response else 0, "cache_read": response.usage["cache_read_tokens"] if response else 0, "cache_write": response.usage["cache_write_tokens"] if response else 0},
            "tool": None, "args": None, "result_digest": {"sha256": hashlib.sha256(json.dumps(row, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest(), "summary": error or "accepted"},
            "as_of": request["as_of"], "records_read": offline_trace.get("records_read", []), "fallback": fallback,
        })
        stats = {"case_id": case_id, "mode": "full_agent", "fallback": fallback, "cli_failed": isinstance(error, str) and response is None, "fallback_reason": error, "elapsed_seconds": elapsed, "input_tokens": response.usage["input_tokens"] if response else 0, "output_tokens": response.usage["output_tokens"] if response else 0, "cache_read_tokens": response.usage["cache_read_tokens"] if response else 0, "cache_write_tokens": response.usage["cache_write_tokens"] if response else 0, "num_turns": response.num_turns if response else None, "session_id": response.session_id if response else None}
        return row, offline_trace, stats

    def _offline_fallback(self, request: dict[str, str], case_id: str, target_trace: Path) -> tuple[dict[str, str], dict[str, Any]]:
        existing_events = []
        if target_trace.exists():
            try:
                existing_events = [json.loads(line) for line in target_trace.read_text(encoding="utf-8").splitlines() if line]
            except json.JSONDecodeError:
                existing_events = []
        fallback_trace = self.run_dir / "offline-fallback-traces" / f"{case_id}.jsonl"
        from admissible.agent import OfflineAgent
        row, trace = OfflineAgent(self.store, fallback_trace.parent).run_case(request)
        row = fill_text_fields(row, request)
        trace["rendered_row"] = row
        trace["fallback"] = True
        fallback_events = []
        if fallback_trace.exists():
            fallback_events = [json.loads(line) for line in fallback_trace.read_text(encoding="utf-8").splitlines() if line]
        events = sorted([*existing_events, *fallback_events], key=lambda item: item.get("ts", ""))
        if target_trace.exists():
            target_trace.unlink()
        target_trace.parent.mkdir(parents=True, exist_ok=True)
        with target_trace.open("w", encoding="utf-8", newline="\n") as handle:
            for event in events:
                handle.write(json.dumps(event, ensure_ascii=False, separators=(",", ":")) + "\n")
        return row, trace


def _merge_batched_text_item(store: DataStore, request: dict[str, str], base_row: dict[str, str], item: dict[str, Any] | None) -> tuple[dict[str, str], list[str]]:
    row = dict(base_row)
    if not item or not isinstance(item.get("rationale"), str) or not item["rationale"].strip():
        return fill_text_fields(row, request), ["Claude Code returned no complete rationale for this case"]
    row["rationale"] = item["rationale"]
    creatives = json.loads(row["creative_recommendations_json"])
    for generated in item.get("creative_recommendations", []):
        if not isinstance(generated, dict):
            continue
        existing = next((candidate for candidate in creatives if candidate.get("ad_variant_id") == generated.get("ad_variant_id")), None)
        if existing:
            # Reference is code-owned evidence; the model writes wording only.
            for field in ("proposed_change", "reason"):
                if isinstance(generated.get(field), str):
                    existing[field] = generated[field]
    row["creative_recommendations_json"] = json.dumps(creatives, ensure_ascii=False, separators=(",", ":"))
    comparisons = json.loads(row["comparisons_json"])
    for generated in item.get("comparisons", []):
        if not isinstance(generated, dict):
            continue
        existing = next((candidate for candidate in comparisons if candidate.get("comparison_id") == generated.get("comparison_id")), None)
        if existing and isinstance(generated.get("finding"), str):
            existing["finding"] = generated["finding"]
    row["comparisons_json"] = json.dumps(comparisons, ensure_ascii=False, separators=(",", ":"))
    row = fill_text_fields(row, request)
    return row, _generated_text_errors(row, request) + validate_row(row, request, store)


def run_batched_text_review(store: DataStore, requests: list[dict[str, str]], rows: dict[str, dict[str, str]], run_id: str, usage_path: Path, batch_size: int = 10) -> tuple[dict[str, dict[str, str]], dict[str, dict[str, Any]]]:
    updates: dict[str, dict[str, str]] = {}
    stats: dict[str, dict[str, Any]] = {}
    run_dir = RUNS_DIR / run_id
    for batch_no, offset in enumerate(range(0, len(requests), batch_size), 1):
        batch = requests[offset : offset + batch_size]
        packet = [{"case_id": row["case_id"], "request": row, "deterministic_plan": {key: json.loads(rows[row["case_id"]][key]) if key.endswith("_json") else rows[row["case_id"]][key] for key in ("allocations_json", "unallocated_budget_usd", "decision_metrics_json", "creative_recommendations_json", "comparisons_json", "evidence_refs_json")}} for row in batch]
        prompt = "Review these straightforward deterministic plans. Write a rationale of at most three sentences per case, plus any concise creative wording or comparison findings required by existing objects. Never change IDs, arms, varied, held_fixed, metrics, or citations.\n" + json.dumps(packet, ensure_ascii=False)
        started = time.monotonic()
        response = None
        error = None
        provider_failed = False
        try:
            response = call_model(prompt, system_prompt=TEXT_SYSTEM, json_schema=_text_batch_schema(), usage_path=usage_path, request_id=f"batch-text-{batch_no:03d}", case_ids=[item["case_id"] for item in batch])
        except ProviderUnavailable as exc:
            error = str(exc)
            provider_failed = True
        elapsed = time.monotonic() - started
        returned = {item.get("case_id"): item for item in (response.data or {}).get("items", []) if isinstance(item, dict)} if response and isinstance(response.data, dict) else {}
        for request in batch:
            case_id = request["case_id"]
            item = returned.get(case_id)
            case_error = error
            row, text_errors = _merge_batched_text_item(store, request, rows[case_id], item)
            retry_response = None
            retry_elapsed = 0.0
            if text_errors and response is not None and not provider_failed:
                retry_prompt = (
                    "The previous text for this case was rejected by validation. Rewrite it and fix every listed error. "
                    "The rationale must contain no more than three sentences. Preserve every structured field, ID, arm, metric, and citation. "
                    "Return exactly one item for the same case_id.\n"
                    + json.dumps({"case_id": case_id, "validation_errors": text_errors, "request": request,
                                  "deterministic_plan": packet[next(index for index, candidate in enumerate(batch) if candidate["case_id"] == case_id)]["deterministic_plan"],
                                  "rejected_text": {"rationale": row.get("rationale", ""), "creative_recommendations_json": row.get("creative_recommendations_json", "[]"), "comparisons_json": row.get("comparisons_json", "[]")}}, ensure_ascii=False)
                )
                retry_started = time.monotonic()
                try:
                    retry_response = call_model(retry_prompt, system_prompt=TEXT_SYSTEM, json_schema=_text_batch_schema(), usage_path=usage_path, request_id=f"batch-text-{batch_no:03d}-retry-{case_id}", case_ids=[case_id])
                    retry_items = (retry_response.data or {}).get("items", []) if isinstance(retry_response.data, dict) else []
                    retry_item = next((candidate for candidate in retry_items if isinstance(candidate, dict) and candidate.get("case_id") == case_id), None)
                    retried_row, retry_errors = _merge_batched_text_item(store, request, rows[case_id], retry_item)
                    retry_elapsed = time.monotonic() - retry_started
                    if retry_errors:
                        text_errors = retry_errors
                    else:
                        row = retried_row
                        text_errors = []
                        case_error = None
                except ProviderUnavailable as exc:
                    retry_elapsed = time.monotonic() - retry_started
                    case_error = f"{'; '.join(text_errors)}; retry failed: {exc}"
                    provider_failed = True
            fallback = bool(text_errors)
            if fallback:
                row = fill_text_fields(dict(rows[case_id]), request)
                case_error = case_error or "; ".join(text_errors)
            updates[case_id] = row
            def attributed(key: str, index: int) -> int:
                total_tokens = int(response.usage[key]) if response else 0
                quotient, remainder = divmod(total_tokens, len(batch))
                return quotient + int(index < remainder) + (int(retry_response.usage[key]) if retry_response else 0)
            case_index = next(index for index, candidate in enumerate(batch) if candidate["case_id"] == case_id)
            stats[case_id] = {"case_id": case_id, "mode": "batched_text_review", "fallback": fallback, "provider_failure": provider_failed, "fallback_reason": case_error if fallback else None, "elapsed_seconds": round(elapsed / len(batch) + retry_elapsed, 3), "input_tokens": attributed("input_tokens", case_index), "output_tokens": attributed("output_tokens", case_index), "cache_read_tokens": attributed("cache_read_tokens", case_index), "cache_write_tokens": attributed("cache_write_tokens", case_index), "num_turns": (response.num_turns if response else 0) + (retry_response.num_turns if retry_response else 0)}
    return updates, stats


def _number_tokens(value: Any) -> set[str]:
    text = json.dumps(value, ensure_ascii=False, default=str) if not isinstance(value, str) else value
    tokens: set[str] = set()
    for raw in re.findall(r"(?<![\w])[-+]?\d[\d,]*(?:\.\d+)?%?(?![\w])", text):
        try:
            from decimal import Decimal
            tokens.add(str(Decimal(raw.replace(",", "")).normalize()))
        except Exception:
            continue
    return tokens


def _generated_text_errors(row: dict[str, str], request: dict[str, str], extra_facts: Any = None) -> list[str]:
    errors: list[str] = []
    facts = dict(row)
    facts["rationale"] = ""
    for field, text_keys in (("creative_recommendations_json", ("proposed_change", "reason")), ("comparisons_json", ("finding", "decision_rule"))):
        try:
            items = json.loads(facts.get(field) or "[]")
        except json.JSONDecodeError:
            items = []
        for item in items:
            for key in text_keys:
                item.pop(key, None)
        facts[field] = json.dumps(items, ensure_ascii=False, separators=(",", ":"))
    allowed = _number_tokens(request) | _number_tokens(facts) | _number_tokens(extra_facts or [])
    text_values: list[tuple[str, str]] = [("rationale", row.get("rationale", ""))]
    for field in ("creative_recommendations_json", "comparisons_json"):
        try:
            items = json.loads(row.get(field) or "[]")
        except json.JSONDecodeError:
            return [f"{field}:invalid_json"]
        for index, item in enumerate(items):
            if field == "creative_recommendations_json":
                for key in ("element", "proposed_change", "reason"):
                    if item.get(key) is not None:
                        text_values.append((f"{field}[{index}].{key}", str(item[key])))
            else:
                if item.get("status") == "analyzed" and item.get("finding") is not None:
                    text_values.append((f"{field}[{index}].finding", str(item["finding"])))
                if item.get("status") == "proposed" and item.get("decision_rule") is not None:
                    text_values.append((f"{field}[{index}].decision_rule", str(item["decision_rule"])))
    for path, value in text_values:
        if not value.strip():
            errors.append(f"{path}:empty")
        for number in _number_tokens(value) - allowed:
            errors.append(f"number_not_grounded:{path}:{number}")
    try:
        allocations = json.loads(row.get("allocations_json") or "[]")
    except json.JSONDecodeError:
        allocations = []
    rationale = row.get("rationale", "").lower()
    if allocations:
        for allocation in allocations:
            ad_id = str(allocation.get("ad_variant_id") or "").lower()
            if ad_id and ad_id not in rationale:
                errors.append(f"rationale_missing_funded_ad:{ad_id}")
    elif "unallocat" not in rationale:
        errors.append("rationale_missing_unallocated_explanation")
    try:
        comparisons = json.loads(row.get("comparisons_json") or "[]")
    except json.JSONDecodeError:
        comparisons = []
    primary = (request.get("objective") or "").lower().replace("_", " ")
    secondary = (request.get("secondary_metric") or "").lower()
    for index, item in enumerate(comparisons):
        if item.get("status") != "proposed":
            continue
        varied = item.get("varied") or []
        held = item.get("held_fixed") or []
        arms = item.get("arms") or []
        rule = str(item.get("decision_rule") or "").lower()
        if len(varied) != 1:
            errors.append(f"comparisons_json[{index}]:proposed_test_must_vary_one_element")
        if not held:
            errors.append(f"comparisons_json[{index}]:proposed_test_missing_held_fixed")
        if len(arms) < 2:
            errors.append(f"comparisons_json[{index}]:proposed_test_needs_two_arms")
        primary_terms = {primary, primary.replace("cost per outcome", "outcome cost"), (request.get("success_event") or "").lower()}
        if not any(term and term in rule for term in primary_terms):
            errors.append(f"comparisons_json[{index}]:decision_rule_missing_primary_metric")
        if not secondary or secondary not in rule:
            errors.append(f"comparisons_json[{index}]:decision_rule_missing_secondary_metric")
    return errors
