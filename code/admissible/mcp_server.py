"""Per-case read-only evidence tools exposed over MCP stdio."""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import math
import pickle
import re
import shutil
import subprocess
import sys
import tempfile
from decimal import Decimal, InvalidOperation
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from config import DATASET_DIR
from admissible.canons import controlling_limit
from admissible.casespec import CaseSpec, compile_case
from admissible.clerk import tag_limit
from admissible.data import DataStore
from admissible.planner import plan_case
from admissible.tools import CaseTools
from admissible.validators import validate_row


MAX_TOOL_CALLS = 12
IMAGE_LIMIT_BYTES = 7_000_000


def _test_timing(terms: dict[str, Any] | None, needed_by: str | None) -> dict[str, Any]:
    if not needed_by:
        return {}
    result: dict[str, Any] = {"needed_by": needed_by}
    if not terms:
        result["deadline_check_status"] = "missing_test_timing_terms"
        return result
    minimum = terms.get("min_recipients_per_arm")
    per_day = terms.get("assigned_per_arm_per_day")
    review_days = terms.get("review_days_after_delivery")
    start_date = terms.get("start_date")
    if not isinstance(minimum, (int, float)) or not isinstance(per_day, (int, float)) or per_day <= 0 or not isinstance(review_days, (int, float)) or not start_date:
        result["deadline_check_status"] = "missing_test_timing_terms"
        return result
    delivery_days = math.ceil(minimum / per_day)
    result_date = date.fromisoformat(str(start_date)) + timedelta(days=delivery_days + int(review_days))
    result.update({
        "delivery_days": delivery_days,
        "result_date": result_date.isoformat(),
        "fits_deadline": result_date <= date.fromisoformat(needed_by),
    })
    return result


TOOL_DEFINITIONS: list[dict[str, Any]] = [
    {"name": "submit_case_spec", "description": "Submit the extracted CaseSpec and receive field differences from the deterministic compiler.", "inputSchema": {"type": "object", "properties": {"case_spec": {"type": "object"}}, "required": ["case_spec"]}},
    {"name": "get_evidence_ledger", "description": "Return eligible campaign candidates, selected metrics, statuses, fundability and receipts.", "inputSchema": {"type": "object", "properties": {"scope_filter": {"type": ["array", "null"], "items": {"type": "string"}}}}},
    {"name": "search_records", "description": "Search visible records in this case's evidence graph using field/value filters.", "inputSchema": {"type": "object", "properties": {"filters": {"type": "object"}, "limit": {"type": "integer", "minimum": 1, "maximum": 100}}}},
    {"name": "cross_examine", "description": "Check a stakeholder claim against visible outcome and delivery records.", "inputSchema": {"type": "object", "properties": {"claim": {"type": "object"}}, "required": ["claim"]}},
    {"name": "compare_breakdowns", "description": "Compare eligible scope metrics by one supported placement dimension.", "inputSchema": {"type": "object", "properties": {"dimension": {"type": ["string", "null"]}}}},
    {"name": "analyze_comparison", "description": "Analyze an existing cutoff-visible A/B comparison and its exact arm records.", "inputSchema": {"type": "object", "properties": {"comparison_id": {"type": "string"}}, "required": ["comparison_id"]}},
    {"name": "inspect_creative", "description": "Return ad copy, CTA, media path, visible segment metrics, and attached image content where available.", "inputSchema": {"type": "object", "properties": {"ad_id": {"type": "string"}, "focus": {"type": ["string", "null"]}, "delivery_id": {"type": ["string", "null"]}}, "required": ["ad_id"]}},
    {"name": "check_placement_requirement", "description": "Return the controlling creative requirement for an ad and scope, plus its media evidence.", "inputSchema": {"type": "object", "properties": {"ad_id": {"type": "string"}, "scope_id": {"type": "string"}}, "required": ["ad_id", "scope_id"]}},
    {"name": "price_test", "description": "Compute the cost and budget/deadline fit of the model's proposed test. Does not choose or write arms.", "inputSchema": {"type": "object", "properties": {"arms": {"type": "array", "items": {"type": "string"}}, "varied": {"type": "array", "items": {"type": "string"}}, "held_fixed": {"type": "array", "items": {"type": "string"}}, "decision_rule": {"type": "string"}}, "required": ["arms", "varied", "held_fixed", "decision_rule"]}},
    {"name": "solve_plan", "description": "Run deterministic allocation and metric code; return the immutable structured plan and decision facts.", "inputSchema": {"type": "object", "properties": {}}},
    {"name": "submit_plan", "description": "Submit model-authored text and proposed comparisons. Code validates it and renders allocations, metrics, and citations.", "inputSchema": {"type": "object", "properties": {"case_spec": {"type": "object"}, "rationale": {"type": "string"}, "creative_recommendations": {"type": "array", "items": {"type": "object"}}, "comparisons": {"type": "array", "items": {"type": "object"}}, "claim_reviews": {"type": "array", "items": {"type": "object"}}}, "required": ["case_spec", "rationale", "creative_recommendations", "comparisons", "claim_reviews"]}},
]


def _jsonrpc(message: dict[str, Any], *, result: Any = None, error: dict[str, Any] | None = None) -> dict[str, Any]:
    response: dict[str, Any] = {"jsonrpc": "2.0", "id": message.get("id")}
    if error is not None:
        response["error"] = error
    else:
        response["result"] = result
    return response


def _number_tokens(value: Any) -> set[str]:
    text = json.dumps(value, ensure_ascii=False, default=str) if not isinstance(value, str) else value
    found: set[str] = set()
    for raw in re.findall(r"(?<![\w])[-+]?\d[\d,]*(?:\.\d+)?%?(?![\w])", text):
        token = raw.replace(",", "").rstrip("%")
        try:
            found.add(str(Decimal(token).normalize()))
        except InvalidOperation:
            continue
    return found


def _timestamp(ms: Any) -> str:
    value = int(ms or 0)
    seconds = value / 1000
    minutes = int(seconds // 60)
    remainder = seconds - minutes * 60
    if remainder.is_integer():
        return f"{minutes:02d}:{int(remainder):02d}"
    return f"{minutes:02d}:{remainder:04.1f}".rstrip("0").rstrip(".")


class CaseMCP:
    def __init__(self, request_path: Path, draft_path: Path, trace_path: Path) -> None:
        request_doc = json.loads(request_path.read_text(encoding="utf-8"))
        cache_path = request_doc.get("data_store_pickle")
        if cache_path:
            with Path(cache_path).open("rb") as handle:
                store = pickle.load(handle)
            if not isinstance(store, DataStore):
                raise TypeError("MCP DataStore cache did not contain a DataStore")
            self.store = store
        else:
            self.store = DataStore(DATASET_DIR)
        self.request: dict[str, str] = request_doc["request"]
        self.run_id = request_doc["run_id"]
        self.draft_path = draft_path
        self.trace_path = trace_path
        regions = [str(row.get("region") or "") for row in self.store.index("scopes_by_case", self.request["case_id"])]
        self.case_spec = compile_case(self.request, regions)
        self.tools = CaseTools(self.store, self.request, self.case_spec)
        self.base_row: dict[str, str] | None = None
        self.plan_trace: dict[str, Any] | None = None
        self.tool_call_count = 0
        self.tool_outputs: list[Any] = []
        self.priced_test_signatures: set[tuple[str, ...]] = set()

    def _absolute_media_refs(self, value: Any) -> Any:
        media_root = (self.store.dataset_dir.resolve() / "media").resolve()
        if isinstance(value, dict):
            return {key: self._absolute_media_refs(child) if key not in {"media_path", "creative", "reference"} else self._absolute_media_value(child, media_root) for key, child in value.items()}
        if isinstance(value, list):
            return [self._absolute_media_refs(child) for child in value]
        return value

    def _absolute_media_value(self, value: Any, media_root: Path) -> Any:
        if not isinstance(value, str) or not value.strip():
            return value
        candidate_path = Path(value).expanduser()
        candidate = candidate_path.resolve() if candidate_path.is_absolute() else (self.store.dataset_dir.resolve() / candidate_path).resolve()
        if candidate == media_root or media_root in candidate.parents:
            return str(candidate)
        return value

    def _trace(self, step: int, event_type: str, tool: str, args: Any, result: Any = None) -> None:
        rendered = json.dumps(result, ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=str) if result is not None else ""
        records: set[str] = set()

        def scan(value: Any) -> None:
            if isinstance(value, dict):
                for key, child in value.items():
                    if key.endswith("_id") and child is not None:
                        records.add(str(child))
                    scan(child)
            elif isinstance(value, list):
                for child in value:
                    scan(child)

        scan(result)
        self.trace_path.parent.mkdir(parents=True, exist_ok=True)
        event = {
            "ts": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "step": step,
            "type": event_type,
            "model": "claude-sonnet-5-5",
            "tokens": {"input": 0, "output": 0, "cache_read": 0, "cache_write": 0},
            "tool": tool,
            "args": args,
            "result_digest": {"sha256": hashlib.sha256(rendered.encode("utf-8")).hexdigest(), "summary": rendered[:180]},
            "as_of": self.request["as_of"],
            "records_read": sorted(records),
            "fallback": False,
        }
        with self.trace_path.open("a", encoding="utf-8", newline="\n") as handle:
            handle.write(json.dumps(event, ensure_ascii=False, separators=(",", ":")) + "\n")

    def _base_plan(self) -> tuple[dict[str, str], dict[str, Any]]:
        if self.base_row is None or self.plan_trace is None:
            self.base_row, self.plan_trace = plan_case(self.store, self.request)
        return self.base_row, self.plan_trace

    def _visible_records(self, filters: dict[str, Any], limit: int) -> list[dict[str, Any]]:
        records = self.tools.search_records(filters)
        return records[: max(1, min(limit, 100))]

    def _image_content(self, ad_id: str, delivery_id: str | None = None) -> list[dict[str, Any]]:
        ad = self.store.row("ads", ad_id)
        if not ad or not ad.get("media_path"):
            return []
        media = (self.store.dataset_dir / str(ad["media_path"])).resolve()
        root = (self.store.dataset_dir / "media").resolve()
        if root not in media.parents or not media.exists():
            return []
        if media.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}:
            data = media.read_bytes()
            mime = {".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".png": "image/png", ".webp": "image/webp"}[media.suffix.lower()]
        elif media.suffix.lower() == ".mp4" and shutil.which("ffmpeg"):
            start_seconds = 0.0
            if delivery_id:
                segments = [row for row in self.store.index("segments_by_delivery", delivery_id) if not row.get("reported_on") or str(row["reported_on"])[:10] <= self.request["as_of"][:10]]
                if segments:
                    start_seconds = max(0, int(segments[0].get("segment_start_ms") or 0)) / 1000
            try:
                result = subprocess.run(
                    [shutil.which("ffmpeg") or "ffmpeg", "-v", "error", "-ss", str(start_seconds), "-i", str(media), "-frames:v", "1", "-f", "image2pipe", "-vcodec", "mjpeg", "pipe:1"],
                    capture_output=True,
                    timeout=12,
                    check=False,
                )
            except (subprocess.TimeoutExpired, OSError):
                return []
            if result.returncode:
                return []
            data, mime = result.stdout, "image/jpeg"
        else:
            return []
        if not data or len(data) > IMAGE_LIMIT_BYTES:
            return []
        return [{"type": "image", "data": base64.b64encode(data).decode("ascii"), "mimeType": mime}]

    def _price_test(self, proposal: dict[str, Any]) -> dict[str, Any]:
        rows = []
        for scope in self.store.index("scopes_by_case", self.request["case_id"]):
            scope_id = str(scope["scope_id"])
            limits_by_ad: dict[str, list[dict[str, Any]]] = {}
            for row in self.store.index("limits_by_scope", scope_id):
                limits_by_ad.setdefault(str(row.get("ad_id")), []).append(row)
            for limits in limits_by_ad.values():
                selected, _ = controlling_limit(limits, self.request["as_of"])
                terms = tag_limit(str((selected or {}).get("reason") or ""))["test_terms"]
                if terms:
                    rows.append(terms)
        media_per_arm = next((item.get("media_per_arm_usd") for item in rows if item.get("media_per_arm_usd") is not None), None)
        one_time_fee = next((item.get("one_time_fees_usd") for item in rows if item.get("one_time_fees_usd") is not None), 0)
        question_price = re.search(r"\$\s*(\d+(?:\.\d+)?)\s*(?:of media\s+)?(?:for each arm|per arm|[- ]per[- ]arm)", self.request.get("question", ""), re.I)
        if media_per_arm is None and question_price:
            media_per_arm = float(question_price.group(1))
        result: dict[str, Any] = {"priced": media_per_arm is not None}
        if media_per_arm is None:
            return result
        base, _ = self._base_plan()
        allocations = json.loads(base["allocations_json"])
        allocated = sum(float(item.get("allocation_usd") or 0) for item in allocations)
        budget = float(self.request.get("budget_usd") or 0)
        available = round(budget - allocated, 2)
        estimated = round(len(proposal.get("arms") or []) * float(media_per_arm) + float(one_time_fee or 0), 2)
        result.update({
            "media_per_arm_usd": media_per_arm,
            "one_time_fees_usd": one_time_fee,
            "estimated_cost_usd": estimated,
            "available_for_test_usd": available,
            "fits_budget": estimated <= available,
        })
        needed_by = self.case_spec.test_result_needed_by
        if needed_by:
            timing_terms = next((item for item in rows if item.get("min_recipients_per_arm") is not None or item.get("assigned_per_arm_per_day") is not None), None)
            result.update(_test_timing(timing_terms, needed_by))
        return result

    def _merge_draft(self, draft: dict[str, Any]) -> dict[str, Any]:
        base, _ = self._base_plan()
        row = dict(base)
        errors: list[str] = []
        spec_result = self.tools.submit_case_spec(draft.get("case_spec") or {})
        if not spec_result.get("accepted"):
            errors.append("case_spec_mismatch:" + json.dumps(spec_result.get("diff"), ensure_ascii=False, sort_keys=True))
        rationale = draft.get("rationale")
        if not isinstance(rationale, str) or not rationale.strip():
            errors.append("rationale_missing")
        else:
            row["rationale"] = rationale.strip()

        creative = json.loads(row["creative_recommendations_json"])
        proposed_creative = draft.get("creative_recommendations") or []
        for item in proposed_creative:
            ad_id = item.get("ad_variant_id")
            existing = next((value for value in creative if value.get("ad_variant_id") == ad_id), None)
            if existing is None:
                errors.append(f"creative_ad_not_in_baseline:{ad_id}")
                continue
            # References and source IDs come from the deterministic creative/evidence layer.
            for field in ("element", "proposed_change", "reason"):
                value = item.get(field)
                if value is not None:
                    existing[field] = str(value)
        row["creative_recommendations_json"] = json.dumps(creative, ensure_ascii=False, separators=(",", ":"))

        comparisons = json.loads(row["comparisons_json"])
        proposals = draft.get("comparisons") or []
        for item in proposals:
            comparison_id = item.get("comparison_id")
            existing = next((value for value in comparisons if value.get("comparison_id") == comparison_id and comparison_id is not None), None)
            if existing:
                if isinstance(item.get("finding"), str):
                    existing["finding"] = item["finding"]
                continue
            if item.get("status") != "proposed":
                errors.append("unknown_comparison_id")
                continue
            varied = item.get("varied") or []
            if len(varied) != 1:
                errors.append("proposed_test_must_vary_one_element")
                continue
            arms = item.get("arms") or []
            held_fixed = item.get("held_fixed") or []
            decision_rule = item.get("decision_rule")
            if len(arms) < 2 or not isinstance(decision_rule, str) or not decision_rule.strip():
                errors.append("proposed_test_incomplete")
                continue
            priced = self._price_test(item)
            if tuple(sorted(str(arm) for arm in arms)) not in self.priced_test_signatures:
                errors.append("price_test_not_called_for_proposal")
            comparisons.append({
                "status": "proposed",
                "comparison_id": None,
                "arms": arms,
                "varied": varied,
                "held_fixed": held_fixed,
                "decision_rule": decision_rule,
                **{key: value for key, value in priced.items() if key not in {"priced"}},
            })
        row["comparisons_json"] = json.dumps(comparisons, ensure_ascii=False, separators=(",", ":"))

        grounding_facts = dict(row)
        grounding_facts["rationale"] = ""
        for field, text_keys in (("creative_recommendations_json", ("proposed_change", "reason")), ("comparisons_json", ("finding", "decision_rule"))):
            try:
                items = json.loads(grounding_facts.get(field) or "[]")
            except json.JSONDecodeError:
                items = []
            for item in items:
                for key in text_keys:
                    item.pop(key, None)
            grounding_facts[field] = json.dumps(items, ensure_ascii=False, separators=(",", ":"))
        allowed = _number_tokens(self.request) | _number_tokens(grounding_facts) | _number_tokens(self.tool_outputs)
        for field in ("rationale",):
            errors.extend(_ungrounded_numbers(row[field], allowed, field))
        for field, content in (("creative_recommendations_json", creative), ("comparisons_json", comparisons)):
            for index, item in enumerate(content):
                for key in ("element", "proposed_change", "reason", "finding", "decision_rule"):
                    if isinstance(item.get(key), str):
                        errors.extend(_ungrounded_numbers(item[key], allowed, f"{field}[{index}].{key}"))
        errors.extend(_ungrounded_numbers(json.dumps(draft.get("claim_reviews") or [], ensure_ascii=False), allowed, "claim_reviews"))
        if not row.get("rationale", "").strip():
            errors.append("rationale_missing")
        allocations = json.loads(row["allocations_json"])
        for allocation in allocations:
            ad_id = str(allocation.get("ad_variant_id") or "")
            if ad_id and ad_id.lower() not in row["rationale"].lower():
                errors.append(f"rationale_does_not_name_funded_ad:{ad_id}")
        if not allocations and "unallocat" not in row["rationale"].lower():
            errors.append("rationale_does_not_explain_unallocated_budget")
        for index, item in enumerate(creative):
            if not str(item.get("proposed_change") or "").strip() or not str(item.get("reason") or "").strip():
                errors.append(f"creative_recommendations_json[{index}]:text_missing")
        for index, item in enumerate(comparisons):
            if item.get("status") == "analyzed" and not str(item.get("finding") or "").strip():
                errors.append(f"comparisons_json[{index}]:finding_missing")
            if item.get("status") == "proposed":
                varied = item.get("varied") or []
                held_fixed = item.get("held_fixed") or []
                arms = item.get("arms") or []
                rule = str(item.get("decision_rule") or "").lower()
                if len(varied) != 1:
                    errors.append(f"comparisons_json[{index}]:proposed_test_must_vary_one_element")
                if not held_fixed:
                    errors.append(f"comparisons_json[{index}]:proposed_test_missing_held_fixed")
                if len(arms) < 2:
                    errors.append(f"comparisons_json[{index}]:proposed_test_needs_two_arms")
                primary = (self.request.get("objective") or "").lower().replace("_", " ")
                secondary = (self.request.get("secondary_metric") or "").lower()
                primary_terms = {primary, primary.replace("cost per outcome", "outcome cost"), (self.request.get("success_event") or "").lower()}
                if not any(term and term in rule for term in primary_terms):
                    errors.append(f"comparisons_json[{index}]:decision_rule_missing_primary_metric")
                if not secondary or secondary not in rule:
                    errors.append(f"comparisons_json[{index}]:decision_rule_missing_secondary_metric")
        if self.case_spec.wants_test_proposal and not any(item.get("status") == "proposed" for item in comparisons):
            errors.append("requested_test_proposal_missing")
        errors.extend(validate_row(row, self.request, self.store))
        return {"row": row, "errors": sorted(set(errors)), "accepted": not errors}

    def call_tool(self, name: str, arguments: dict[str, Any]) -> tuple[Any, list[dict[str, Any]]]:
        self.tool_call_count += 1
        if self.tool_call_count > MAX_TOOL_CALLS:
            raise ValueError(f"tool-call cap {MAX_TOOL_CALLS} reached")
        if name == "submit_case_spec":
            submitted = arguments.get("case_spec") or {}
            result = self.tools.submit_case_spec(submitted)
            self.tool_outputs.append(result)
            return result, []
        if name == "get_evidence_ledger":
            result = self.tools.get_evidence_ledger(arguments.get("scope_filter"))
            self.tool_outputs.append(result)
            return result, []
        if name == "search_records":
            result = self._visible_records(arguments.get("filters") or {}, int(arguments.get("limit") or 50))
            self.tool_outputs.append(result)
            return result, []
        if name == "cross_examine":
            result = self.tools.cross_examine(arguments.get("claim") or {})
            self.tool_outputs.append(result)
            return result, []
        if name == "compare_breakdowns":
            if self.tools.candidates is None:
                self.tools.get_evidence_ledger()
            result = self.tools.compare_breakdowns(arguments.get("dimension"))
            self.tool_outputs.append(result)
            return result, []
        if name == "analyze_comparison":
            if self.tools.candidates is None:
                self.tools.get_evidence_ledger()
            result = self.tools.analyze_comparison(str(arguments["comparison_id"]))
            self.tool_outputs.append(result)
            return result, []
        if name == "inspect_creative":
            ad_id = str(arguments["ad_id"])
            result = self.tools.inspect_creative(ad_id, arguments.get("delivery_id"))
            self.tool_outputs.append(result)
            images = self._image_content(ad_id, arguments.get("delivery_id"))
            return result, images
        if name == "check_placement_requirement":
            ad_id, scope_id = str(arguments["ad_id"]), str(arguments["scope_id"])
            result = self.tools.check_placement_requirement(ad_id, scope_id)
            self.tool_outputs.append(result)
            return result, self._image_content(ad_id)
        if name == "price_test":
            result = self._price_test(arguments)
            self.priced_test_signatures.add(tuple(sorted(str(arm) for arm in (arguments.get("arms") or []))))
            self.tool_outputs.append(result)
            return result, []
        if name == "solve_plan":
            row, trace = self._base_plan()
            result = {"allocations": json.loads(row["allocations_json"]), "unallocated_budget_usd": row["unallocated_budget_usd"], "decision_metrics": json.loads(row["decision_metrics_json"]), "comparisons": json.loads(row["comparisons_json"]), "creative_recommendations": json.loads(row["creative_recommendations_json"]), "evidence_refs": json.loads(row["evidence_refs_json"]), "receipts": trace.get("receipts", []), "tipping_points": trace.get("tipping_points", [])}
            self.tool_outputs.append(result)
            return result, []
        if name == "submit_plan":
            result = self._merge_draft(arguments)
            if result["accepted"]:
                document = {"case_id": self.request["case_id"], "case_spec": arguments.get("case_spec"), "claim_reviews": arguments.get("claim_reviews") or [], **result}
                self.draft_path.parent.mkdir(parents=True, exist_ok=True)
                self.draft_path.write_text(json.dumps(document, ensure_ascii=False, separators=(",", ":")) + "\n", encoding="utf-8")
            self.tool_outputs.append(result)
            return {"accepted": result["accepted"], "errors": result["errors"], "rendered_row": result["row"] if result["accepted"] else None}, []
        raise ValueError(f"unknown tool: {name}")

    def serve(self) -> int:
        for line in sys.stdin:
            try:
                message = json.loads(line)
                method = message.get("method")
                if method == "notifications/initialized" or method == "notifications/cancelled":
                    continue
                if method == "initialize":
                    response = _jsonrpc(message, result={
                        "protocolVersion": message.get("params", {}).get("protocolVersion", "2025-03-26"),
                        "capabilities": {"tools": {}},
                        "serverInfo": {"name": "admissible", "version": "1.0.0"},
                    })
                elif method == "ping":
                    response = _jsonrpc(message, result={})
                elif method == "tools/list":
                    response = _jsonrpc(message, result={"tools": TOOL_DEFINITIONS})
                elif method == "tools/call":
                    params = message.get("params") or {}
                    name = str(params.get("name"))
                    arguments = params.get("arguments") or {}
                    step = self.tool_call_count + 1
                    self._trace(step, "tool_call", name, arguments)
                    try:
                        result, extra = self.call_tool(name, arguments)
                        result = self._absolute_media_refs(result)
                        self._trace(step, "tool_result", name, arguments, result)
                        content: list[dict[str, Any]] = [{"type": "text", "text": json.dumps(result, ensure_ascii=False, separators=(",", ":"), default=str)}]
                        content.extend(extra)
                        response = _jsonrpc(message, result={"content": content, "isError": False})
                    except Exception as exc:
                        self._trace(step, "tool_result", name, arguments, {"error": str(exc)})
                        response = _jsonrpc(message, result={"content": [{"type": "text", "text": str(exc)}], "isError": True})
                else:
                    response = _jsonrpc(message, error={"code": -32601, "message": f"method not found: {method}"})
                sys.stdout.write(json.dumps(response, ensure_ascii=False, separators=(",", ":")) + "\n")
                sys.stdout.flush()
            except Exception as exc:
                sys.stderr.write(f"MCP request error: {exc}\n")
                sys.stderr.flush()
        return 0


def _ungrounded_numbers(text: str, allowed: set[str], path: str) -> list[str]:
    errors: list[str] = []
    for number in sorted(_number_tokens(text)):
        if number not in allowed:
            errors.append(f"number_not_grounded:{path}:{number}")
    return errors


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--request-json", required=True)
    parser.add_argument("--draft-json", required=True)
    parser.add_argument("--trace-json", required=True)
    args = parser.parse_args(argv)
    return CaseMCP(Path(args.request_json), Path(args.draft_json), Path(args.trace_json)).serve()


if __name__ == "__main__":
    raise SystemExit(main())
