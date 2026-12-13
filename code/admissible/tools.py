"""Typed offline tool implementations exposed by the fallback agent."""

from __future__ import annotations

from typing import Any

from .abtests import analyze_visible_comparisons, propose_test
from .casespec import CaseSpec, compile_case
from .canons import controlling_limit
from .clerk import tag_limit
from .creative import recommend_creatives
from .data import DataStore
from .metrics import build_candidates
from .planner import plan_case
from .validators import validate_row


class CaseTools:
    def __init__(self, store: DataStore, request: dict[str, str], case_spec: CaseSpec | None = None) -> None:
        self.store = store
        self.request = request
        regions = [str(row.get("region") or "") for row in store.index("scopes_by_case", request["case_id"])]
        self.case_spec = case_spec or compile_case(request, regions)
        self.candidates = None
        self.read_ids: set[str] = set()

    def submit_case_spec(self, submitted: dict[str, Any]) -> dict[str, Any]:
        regions = [str(row.get("region") or "") for row in self.store.index("scopes_by_case", self.request["case_id"])]
        independent = compile_case(self.request, regions)
        expected = independent.__dict__
        diff = {key: {"submitted": submitted.get(key), "compiled": value} for key, value in expected.items() if submitted.get(key) != value}
        return {"accepted": not diff, "diff": diff}

    def get_evidence_ledger(self, scope_filter: list[str] | None = None) -> dict[str, Any]:
        self.candidates = build_candidates(self.store, self.request, self.read_ids)
        candidates = [item for item in self.candidates if scope_filter is None or item.scope_id in scope_filter]
        return {
            "candidate_count": len(candidates),
            "candidates": [
                {
                    "ad_variant_id": item.ad_id,
                    "scope_id": item.scope_id,
                    "spend_usd": item.spend_usd,
                    "qualifying_outcomes": item.qualifying_outcomes,
                    "primary": item.primary,
                    "secondary": item.secondary,
                    "fundable": item.primary.get("status") == "confirmed" and item.secondary.get("status") == "confirmed" and item.secondary.get("meets_limit") is True,
                }
                for item in candidates
            ],
        }

    def search_records(self, filters: dict[str, Any]) -> list[dict[str, Any]]:
        results: list[dict[str, Any]] = []
        scope_rows = self.store.index("scopes_by_case", self.request["case_id"])
        scope_ids = {str(row["scope_id"]) for row in scope_rows}
        delivery_ids = {str(row["delivery_id"]) for scope_id in scope_ids for row in self.store.index("deliveries_by_scope", scope_id)}
        ad_ids = {str(row.get("ad_id")) for scope_id in scope_ids for row in self.store.index("deliveries_by_scope", scope_id)}
        ad_ids.update(str(row["ad_id"]) for row in self.store.table("ads") if row.get("campaign_id") == self.request["campaign_id"])
        allowed = {
            "case_scopes": lambda row: str(row.get("scope_id")) in scope_ids,
            "delivery_report": lambda row: str(row.get("delivery_id")) in delivery_ids,
            "outcome_reports": lambda row: str(row.get("delivery_id")) in delivery_ids,
            "secondary_reports": lambda row: str(row.get("delivery_id")) in delivery_ids,
            "ad_limits": lambda row: str(row.get("scope_id")) in scope_ids,
            "ab_tests": lambda row: str(row.get("delivery_id")) in delivery_ids,
            "video_segment_metrics": lambda row: str(row.get("delivery_id")) in delivery_ids,
            "ads": lambda row: str(row.get("ad_id")) in ad_ids,
        }
        for table in ("case_scopes", "delivery_report", "outcome_reports", "secondary_reports", "ad_limits", "ab_tests", "video_segment_metrics", "ads"):
            for row in self.store.table(table):
                if not allowed[table](row):
                    continue
                date = row.get("reported_on")
                if date and str(date)[:10] > self.request["as_of"][:10]:
                    continue
                if filters and not all(str(row.get(key, "")).lower().find(str(value).lower()) >= 0 for key, value in filters.items() if value is not None):
                    continue
                results.append({"table": table, **row})
        return results

    def cross_examine(self, claim: dict[str, Any]) -> dict[str, Any]:
        subject = claim.get("claimed_subject") or {}
        region = str(subject.get("region") or "")
        rows = self.search_records({"region": region}) if region else []
        return {
            "verdict": "partly" if rows else "fails",
            "reason_kind": claim.get("kind_guess") or "unverified_claim",
            "record_ids": [row.get("delivery_id") or row.get("report_id") or row.get("scope_id") for row in rows[:20]],
            "admissible_alternative": "Use only visible outcome-stage records from eligible scopes under the requested event.",
            "numbers": [],
        }

    def compare_breakdowns(self, dimension: str | None = None) -> dict[str, Any]:
        allowed = {"country", "region", "audience", "platform", "channel", "device", "os", "language", "age_band"}
        chosen = dimension if dimension in allowed else "region"
        rows = self.store.index("scopes_by_case", self.request["case_id"])
        return {"dimension": chosen, "scopes": [{"scope_id": row["scope_id"], "value": row.get(chosen), "eligible": row.get("eligible")} for row in rows]}

    def analyze_comparison(self, comparison_id: str) -> list[dict[str, Any]]:
        if self.candidates is None:
            self.get_evidence_ledger()
        return [row for row in analyze_visible_comparisons(self.store, self.request, self.case_spec, self.candidates or [], self.read_ids) if row.get("comparison_id") == comparison_id]

    def inspect_creative(self, ad_id: str, delivery_id: str | None = None) -> dict[str, Any]:
        ad = self.store.row("ads", ad_id)
        if not ad:
            return {"found": False}
        delivery_ids = [delivery_id] if delivery_id else [row["delivery_id"] for row in self.store.table("delivery_report") if row.get("ad_id") == ad_id]
        segments = []
        for did in delivery_ids:
            segments.extend(row for row in self.store.index("segments_by_delivery", did) if not row.get("reported_on") or str(row["reported_on"])[:10] <= self.request["as_of"][:10])
        return {"found": True, "ad_id": ad_id, "copy": ad.get("ad_copy"), "cta": ad.get("cta"), "media_path": ad.get("media_path"), "segments": segments}

    def check_placement_requirement(self, ad_id: str, scope_id: str) -> dict[str, Any]:
        rows = [row for row in self.store.index("limits_by_scope", scope_id) if str(row.get("ad_id")) == ad_id]
        current, _ = controlling_limit(rows, self.request["as_of"])
        if current and not tag_limit(str(current.get("reason") or ""))["creative_requirement"]:
            current = None
        if not current:
            return {"status": "no_requirement", "evidence": []}
        ad = self.store.row("ads", ad_id) or {}
        return {"status": "requires_visual_judgment", "requirement": tag_limit(str(current.get("reason") or ""))["creative_requirement"], "creative": ad.get("media_path"), "verdict": "unknown_without_vision", "source_id": current.get("limit_id"), "model_judgment": True}

    def price_test(self) -> dict[str, Any] | None:
        if self.candidates is None:
            self.get_evidence_ledger()
        plan, _ = plan_case(self.store, self.request)
        import json
        allocations = json.loads(plan["allocations_json"])
        return propose_test(self.store, self.request, self.case_spec, self.candidates or [], allocations)

    def solve_plan(self) -> tuple[dict[str, str], dict[str, Any]]:
        return plan_case(self.store, self.request)

    def submit_plan(self, row: dict[str, str]) -> list[str]:
        return validate_row(row, self.request, self.store)
