"""Offline fallback agent loop and typed tool boundary."""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from typing import Any

from .casespec import compile_case
from .data import DataStore
from .tools import CaseTools
from .trace import TraceWriter


class OfflineAgent:
    """Run deterministic tools in order when a model provider is unavailable."""

    def __init__(self, store: DataStore, trace_dir: Path) -> None:
        self.store = store
        self.trace_dir = trace_dir

    def run_case(self, request: dict[str, str]) -> tuple[dict[str, str], dict[str, Any]]:
        trace = TraceWriter(request["case_id"], request["as_of"], self.trace_dir / f"{request['case_id']}.jsonl")
        regions = [str(row.get("region") or "") for row in self.store.index("scopes_by_case", request["case_id"])]
        case_spec = compile_case(request, regions)
        tools = CaseTools(self.store, request, case_spec)
        trace.add(1, "tool_call", tool="submit_case_spec", args={"case_id": request["case_id"]})
        compile_result = tools.submit_case_spec(asdict(case_spec))
        trace.add(1, "tool_result", tool="submit_case_spec", result={**compile_result, "source": "deterministic_compiler", "case_spec": asdict(case_spec)})

        trace.add(2, "tool_call", tool="get_evidence_ledger", args={"scope_filter": None})
        ledger = tools.get_evidence_ledger()
        trace.add(2, "tool_result", tool="get_evidence_ledger", result=ledger)

        trace.add(3, "tool_call", tool="solve_plan", args={"mode": "deterministic_offline"})
        row, plan_trace = tools.solve_plan()
        trace.add(3, "tool_result", tool="solve_plan", result={"allocations": row["allocations_json"], "unallocated": row["unallocated_budget_usd"], "candidate_count": plan_trace["candidate_count"], "receipts": plan_trace["receipts"], "tipping_points": plan_trace["tipping_points"]}, records_read=plan_trace["records_read"])

        trace.add(4, "tool_call", tool="submit_plan", args={"case_id": request["case_id"]})
        errors = tools.submit_plan(row)
        trace.add(4, "validator", tool="submit_plan", result={"accepted": not errors, "errors": errors})
        if errors:
            # The deterministic fallback remains inspectable; the report will mark the case WARN.
            trace.add(5, "fallback", result={"fallback": True, "errors": errors}, records_read=plan_trace["records_read"], fallback=True)
        trace.add(6, "final", result={"case_id": request["case_id"], "fallback": True}, records_read=plan_trace["records_read"], fallback=True)
        trace.write()
        plan_trace["validation_errors"] = errors
        plan_trace["fallback"] = True
        return row, plan_trace
