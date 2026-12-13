"""Run the deterministic planner with Claude Code text/review sessions."""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
import time
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

CODE_DIR = Path(__file__).resolve().parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from config import DATASET_DIR, OUTPUT_HEADER, OUTPUT_PATH, RUNS_DIR
from admissible.agent import OfflineAgent
from admissible.data import DataStore
from admissible.llm import ProviderUnavailable, preflight_provider
from admissible.model_runner import (
    CASE_SPEC_SYSTEM,
    TEXT_SYSTEM,
    ClaudeCaseAgent,
    _generated_text_errors,
    full_agent_reasons,
    run_batched_text_review,
    run_case_spec_audit,
    run_clerk_audit,
)
from admissible.planner import plan_case
from admissible.text_fallback import fill_text_fields
from admissible.usage import read_usage, write_usage_report
from admissible.validators import validate_row


def _case_number(case_id: str) -> int:
    return int("".join(char for char in case_id if char.isdigit()) or 0)


def _canonical(value: Any) -> str:
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except json.JSONDecodeError:
            return value
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _structured_signature(row: dict[str, str]) -> dict[str, Any]:
    creative = json.loads(row["creative_recommendations_json"])
    comparisons = json.loads(row["comparisons_json"])
    return {
        "allocations": _canonical(row["allocations_json"]),
        "unallocated": _canonical(row["unallocated_budget_usd"]),
        "metrics": _canonical(row["decision_metrics_json"]),
        "citations": _canonical(row["evidence_refs_json"]),
        "creative_identity": _canonical([
            (item.get("ad_variant_id"), item.get("reference"), item.get("source_id")) for item in creative
        ]),
        "analyzed_comparisons": _canonical([
            (item.get("comparison_id"), item.get("arms"), item.get("varied"), item.get("held_fixed"))
            for item in comparisons if item.get("status") == "analyzed"
        ]),
    }


def _write_csv(path: Path, rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=OUTPUT_HEADER, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def _read_rows(path: Path) -> dict[str, dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return {row["case_id"]: row for row in csv.DictReader(handle)}


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")


def _sample_scores(sample_path: Path) -> dict[str, tuple[int, int]]:
    from evaluation.sample_diff import compare

    expected = _read_rows(DATASET_DIR / "sample_output.csv")
    actual = _read_rows(sample_path) if sample_path.exists() else {}
    return compare(expected, actual)


def _assert_sample_structured(scores: dict[str, tuple[int, int]]) -> None:
    required = ("allocations", "unallocated", "candidate_set", "candidate value/status/limit")
    failed = {name: scores.get(name) for name in required if not scores.get(name) or scores[name][0] != scores[name][1]}
    if failed:
        raise RuntimeError(f"sample structured acceptance failed: {failed}")


def _offline_case(store: DataStore, request: dict[str, str], trace_dir: Path) -> tuple[dict[str, str], dict[str, Any]]:
    row, trace = OfflineAgent(store, trace_dir).run_case(request)
    row = fill_text_fields(row, request)
    trace["rendered_row"] = row
    trace["fallback"] = True
    return row, trace


def _write_case_result(run_dir: Path, trace_dir: Path, request: dict[str, str], row: dict[str, str], trace: dict[str, Any], stats: dict[str, Any]) -> None:
    trace_dir.mkdir(parents=True, exist_ok=True)
    trace_path = trace_dir / f"{request['case_id']}.jsonl"
    if trace_path.exists():
        events = [json.loads(line) for line in trace_path.read_text(encoding="utf-8").splitlines() if line]
        if events and events[-1].get("type") in {"final", "fallback"}:
            events[-1]["fallback"] = bool(stats.get("fallback"))
            events[-1]["type"] = "fallback" if stats.get("fallback") else "final"
            events[-1]["tokens"] = {"input": stats.get("input_tokens", 0), "output": stats.get("output_tokens", 0), "cache_read": stats.get("cache_read_tokens", 0), "cache_write": stats.get("cache_write_tokens", 0)}
        else:
            events.append({
                "ts": datetime.now(timezone.utc).isoformat(timespec="seconds"), "step": 99,
                "type": "fallback" if stats.get("fallback") else "final", "model": "claude-sonnet-5-5",
                "tokens": {"input": stats.get("input_tokens", 0), "output": stats.get("output_tokens", 0), "cache_read": stats.get("cache_read_tokens", 0), "cache_write": stats.get("cache_write_tokens", 0)},
                "tool": None, "args": None, "result_digest": {"summary": stats.get("fallback_reason") or "text review complete"},
                "as_of": request["as_of"], "records_read": trace.get("records_read", []), "fallback": bool(stats.get("fallback")),
            })
    else:
        offline_trace = trace_dir / "offline" / f"{request['case_id']}.jsonl"
        if offline_trace.exists():
            events = [json.loads(line) for line in offline_trace.read_text(encoding="utf-8").splitlines() if line]
        else:
            events = []
        if not events and stats.get("mode") == "batched_text_review":
            events.extend([
                {"ts": datetime.now(timezone.utc).isoformat(timespec="seconds"), "step": 0, "type": "fallback" if stats.get("fallback") else "llm_call", "model": "offline-deterministic" if stats.get("fallback") else "claude-sonnet-5-5", "tokens": {"input": stats.get("input_tokens", 0), "output": stats.get("output_tokens", 0), "cache_read": stats.get("cache_read_tokens", 0), "cache_write": stats.get("cache_write_tokens", 0)}, "tool": None, "args": {"mode": "batched_text_review"}, "result_digest": {"summary": stats.get("fallback_reason") or "batched text review"}, "as_of": request["as_of"], "records_read": trace.get("records_read", []), "fallback": bool(stats.get("fallback"))},
                {"ts": datetime.now(timezone.utc).isoformat(timespec="seconds"), "step": 99, "type": "fallback" if stats.get("fallback") else "final", "model": "offline-deterministic" if stats.get("fallback") else "claude-sonnet-5-5", "tokens": {"input": 0, "output": 0, "cache_read": 0, "cache_write": 0}, "tool": None, "args": None, "result_digest": {"summary": "source-fact fallback" if stats.get("fallback") else "text review complete"}, "as_of": request["as_of"], "records_read": trace.get("records_read", []), "fallback": bool(stats.get("fallback"))},
            ])
    if events:
        with trace_path.open("w", encoding="utf-8", newline="\n") as handle:
            for event in events:
                handle.write(json.dumps(event, ensure_ascii=False, separators=(",", ":"), default=str) + "\n")
    case_doc = {
        **trace,
        "case_id": request["case_id"],
        "fallback": bool(stats.get("fallback")),
        "fallback_reason": stats.get("fallback_reason"),
        "run_stats": stats,
        "rendered_row": row,
    }
    _write_json(run_dir / "cases" / f"{request['case_id']}.json", case_doc)


def _run_batch(store: DataStore, requests: list[dict[str, str]], run_id: str, run_dir: Path, trace_dir: Path, usage_path: Path, provider_ok: bool, workers: int = 1, max_agent_cases: int | None = None) -> tuple[list[dict[str, str]], list[dict[str, Any]]]:
    if not requests:
        return [], []
    base_rows: dict[str, dict[str, str]] = {}
    traces: dict[str, dict[str, Any]] = {}
    plan_elapsed: dict[str, float] = {}
    for request in requests:
        started = time.monotonic()
        base_rows[request["case_id"]], traces[request["case_id"]] = plan_case(store, request)
        plan_elapsed[request["case_id"]] = time.monotonic() - started

    reasons_by_case = {
        request["case_id"]: full_agent_reasons(store, request, base_rows[request["case_id"]])
        for request in requests
    }
    full_candidates = [request for request in requests if reasons_by_case[request["case_id"]]]
    full = full_candidates if max_agent_cases is None else full_candidates[:max_agent_cases]
    full_ids = {request["case_id"] for request in full}
    simple = [request for request in requests if request["case_id"] not in full_ids]
    final_rows: dict[str, dict[str, str]] = {}
    stats_by_case: dict[str, dict[str, Any]] = {}

    text_review_ran = provider_ok and bool(simple)
    if text_review_ran:
        updates, simple_stats = run_batched_text_review(store, simple, base_rows, run_id, usage_path, batch_size=10)
        final_rows.update(updates)
        stats_by_case.update(simple_stats)
    else:
        for request in simple:
            case_id = request["case_id"]
            started = time.monotonic()
            final_rows[case_id] = fill_text_fields(base_rows[case_id], request)
            stats_by_case[case_id] = {"case_id": case_id, "mode": "batched_text_review", "fallback": True, "fallback_reason": "Claude provider unavailable; deterministic source-fact wording", "elapsed_seconds": plan_elapsed[case_id] + time.monotonic() - started, "input_tokens": 0, "output_tokens": 0, "cache_read_tokens": 0, "cache_write_tokens": 0}

    agent = ClaudeCaseAgent(store, run_id, usage_path, trace_dir, run_dir) if provider_ok and full else None
    agent_results: dict[str, tuple[dict[str, str], dict[str, Any], dict[str, Any]]] = {}
    if agent and workers > 1 and full:
        with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="admissible-agent") as pool:
            future_cases = {pool.submit(agent.run_case, request): request["case_id"] for request in full}
            for future in as_completed(future_cases):
                agent_results[future_cases[future]] = future.result()
    else:
        for request in full:
            case_id = request["case_id"]
            if agent:
                agent_results[case_id] = agent.run_case(request)
            else:
                started = time.monotonic()
                row, trace = _offline_case(store, request, trace_dir / "offline")
                stats = {"case_id": case_id, "mode": "full_agent", "fallback": True, "fallback_reason": "Claude provider unavailable; deterministic source-fact wording", "elapsed_seconds": plan_elapsed[case_id] + time.monotonic() - started, "input_tokens": 0, "output_tokens": 0, "cache_read_tokens": 0, "cache_write_tokens": 0}
                agent_results[case_id] = (row, trace, stats)

    for request in full:
        case_id = request["case_id"]
        row, trace, stats = agent_results[case_id]
        if _structured_signature(row) != _structured_signature(base_rows[case_id]):
            row = fill_text_fields(base_rows[case_id], request)
            trace = traces[case_id]
            stats["fallback"] = True
            stats["fallback_reason"] = "model output changed code-owned structured fields; restored deterministic plan"
        final_rows[case_id] = row
        stats_by_case[case_id] = stats
        _write_case_result(run_dir, trace_dir, request, row, trace, stats)

    for request in simple:
        case_id = request["case_id"]
        row = final_rows[case_id]
        stats = stats_by_case[case_id]
        if text_review_ran:
            stats["elapsed_seconds"] = float(stats.get("elapsed_seconds", 0)) + plan_elapsed[case_id]
        if _structured_signature(row) != _structured_signature(base_rows[case_id]):
            row = fill_text_fields(base_rows[case_id], request)
            final_rows[case_id] = row
            stats["fallback"] = True
            stats["fallback_reason"] = "text merge changed code-owned structured fields; restored deterministic plan"
        errors = validate_row(row, request, store) + _generated_text_errors(row, request)
        if errors:
            final_rows[case_id] = fill_text_fields(base_rows[case_id], request)
            stats["fallback"] = True
            stats["fallback_reason"] = "; ".join(errors)
        _write_case_result(run_dir, trace_dir, request, final_rows[case_id], traces[case_id], stats)

    ordered = sorted((final_rows[request["case_id"]] for request in requests), key=lambda row: _case_number(row["case_id"]))
    return ordered, [stats_by_case[request["case_id"]] for request in requests]


def _render_run_report(run_dir: Path, label: str, stats: list[dict[str, Any]], audit: dict[str, Any] | None = None, projection: dict[str, Any] | None = None) -> None:
    fallback_count = sum(bool(item.get("fallback")) for item in stats)
    total = len(stats)
    input_tokens = sum(int(item.get("input_tokens", 0)) for item in stats)
    output_tokens = sum(int(item.get("output_tokens", 0)) for item in stats)
    elapsed = sum(float(item.get("elapsed_seconds", 0)) for item in stats)
    fallback_rate = fallback_count / total if total else 0
    lines = [
        f"# {label} Evaluation Report", "",
        f"Cases: {total}; fallbacks: {fallback_count}/{total} ({fallback_rate:.1%}).",
        f"Per-case attributed runtime: {elapsed:.2f}s; attributed tokens: {input_tokens + output_tokens} (input {input_tokens}, output {output_tokens}).", "",
        "| Case | Mode | Seconds | Input tokens | Output tokens | Fallback | Reason |",
        "|---|---|---:|---:|---:|---|---|",
    ]
    for item in stats:
        lines.append(f"| {item.get('case_id')} | {item.get('mode')} | {float(item.get('elapsed_seconds', 0)):.4f} | {item.get('input_tokens', 0)} | {item.get('output_tokens', 0)} | {'yes' if item.get('fallback') else 'no'} | {item.get('fallback_reason') or ''} |")
    if audit:
        lines.extend(["", "## Pre-run audits", "", f"Clerk disagreements: {audit.get('clerk_disagreements', 'not run')}; CaseSpec compiled: {audit.get('casespec_compiled', 'not run')}/500."])
        if audit.get("provider_preflight_error"):
            lines.append(f"Claude preflight: {audit['provider_preflight_error']}")
    if projection:
        lines.extend(["", "## Full-run projection", ""])
        if projection.get("model_projection_available"):
            lines.extend([f"Projected plan runtime including audits: {projection['seconds']:.1f}s; attributed tokens: {projection['tokens']} (input {projection['input_tokens']}, output {projection['output_tokens']}); expected plan fallbacks: {projection['fallbacks']}/{projection['cases']}.", f"Projected API-equivalent estimate: ${projection['api_equivalent_cost_usd']:.4f}. This is an estimate; CLI billing is through the Claude subscription."])
        else:
            lines.append(f"Offline fallback compute projection: {projection['seconds']:.1f}s; {projection['fallbacks']}/{projection['cases']} projected fallbacks and 0 model tokens. Per-case timing excludes one-time data loading. This does not estimate Claude session time or tokens; that projection is unavailable until a logged-in run completes.")
    (run_dir / f"{label.lower().replace(' ', '_')}_evaluation.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _projection(store: DataStore, observed: list[dict[str, Any]], audits: list[dict[str, Any]], max_agent_cases: int | None = None) -> dict[str, Any]:
    reasons = {row["case_id"]: full_agent_reasons(store, row) for row in store.requests}
    agent_count = sum(bool(value) for value in reasons.values())
    if max_agent_cases is not None:
        agent_count = min(agent_count, max_agent_cases)
    simple_count = len(store.requests) - agent_count
    groups = {"full_agent": [item for item in observed if item.get("mode") == "full_agent"], "batched_text_review": [item for item in observed if item.get("mode") == "batched_text_review"]}
    output: dict[str, Any] = {"cases": len(store.requests), "full_agent_cases": agent_count, "batched_text_cases": simple_count}
    for key, count in (("full_agent", agent_count), ("batched_text_review", simple_count)):
        items = groups[key]
        divisor = len(items)
        for field in ("elapsed_seconds", "input_tokens", "output_tokens", "cache_read_tokens", "cache_write_tokens", "fallback"):
            vals = [float(bool(item.get(field))) if field == "fallback" else float(item.get(field, 0) or 0) for item in items]
            output[f"{key}_{field}_average"] = sum(vals) / divisor if divisor else 0
            output[f"{key}_{field}_total"] = output[f"{key}_{field}_average"] * count
    audit_elapsed = sum(float(item.get("elapsed_seconds", 0)) for item in audits)
    plan_seconds = output["full_agent_elapsed_seconds_total"] + output["batched_text_review_elapsed_seconds_total"]
    plan_input = int(output["full_agent_input_tokens_total"] + output["batched_text_review_input_tokens_total"])
    plan_output = int(output["full_agent_output_tokens_total"] + output["batched_text_review_output_tokens_total"])
    plan_fallbacks = int(output["full_agent_fallback_total"] + output["batched_text_review_fallback_total"])
    plan_cache_read = int(output["full_agent_cache_read_tokens_total"] + output["batched_text_review_cache_read_tokens_total"])
    plan_cache_write = int(output["full_agent_cache_write_tokens_total"] + output["batched_text_review_cache_write_tokens_total"])
    audit_input = sum(int(item.get("input_tokens", 0)) for item in audits)
    audit_output = sum(int(item.get("output_tokens", 0)) for item in audits)
    audit_cache_read = sum(int(item.get("cache_read_tokens", 0)) for item in audits)
    audit_cache_write = sum(int(item.get("cache_write_tokens", 0)) for item in audits)
    prices = {"input_tokens": 2, "output_tokens": 10, "cache_read_tokens": 0.1, "cache_write_tokens": 2.5}
    plan_cost = (plan_input * prices["input_tokens"] + plan_output * prices["output_tokens"] + plan_cache_read * prices["cache_read_tokens"] + plan_cache_write * prices["cache_write_tokens"]) / 1_000_000
    audit_cost = (audit_input * prices["input_tokens"] + audit_output * prices["output_tokens"] + audit_cache_read * prices["cache_read_tokens"] + audit_cache_write * prices["cache_write_tokens"]) / 1_000_000
    output.update({"seconds": plan_seconds + audit_elapsed, "tokens": plan_input + plan_output + audit_input + audit_output, "input_tokens": plan_input + audit_input, "output_tokens": plan_output + audit_output, "fallbacks": plan_fallbacks, "api_equivalent_cost_usd": plan_cost + audit_cost, "plan_api_equivalent_cost_usd": plan_cost, "audit_seconds": audit_elapsed, "audit_tokens": audit_input + audit_output})
    output["model_projection_available"] = any(
        not item.get("fallback") or int(item.get("input_tokens", 0)) + int(item.get("output_tokens", 0)) > 0
        for item in observed
    )
    output["observed_model_cases"] = sum(
        not item.get("fallback") or int(item.get("input_tokens", 0)) + int(item.get("output_tokens", 0)) > 0
        for item in observed
    )
    return output


def _write_usage(run_dir: Path, run_id: str, request_count: int) -> dict[str, Any]:
    calls = read_usage(run_dir / "usage.jsonl")
    report_path = run_dir / "usage_report.md"
    usage = write_usage_report(report_path, run_id, request_count, calls)
    return usage


def _preflight_or_report(usage_path: Path) -> dict[str, Any] | None:
    try:
        response = preflight_provider(usage_path)
        return {"elapsed_seconds": response.elapsed_ms / 1000, **response.usage}
    except ProviderUnavailable as exc:
        if exc.raw_result is not None:
            print(json.dumps(exc.raw_result, ensure_ascii=False, indent=2), file=sys.stderr)
        elif exc.raw_output:
            print(exc.raw_output, file=sys.stderr)
        print(f"Claude preflight failed; stopping run: {exc}", file=sys.stderr)
        return None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Deterministic campaign planner with optional Claude Code text review")
    parser.add_argument("--sample", action="store_true", help="run the 37 worked samples")
    parser.add_argument("--then-scored", type=int, default=0, metavar="N", help="after --sample succeeds, run the first N scored cases")
    parser.add_argument("--limit", type=int, default=None, help="scored request limit when not using --then-scored")
    parser.add_argument("--cases", help="comma-separated scored case IDs")
    parser.add_argument("--offline", action="store_true", help="disable Claude and use source-fact fallback wording")
    parser.add_argument("--skip-audits", action="store_true", help="skip clerk and 500-request CaseSpec audits")
    parser.add_argument("--workers", type=int, default=1, metavar="N", help="maximum concurrent full-agent Claude sessions (default: 1)")
    parser.add_argument("--max-agent-cases", type=int, default=None, metavar="N", help="run at most N cases through full-agent sessions (default: all eligible cases)")
    parser.add_argument("--run-id", default=None)
    args = parser.parse_args(argv)
    if args.then_scored and not args.sample:
        parser.error("--then-scored requires --sample")
    if args.then_scored < 0 or (args.limit is not None and args.limit < 0) or (args.max_agent_cases is not None and args.max_agent_cases < 0):
        parser.error("case limits must be non-negative")
    if args.workers < 1:
        parser.error("--workers must be at least 1")

    run_id = args.run_id or f"claude-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S')}-{uuid.uuid4().hex[:5]}"
    run_dir = RUNS_DIR / run_id
    if run_dir.exists() and any(run_dir.iterdir()):
        parser.error(f"run directory already exists: {run_dir}; choose --run-id or clear it")
    run_dir.mkdir(parents=True, exist_ok=True)
    trace_dir = run_dir / "traces"
    usage_path = run_dir / "usage.jsonl"
    store = DataStore(DATASET_DIR)
    provider_ok = not args.offline
    audits: list[dict[str, Any]] = []
    audit_summary: dict[str, Any] = {}

    if provider_ok and (args.sample or args.then_scored or args.limit != 0 or args.cases):
        preflight_stats = _preflight_or_report(usage_path)
        if preflight_stats is None:
            return 2
        audits.append(preflight_stats)

    if args.sample:
        sample_requests = sorted(store.samples, key=lambda row: _case_number(row["case_id"]))
        baseline_rows = []
        for request in sample_requests:
            row, _trace = plan_case(store, request)
            baseline_rows.append(fill_text_fields(row, request))
        baseline_path = run_dir / "sample_baseline.csv"
        _write_csv(baseline_path, baseline_rows)
        baseline_scores = _sample_scores(baseline_path)
        _assert_sample_structured(baseline_scores)
        _write_json(run_dir / "sample_baseline_scores.json", {key: {"correct": value[0], "total": value[1]} for key, value in baseline_scores.items()})

        sample_rows, sample_stats = _run_batch(store, sample_requests, run_id, run_dir, trace_dir, usage_path, provider_ok, args.workers, args.max_agent_cases)
        sample_path = run_dir / "sample_output.csv"
        _write_csv(sample_path, sample_rows)
        sample_scores = _sample_scores(sample_path)
        _assert_sample_structured(sample_scores)
        _write_json(run_dir / "sample_diff.json", {key: {"correct": value[0], "total": value[1], "rate": value[0] / value[1] if value[1] else None} for key, value in sample_scores.items()})
        _write_json(run_dir / "sample_case_run_stats.json", {"run_id": run_id, "provider": "claude_code_subscription" if provider_ok else "offline_fallback", "cases": sample_stats, "fallbacks": sum(bool(item.get("fallback")) for item in sample_stats)})
        if provider_ok and not args.skip_audits:
            # Run the distinct-string tag audit and 500-request CaseSpec audit after samples pass.
            clerk_report = run_clerk_audit(store, run_dir, usage_path, batch_size=25)
            clerk_calls = [item for item in read_usage(usage_path) if str(item.get("request_id", "")).startswith("clerk-")]
            clerk_report.update({
                "elapsed_seconds": sum(float(item.get("elapsed_ms", 0)) / 1000 for item in clerk_calls),
                "input_tokens": sum(int(item.get("input_tokens", 0)) for item in clerk_calls),
                "output_tokens": sum(int(item.get("output_tokens", 0)) for item in clerk_calls),
                "cache_read_tokens": sum(int(item.get("cache_read_tokens", 0)) for item in clerk_calls),
                "cache_write_tokens": sum(int(item.get("cache_write_tokens", 0)) for item in clerk_calls),
            })
            audits.append(clerk_report)
            audit_summary["clerk_disagreements"] = clerk_report.get("disagreement_count")
            if not clerk_report.get("failures"):
                casespec = run_case_spec_audit(store, store.requests, run_dir, usage_path, batch_size=10)
                case_calls = [item for item in read_usage(usage_path) if str(item.get("request_id", "")).startswith("casespec-")]
                audits.append({"elapsed_seconds": sum(float(item.get("elapsed_ms", 0)) / 1000 for item in case_calls), "input_tokens": sum(int(item.get("input_tokens", 0)) for item in case_calls), "output_tokens": sum(int(item.get("output_tokens", 0)) for item in case_calls), "cache_read_tokens": sum(int(item.get("cache_read_tokens", 0)) for item in case_calls), "cache_write_tokens": sum(int(item.get("cache_write_tokens", 0)) for item in case_calls)})
                audit_summary["casespec_compiled"] = casespec.get("compiled", 0)
        _render_run_report(run_dir, "Sample", sample_stats, audit_summary)
        print(f"Sample run: {run_dir}")
        for name, (correct, total) in sample_scores.items():
            print(f"{name}: {correct}/{total}" + (f" ({correct / total:.1%})" if total else ""))
        if args.then_scored:
            scored = sorted(store.requests, key=lambda row: _case_number(row["case_id"]))[: args.then_scored]
            used_agent_cases = sum(item.get("mode") == "full_agent" for item in sample_stats)
            remaining_agent_cases = None if args.max_agent_cases is None else max(0, args.max_agent_cases - used_agent_cases)
            scored_rows, scored_stats = _run_batch(store, scored, run_id, run_dir, trace_dir, usage_path, provider_ok, args.workers, remaining_agent_cases)
            _write_csv(run_dir / "partial_output.csv", scored_rows)
            _write_json(run_dir / "scored_case_run_stats.json", {"run_id": run_id, "cases": scored_stats, "fallbacks": sum(bool(item.get("fallback")) for item in scored_stats)})
            observed = sample_stats + scored_stats
            projection = _projection(store, observed, audits, remaining_agent_cases)
            _write_json(run_dir / "full_run_projection.json", projection)
            _render_run_report(run_dir, "Scored 20" if args.then_scored == 20 else f"Scored {args.then_scored}", scored_stats, audit_summary, projection)
            usage = _write_usage(run_dir, run_id, len(scored))
            print(f"Scored partial run: {run_dir / 'partial_output.csv'} ({len(scored_rows)} rows)")
            print(f"Fallbacks: {sum(bool(item.get('fallback')) for item in scored_stats)}/{len(scored_stats)}; attributed tokens: {sum(int(item.get('input_tokens', 0)) + int(item.get('output_tokens', 0)) for item in scored_stats)}; run elapsed sum: {sum(float(item.get('elapsed_seconds', 0)) for item in scored_stats):.2f}s")
            print(f"Projection: {projection['seconds']:.1f}s, {projection['tokens']} attributed plan tokens, {projection['fallbacks']}/{projection['cases']} projected fallbacks; API-equivalent estimate ${projection['api_equivalent_cost_usd']:.4f}")
            print(f"Usage: {usage['successful_calls']} successful / {usage['failed_calls']} failed CLI calls; {usage['total_tokens']} total tokens including audits and preflight")
        else:
            _write_usage(run_dir, run_id, len(sample_stats))
        return 0

    requests = store.requests
    if args.cases:
        ids = {value.strip() for value in args.cases.split(",") if value.strip()}
        requests = [row for row in requests if row["case_id"] in ids]
        missing = ids - {row["case_id"] for row in requests}
        if missing:
            parser.error(f"unknown scored case IDs: {', '.join(sorted(missing))}")
    elif args.limit is not None:
        requests = sorted(requests, key=lambda row: _case_number(row["case_id"]))[: args.limit]
    rows, stats = _run_batch(store, requests, run_id, run_dir, trace_dir, usage_path, provider_ok, args.workers, args.max_agent_cases)
    if len(requests) == len(store.requests):
        _write_csv(OUTPUT_PATH, rows)
        destination = OUTPUT_PATH
    else:
        destination = run_dir / "partial_output.csv"
        _write_csv(destination, rows)
    _write_json(run_dir / "case_run_stats.json", {"run_id": run_id, "cases": stats, "fallbacks": sum(bool(item.get("fallback")) for item in stats)})
    _render_run_report(run_dir, f"Run {len(requests)}", stats)
    usage = _write_usage(run_dir, run_id, len(requests))
    print(f"Wrote {len(rows)} rows to {destination}")
    print(f"Fallbacks: {sum(bool(item.get('fallback')) for item in stats)}/{len(stats)}; attributed tokens: {sum(int(item.get('input_tokens', 0)) + int(item.get('output_tokens', 0)) for item in stats)}")
    print(f"Usage: {usage['successful_calls']} successful / {usage['failed_calls']} failed CLI calls; {usage['total_tokens']} total tokens")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
