"""End-to-end deterministic evaluator for the scored 500-case run."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from decimal import Decimal
from pathlib import Path
from typing import Any

CODE_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = CODE_DIR.parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))
if str(CODE_DIR / "evaluation") not in sys.path:
    sys.path.insert(0, str(CODE_DIR / "evaluation"))

from config import DATASET_DIR, OUTPUT_HEADER, RUNS_DIR
from admissible.data import DataStore
from admissible.receipts import check_receipt
from admissible.usage import read_usage, write_usage_report
from admissible.validators import validate_row
from mutations import canary_row_signature, cutoff_disabled_row, directional_cases, invariance_cases, lex_superior_disabled
from sample_diff import compare as compare_samples


def _read_csv(path: Path) -> tuple[list[str] | None, list[dict[str, str]]]:
    if not path.exists():
        return None, []
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        return reader.fieldnames, list(reader)


def _source_table(store: DataStore, source_id: str) -> tuple[str | None, dict[str, Any] | None]:
    if source_id.startswith("ab-test_"):
        rows = [row for row in store.table("ab_tests") if row.get("comparison_id") == source_id]
        return ("ab_tests", rows[0]) if rows else (None, None)
    for table in ("case_scopes", "delivery_report", "ads", "outcome_reports", "secondary_reports", "ad_limits", "ab_tests", "video_segment_metrics"):
        row = store.row(table, source_id)
        if row:
            return table, row
    return None, None


def _belongs_to_case(store: DataStore, table: str | None, row: dict[str, Any] | None, case_id: str, campaign_id: str) -> bool:
    if not row or not table:
        return False
    scope_ids = {str(item["scope_id"]) for item in store.index("scopes_by_case", case_id)}
    if table == "case_scopes":
        return row.get("case_id") == case_id
    if table == "delivery_report":
        in_case = str(row.get("scope_id")) in scope_ids
        ad = store.row("ads", str(row.get("ad_id"))) or {}
        return in_case or ad.get("campaign_id") == campaign_id
    if table == "ads":
        return row.get("campaign_id") == campaign_id or any(delivery.get("ad_id") == row.get("ad_id") and str(delivery.get("scope_id")) in scope_ids for delivery in store.table("delivery_report"))
    if table in {"outcome_reports", "secondary_reports", "video_segment_metrics", "ab_tests"}:
        delivery_id = row.get("delivery_id")
        delivery = store.row("delivery_report", str(delivery_id))
        if not delivery:
            return False
        if str(delivery.get("scope_id")) in scope_ids:
            return True
        ad = store.row("ads", str(delivery.get("ad_id"))) or {}
        return ad.get("campaign_id") == campaign_id
    if table == "ad_limits":
        return str(row.get("scope_id")) in scope_ids
    return False


def _contract_check(rows: list[dict[str, str]], header: list[str] | None, requests: dict[str, dict[str, str]]) -> tuple[list[str], dict[str, Any]]:
    errors: list[str] = []
    stats = {"header_ok": header == OUTPUT_HEADER, "rows": len(rows), "unique_case_ids": len({row.get("case_id") for row in rows})}
    if not stats["header_ok"]:
        errors.append("output header mismatch")
    if len(rows) != 500 or {row.get("case_id") for row in rows} != set(requests):
        errors.append("output case coverage mismatch")
    for row in rows:
        case_id = row.get("case_id", "")
        for field in ("allocations_json", "decision_metrics_json", "creative_recommendations_json", "comparisons_json", "evidence_refs_json"):
            try:
                value = json.loads(row[field])
                if not isinstance(value, list) or any(not isinstance(item, dict) for item in value):
                    errors.append(f"{case_id}: {field} must be an array of objects")
            except Exception:
                errors.append(f"{case_id}: invalid JSON in {field}")
        request = requests.get(case_id)
        if not request:
            continue
        try:
            allocated = sum(Decimal(str(item["allocation_usd"])) for item in json.loads(row["allocations_json"]))
            if allocated + Decimal(row["unallocated_budget_usd"]) != Decimal(str(request["budget_usd"])):
                errors.append(f"{case_id}: unallocated does not reconcile")
        except Exception:
            errors.append(f"{case_id}: invalid allocation arithmetic")
    stats["errors"] = len(errors)
    return errors, stats


def _run_canary(
    store: DataStore,
    requests: dict[str, dict[str, str]],
    output_by_case: dict[str, dict[str, str]],
    name: str,
) -> dict[str, Any]:
    affected: list[dict[str, Any]] = []
    decision_changed = citation_changed = 0

    def run_one(request: dict[str, str]) -> None:
        nonlocal decision_changed, citation_changed
        case_id = request["case_id"]
        baseline = output_by_case.get(case_id)
        if not baseline:
            return
        if name == "cutoff_disabled":
            variant = cutoff_disabled_row(store, request)
        else:
            from admissible.planner import plan_case
            variant, _ = plan_case(store, request)
        before = canary_row_signature(baseline)
        after = canary_row_signature(variant)
        decision_diff = [
            field for index, field in enumerate(("allocations_json", "unallocated_budget_usd", "decision_metrics_json", "creative_recommendations_json", "comparisons_json"))
            if before[index] != after[index]
        ]
        citations_diff = before[5] != after[5]
        if decision_diff:
            decision_changed += 1
        if citations_diff:
            citation_changed += 1
        if decision_diff or citations_diff:
            affected.append({"case_id": case_id, "decision_fields_changed": decision_diff, "citations_changed": citations_diff})

    if name == "cutoff_disabled":
        for request in sorted(requests.values(), key=lambda row: _case_number(row["case_id"])):
            run_one(request)
    else:
        with lex_superior_disabled():
            for request in sorted(requests.values(), key=lambda row: _case_number(row["case_id"])):
                run_one(request)

    return {
        "tested": len(requests),
        "affected": len(affected),
        "caught": len(affected),
        "decision_changed": decision_changed,
        "citations_changed": citation_changed,
        "cases": affected,
    }


def _case_number(case_id: str) -> int:
    return int("".join(char for char in case_id if char.isdigit()) or 0)


def _evaluate_canaries(
    store: DataStore,
    requests: dict[str, dict[str, str]],
    output_by_case: dict[str, dict[str, str]],
) -> dict[str, Any]:
    return {
        "cutoff_disabled": _run_canary(store, requests, output_by_case, "cutoff_disabled"),
        "lex_superior_disabled": _run_canary(store, requests, output_by_case, "lex_superior_disabled"),
    }


def evaluate_canaries_only(run_id: str) -> dict[str, Any]:
    """Run the two full-set canaries and merge their case failures into a prior report."""
    store = DataStore(DATASET_DIR)
    requests = {row["case_id"]: row for row in store.requests}
    _header, rows = _read_csv(REPO_ROOT / "output.csv")
    output_by_case = {row["case_id"]: row for row in rows}
    canaries = _evaluate_canaries(store, requests, output_by_case)
    report_path = RUNS_DIR / run_id / "evaluation.json"
    if not report_path.exists():
        raise FileNotFoundError(f"Run the full evaluator once before --canaries-only: {report_path}")
    result = json.loads(report_path.read_text(encoding="utf-8"))
    failures = {name: {case["case_id"] for case in item["cases"]} for name, item in canaries.items()}
    for item in result.get("cases", []):
        matched = [name for name, case_ids in failures.items() if item["case_id"] in case_ids]
        item["canary_failures"] = matched
        if matched:
            item["verdict"] = "FAIL"
            reason = f"disabled-canon canary changed output: {', '.join(matched)}"
            current = item.get("reason", "")
            item["reason"] = f"{current}; {reason}" if reason and reason != "Contract, allocation, citations, and available receipts passed." else reason
    result["canaries"] = canaries
    report_path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    _write_markdown(CODE_DIR / "evaluation" / "evaluation.md", result)
    return {"run_id": run_id, "canaries": {name: {key: value for key, value in item.items() if key != "cases"} for name, item in canaries.items()}}


def evaluate(run_id: str, sample_run_id: str | None = None) -> dict[str, Any]:
    store = DataStore(DATASET_DIR)
    requests = {row["case_id"]: row for row in store.requests}
    header, output_rows = _read_csv(REPO_ROOT / "output.csv")
    output_by_case = {row["case_id"]: row for row in output_rows}
    contract_errors, contract = _contract_check(output_rows, header, requests)
    run_dir = RUNS_DIR / run_id
    case_dir = run_dir / "cases"
    trace_dir = CODE_DIR / "traces"

    # Evaluation-only canaries: perform one full rerun under each disabled canon.
    # The baseline CLI and canons remain unchanged.
    canaries = _evaluate_canaries(store, requests, output_by_case)
    canary_failures = {
        name: {item["case_id"] for item in summary["cases"]}
        for name, summary in canaries.items()
    }

    sample_paths = sorted(RUNS_DIR.glob("*/sample_output.csv")) if RUNS_DIR.exists() else []
    if sample_run_id:
        sample_actual = RUNS_DIR / sample_run_id / "sample_output.csv"
    else:
        sample_actual = sample_paths[-1] if sample_paths else Path("/missing/sample_output.csv")
    _, expected_sample_rows = _read_csv(DATASET_DIR / "sample_output.csv")
    _, actual_sample_rows = _read_csv(sample_actual)
    sample_scores = compare_samples(
        {row["case_id"]: row for row in expected_sample_rows},
        {row["case_id"]: row for row in actual_sample_rows},
    )

    receipt_checked = receipt_passed = 0
    case_verdicts: list[dict[str, Any]] = []
    evidence_cited = evidence_valid = 0
    trace_count = 0
    fallback_count = 0
    tool_counts: Counter[str] = Counter()
    decoy_results: dict[str, list[dict[str, Any]]] = {}
    directional_results: dict[str, list[dict[str, Any]]] = {}

    for case_id in sorted(requests, key=lambda value: int("".join(c for c in value if c.isdigit()) or 0)):
        request = requests[case_id]
        row = output_by_case.get(case_id)
        case_json_path = case_dir / f"{case_id}.json"
        trace_path = trace_dir / f"{case_id}.jsonl"
        case_data = json.loads(case_json_path.read_text(encoding="utf-8")) if case_json_path.exists() else {}
        if trace_path.exists():
            trace_count += 1
            events = [json.loads(line) for line in trace_path.read_text(encoding="utf-8").splitlines() if line]
            fallback_count += bool(case_data.get("fallback", True))
            for event in events:
                if event.get("tool"):
                    tool_counts[event["tool"]] += 1
        issues: list[str] = []
        if not row:
            issues.append("missing output row")
        else:
            issues.extend(validate_row(row, request, store))
            for ref in json.loads(row["evidence_refs_json"]):
                evidence_cited += 1
                source_id = str(ref.get("source_id", ""))
                if source_id == case_id:
                    evidence_valid += 1
                    continue
                table, source = _source_table(store, source_id)
                if _belongs_to_case(store, table, source, case_id, request["campaign_id"]):
                    evidence_valid += 1
                else:
                    issues.append(f"citation not in case evidence graph: {ref.get('source_id')}")
        if not case_data:
            issues.append("missing run case trace")
        for receipt in case_data.get("receipts", []):
            receipt_checked += 1
            if check_receipt(receipt, DATASET_DIR):
                receipt_passed += 1
            else:
                issues.append(f"receipt failed: {receipt.get('receipt_id')}")

        if row:
            overlays = invariance_cases(store, request, row)
            decoy_results[case_id] = overlays
            if any(item.get("tested") and not item.get("unchanged") for item in overlays):
                issues.append("at least one planted decoy changed structured output")
        points = case_data.get("tipping_points", [])
        if points:
            case_data["rendered_row"] = row
            directionals = directional_cases(store, request, case_data)
            directional_results[case_id] = directionals
            if any(item.get("tested") and (not item.get("flipped_as_claimed") or item.get("also_flipped_at_k_minus_1")) for item in directionals):
                issues.append("a tipping-point direction check failed")

        affected_by = [name for name, case_ids in canary_failures.items() if case_id in case_ids]
        if affected_by:
            issues.append(f"disabled-canon canary changed output: {', '.join(affected_by)}")

        relevant = ", ".join(case_data.get("records_read", [])[:6])
        verdict = "FAIL" if affected_by or any("budget" in issue or "ineligible" in issue or "pending" in issue or "failing" in issue for issue in issues) else "WARN" if issues else "PASS"
        case_verdicts.append({"case_id": case_id, "verdict": verdict, "reason": "; ".join(issues) if issues else "Contract, allocation, citations, and available receipts passed.", "canary_failures": affected_by, "relevant_steps": f"submit_case_spec → get_evidence_ledger → solve_plan → submit_plan; records {relevant}"})

    decoy_summary: dict[str, dict[str, int]] = {}
    for case_items in decoy_results.values():
        for item in case_items:
            slot = decoy_summary.setdefault(item["type"], {"tested": 0, "unchanged": 0, "skipped": 0})
            if item.get("tested"):
                slot["tested"] += 1
                slot["unchanged"] += bool(item.get("unchanged"))
            else:
                slot["skipped"] += 1
    directional_summary: dict[str, dict[str, int]] = {}
    for case_items in directional_results.values():
        for item in case_items:
            slot = directional_summary.setdefault(item["kind"], {"tested": 0, "flipped": 0, "also_flipped_at_k_minus_1": 0})
            slot["tested"] += 1
            slot["flipped"] += bool(item.get("flipped_as_claimed"))
            slot["also_flipped_at_k_minus_1"] += bool(item.get("also_flipped_at_k_minus_1"))

    provider_calls = read_usage(RUNS_DIR / run_id / "usage.jsonl")
    usage = write_usage_report(CODE_DIR / "evaluation" / "usage_report.md", run_id, len(requests), provider_calls)
    result = {
        "run_id": run_id,
        "contract": contract,
        "contract_errors": contract_errors[:50],
        "evidence": {"cited": evidence_cited, "valid_and_case_scoped": evidence_valid, "precision": evidence_valid / evidence_cited if evidence_cited else 1},
        "receipts": {"checked": receipt_checked, "passed": receipt_passed, "pass_rate": receipt_passed / receipt_checked if receipt_checked else 1},
        "traces": {"expected": len(requests), "found": trace_count, "fallbacks": fallback_count, "tool_counts": dict(tool_counts)},
        "sample_accuracy": {name: {"correct": values[0], "total": values[1], "rate": values[0] / values[1] if values[1] else None} for name, values in sample_scores.items()},
        "decoys": decoy_summary,
        "directional": directional_summary,
        "canaries": canaries,
        "usage": usage,
        "cases": case_verdicts,
    }

    (run_dir / "evaluation.json").parent.mkdir(parents=True, exist_ok=True)
    (run_dir / "evaluation.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    _write_markdown(CODE_DIR / "evaluation" / "evaluation.md", result)
    return result


def _write_markdown(path: Path, result: dict[str, Any]) -> None:
    contract = result["contract"]
    lines = [
        "# Evaluation Report",
        "",
        f"Run: `{result['run_id']}`",
        "",
        "## Summary",
        "",
        "| Check family | Result |",
        "|---|---|",
        f"| Contract | header={contract['header_ok']}; rows={contract['rows']}; errors={contract['errors']} |",
        f"| Evidence citations | {result['evidence']['valid_and_case_scoped']}/{result['evidence']['cited']} case-scoped ({result['evidence']['precision']:.1%}) |",
        f"| Receipts | {result['receipts']['passed']}/{result['receipts']['checked']} independently recomputed ({result['receipts']['pass_rate']:.1%}) |",
        f"| Traces | {result['traces']['found']}/{result['traces']['expected']}; deterministic fallbacks {result['traces']['fallbacks']} |",
        "| CaseSpec agreement | Not measured; this scored-only run did not invoke the independent compiler audit |",
        "",
        "## Sample Accuracy",
        "",
        "| Field | Score |",
        "|---|---:|",
    ]
    for field, score in result["sample_accuracy"].items():
        lines.append(f"| {field} | {score['correct']}/{score['total']}" + (f" ({score['rate']:.1%}) |" if score["rate"] is not None else " |"))
    lines.extend(["", "## Decoy Invariance", "", "| Decoy | Tested | Plan unchanged | Skipped |", "|---|---:|---:|---:|"])
    for name, counts in sorted(result["decoys"].items()):
        lines.append(f"| {name} | {counts['tested']} | {counts['unchanged']} | {counts['skipped']} |")
    lines.extend(["", "## Directional Tipping Checks", "", "| Kind | Tested | Flipped as claimed | Also flipped at k−1 |", "|---|---:|---:|---:|"])
    for name, counts in sorted(result["directional"].items()):
        lines.append(f"| {name} | {counts['tested']} | {counts['flipped']} | {counts['also_flipped_at_k_minus_1']} |")
    lines.extend(["", "## Disabled-Canon Canaries", "", "Each variant reruns all scored requests with one evidence rule disabled. Cases whose decision fields or cited source IDs change are marked `FAIL` below.", "", "| Canary | Tested | Affected | Caught as FAIL | Decision changed | Citation set changed |", "|---|---:|---:|---:|---:|---:|"])
    for name, counts in sorted(result["canaries"].items()):
        lines.append(f"| {name} | {counts['tested']} | {counts['affected']} | {counts['caught']} | {counts['decision_changed']} | {counts['citations_changed']} |")
    lines.extend(["", "## Per Case", "", "| case_id | verdict | reason | relevant steps |", "|---|---|---|---|"])
    for item in result["cases"]:
        lines.append(f"| {item['case_id']} | {item['verdict']} | {item['reason'].replace('|', '\\|')} | {item['relevant_steps']} |")
    lines.append("")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--sample-run-id")
    parser.add_argument("--canaries-only", action="store_true", help="rerun both full-set disabled-canon canaries and mark affected cases FAIL in an existing evaluation report")
    args = parser.parse_args()
    if args.canaries_only:
        print(json.dumps(evaluate_canaries_only(args.run_id), indent=2))
        return 0
    result = evaluate(args.run_id, args.sample_run_id)
    print(json.dumps({"run_id": result["run_id"], "contract": result["contract"], "evidence": result["evidence"], "receipts": result["receipts"], "traces": result["traces"], "sample_accuracy": result["sample_accuracy"], "decoys": result["decoys"], "directional": result["directional"], "canaries": {name: {key: value for key, value in summary.items() if key != "cases"} for name, summary in result["canaries"].items()}}, indent=2))
    return 1 if result["contract_errors"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
