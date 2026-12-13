"""Field-by-field comparison of a sample run with the worked sample output."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any

CODE_DIR = Path(__file__).resolve().parents[1]
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from config import DATASET_DIR, RUNS_DIR


def _read(path: Path) -> dict[str, dict[str, str]]:
    if not path.exists():
        return {}
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return {row["case_id"]: row for row in csv.DictReader(handle)}


def _json_cell(row: dict[str, str] | None, field: str) -> list[dict[str, Any]]:
    if not row or not row.get(field):
        return []
    try:
        value = json.loads(row[field])
        return value if isinstance(value, list) else []
    except (json.JSONDecodeError, TypeError):
        return []


def _candidate_key(item: dict[str, Any]) -> tuple[str, str]:
    return (str(item.get("ad_variant_id")), str((item.get("scope") or {}).get("scope_id")))


def compare(expected: dict[str, dict[str, str]], actual: dict[str, dict[str, str]]) -> dict[str, tuple[int, int]]:
    case_ids = sorted(expected)
    denominator = len(case_ids)
    fields = {name: 0 for name in ("allocations", "unallocated", "candidate_set", "creative_ad_reference", "comparison_id_arms", "comparison_varied_held_fixed")}
    candidate_hits = candidate_total = 0
    evidence_intersection = expected_sources = actual_sources = 0

    for case_id in case_ids:
        want, got = expected[case_id], actual.get(case_id)
        if not got:
            continue
        expected_alloc = sorted((str(x.get("ad_variant_id")), str((x.get("scope") or {}).get("scope_id")), float(x.get("allocation_usd", 0))) for x in _json_cell(want, "allocations_json"))
        actual_alloc = sorted((str(x.get("ad_variant_id")), str((x.get("scope") or {}).get("scope_id")), float(x.get("allocation_usd", 0))) for x in _json_cell(got, "allocations_json"))
        fields["allocations"] += expected_alloc == actual_alloc
        try:
            fields["unallocated"] += float(want["unallocated_budget_usd"]) == float(got["unallocated_budget_usd"])
        except (KeyError, ValueError, TypeError):
            pass

        expected_metrics = {_candidate_key(item): item for item in _json_cell(want, "decision_metrics_json")}
        actual_metrics = {_candidate_key(item): item for item in _json_cell(got, "decision_metrics_json")}
        fields["candidate_set"] += set(expected_metrics) == set(actual_metrics)
        candidate_total += len(expected_metrics)
        for key, expected_item in expected_metrics.items():
            actual_item = actual_metrics.get(key)
            if not actual_item:
                continue
            candidate_hits += all(
                (expected_item.get(metric) or {}).get(subfield) == (actual_item.get(metric) or {}).get(subfield)
                for metric, subfield in (("primary", "value"), ("primary", "status"), ("secondary", "value"), ("secondary", "status"), ("secondary", "meets_limit"))
            )

        wanted_creative = _json_cell(want, "creative_recommendations_json")
        observed_creative = _json_cell(got, "creative_recommendations_json")
        fields["creative_ad_reference"] += sorted(((item.get("ad_variant_id"), item.get("reference")) for item in wanted_creative), key=repr) == sorted(((item.get("ad_variant_id"), item.get("reference")) for item in observed_creative), key=repr)
        wanted_comparisons = _json_cell(want, "comparisons_json")
        observed_comparisons = _json_cell(got, "comparisons_json")
        fields["comparison_id_arms"] += sorted(((item.get("comparison_id"), tuple(item.get("arms", []))) for item in wanted_comparisons), key=repr) == sorted(((item.get("comparison_id"), tuple(item.get("arms", []))) for item in observed_comparisons), key=repr)
        fields["comparison_varied_held_fixed"] += sorted(((tuple(item.get("varied", [])), tuple(item.get("held_fixed", []))) for item in wanted_comparisons), key=repr) == sorted(((tuple(item.get("varied", [])), tuple(item.get("held_fixed", []))) for item in observed_comparisons), key=repr)

        wanted_sources = {str(item.get("source_id")) for item in _json_cell(want, "evidence_refs_json") if item.get("source_id")}
        observed_sources = {str(item.get("source_id")) for item in _json_cell(got, "evidence_refs_json") if item.get("source_id")}
        expected_sources += len(wanted_sources)
        actual_sources += len(observed_sources)
        evidence_intersection += len(wanted_sources & observed_sources)

    return {
        **{field: (score, denominator) for field, score in fields.items()},
        "candidate value/status/limit": (candidate_hits, candidate_total),
        "evidence source recall": (evidence_intersection, expected_sources),
        "evidence source precision": (evidence_intersection, actual_sources),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-id")
    args = parser.parse_args()
    if args.run_id:
        run_id = args.run_id
    else:
        runs = sorted(path for path in RUNS_DIR.glob("*/sample_output.csv")) if RUNS_DIR.exists() else []
        run_id = runs[-1].parent.name if runs else ""
    expected_path = DATASET_DIR / "sample_output.csv"
    actual_path = RUNS_DIR / run_id / "sample_output.csv" if run_id else RUNS_DIR / "missing" / "sample_output.csv"
    expected, actual = _read(expected_path), _read(actual_path)
    scores = compare(expected, actual)
    print(f"Sample diff: expected={len(expected)} actual={len(actual)}")
    for field, (correct, total) in scores.items():
        print(f"{field}: {correct}/{total}" + (f" ({correct / total:.1%})" if total else " (no sample inputs)"))
    if not expected:
        print(f"Worked samples unavailable: {expected_path}")
    if not actual:
        print(f"Sample run unavailable: {actual_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
