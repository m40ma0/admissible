"""Count how the offline rules exercise the scored requests and report gaps."""

from __future__ import annotations

import csv
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

CODE_DIR = Path(__file__).resolve().parents[1]
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from config import DATASET_DIR, REPO_ROOT
from admissible.canons import choose_outcome, controlling_limit
from admissible.casespec import compile_case
from admissible.clerk import tag_limit, tag_outcome
from admissible.data import DataStore


PATTERNS = {
    "p1_open_then_final_unique": "Qualification review still open → final unique qualifying outcomes after reconciliation",
    "p2_plain_then_randomized_pilot_final": "Plain cumulative row → final attributed randomized-placement pilot row",
    "p3_plain_then_signed_replacement": "Plain row → signed review replacing cumulative snapshot",
    "p4_migration_pending_then_reconciled": "Migration reconciliation pending → reconciled unique qualifying outcomes",
    "p5_signed_replacement_then_dashboard": "Signed → signed replacing → later operational dashboard export",
    "p6_dashboard_then_signed_replacement": "Signed → dashboard → later signed replacing row",
    "p7_plain_then_signed_return_reconciliation": "Plain row → signed return reconciliation",
}

LIMIT_KINDS = (
    "provisional",
    "signed_current",
    "future_window",
    "standard",
    "closed_or_zero_cap",
    "indivisible_booking",
    "creative_requirement",
    "embedded_test_terms",
)


def _number(value: Any) -> int:
    match = re.search(r"(\d+)$", str(value or ""))
    return int(match.group(1)) if match else -1


def _case_key(case_id: str) -> int:
    return _number(case_id)


def _json_list(row: dict[str, str], key: str) -> list[dict[str, Any]]:
    try:
        value = json.loads(row.get(key) or "[]")
        return value if isinstance(value, list) else []
    except (json.JSONDecodeError, TypeError):
        return []


def _classify_outcome_chain(rows: list[dict[str, Any]]) -> str | None:
    ordered = sorted(rows, key=lambda row: (str(row.get("reported_on") or ""), _number(row.get("report_id"))))
    definitions = [str(row.get("measurement_definition") or "").lower() for row in ordered]
    joined = " | ".join(definitions)
    if "qualification review still open" in joined and "final unique qualifying outcomes after reconciliation" in joined:
        return "p1_open_then_final_unique"
    if "migration reconciliation pending" in joined and "reconciled unique qualifying" in joined:
        return "p4_migration_pending_then_reconciled"
    if "signed return reconciliation" in joined:
        return "p7_plain_then_signed_return_reconciliation"
    dashboard_at = [index for index, item in enumerate(definitions) if "operational dashboard export" in item]
    replacement_at = [index for index, item in enumerate(definitions) if "signed review replacing" in item]
    if dashboard_at and replacement_at:
        if dashboard_at[-1] > replacement_at[-1]:
            return "p5_signed_replacement_then_dashboard"
        if replacement_at[-1] > dashboard_at[-1]:
            return "p6_dashboard_then_signed_replacement"
    if "final attributed outcome for the randomized placement pilot" in joined and any(not item.strip() for item in definitions):
        return "p2_plain_then_randomized_pilot_final"
    if "signed review replacing the cumulative snapshot" in joined and any(not item.strip() for item in definitions):
        return "p3_plain_then_signed_replacement"
    return None


def _eligible_campaign_deliveries(store: DataStore, request: dict[str, str]) -> list[dict[str, Any]]:
    eligible_scope_ids = {
        str(row["scope_id"])
        for row in store.index("scopes_by_case", request["case_id"])
        if row.get("eligible") == 1
    }
    campaign_ad_ids = {
        str(row["ad_id"])
        for row in store.table("ads")
        if row.get("campaign_id") == request["campaign_id"] and row.get("ad_source") == "campaign"
    }
    return sorted(
        [
            row for row in store.table("delivery_report")
            if str(row.get("scope_id")) in eligible_scope_ids and str(row.get("ad_id")) in campaign_ad_ids
        ],
        key=lambda row: _number(row.get("delivery_id")),
    )


def _pattern_audit(store: DataStore, requests: dict[str, dict[str, str]]) -> dict[str, Any]:
    hits: dict[str, dict[tuple[str, str], dict[str, Any]]] = {key: {} for key in PATTERNS}
    for case_id, request in requests.items():
        for delivery in _eligible_campaign_deliveries(store, request):
            delivery_id = str(delivery["delivery_id"])
            rows = [
                row for row in store.index("outcomes_by_delivery", delivery_id)
                if row.get("event") == request["success_event"] and row.get("stage") == "outcome"
            ]
            pattern = _classify_outcome_chain(rows)
            if not pattern:
                continue
            chosen, _rulings, status = choose_outcome(rows, request["success_event"], request["as_of"])
            hits[pattern][(case_id, delivery_id)] = {
                "case_id": case_id,
                "delivery_id": delivery_id,
                "selected_report_id": str(chosen.get("report_id")) if chosen else None,
                "selected_status": status,
                "selected_definition": str((chosen or {}).get("measurement_definition") or "").strip(),
            }
    result = {}
    for key, title in PATTERNS.items():
        values = list(hits[key].values())
        by_case: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for item in values:
            by_case[item["case_id"]].append(item)
        examples = []
        selected_groups: list[dict[str, Any]] = []
        for case_id in sorted(by_case, key=_case_key):
            selected_groups.append(sorted(by_case[case_id], key=lambda item: _number(item["delivery_id"]))[0])
            if len(selected_groups) == 2:
                break
        if len(selected_groups) < 2:
            used = {(item["case_id"], item["delivery_id"]) for item in selected_groups}
            for item in sorted(values, key=lambda item: (_case_key(item["case_id"]), _number(item["delivery_id"]))):
                if (item["case_id"], item["delivery_id"]) not in used:
                    selected_groups.append(item)
                    if len(selected_groups) == 2:
                        break
        examples = [
            {key: sample[key] for key in ("case_id", "delivery_id", "selected_report_id", "selected_status", "selected_definition")}
            for sample in selected_groups
        ]
        result[key] = {
            "pattern": title,
            "cases": len(by_case),
            "case_delivery_groups": len(values),
            "examples": examples,
        }
    return result


def _limit_features(row: dict[str, Any]) -> set[str]:
    tag = tag_limit(str(row.get("reason") or ""))
    kind = tag["authority"]
    features = {kind}
    if kind == "closed" or row.get("max_spend_usd") == 0 or row.get("remaining_capacity") == 0:
        features.add("closed_or_zero_cap")
    if tag["indivisible"]:
        features.add("indivisible_booking")
    if tag["creative_requirement"]:
        features.add("creative_requirement")
    if tag["test_terms"]:
        features.add("embedded_test_terms")
    return features


def _limit_audit(store: DataStore, requests: dict[str, dict[str, str]]) -> dict[str, Any]:
    matches: dict[str, dict[str, dict[str, Any]]] = {kind: {} for kind in LIMIT_KINDS}
    for case_id, request in requests.items():
        for delivery in _eligible_campaign_deliveries(store, request):
            scope_id, ad_id = str(delivery["scope_id"]), str(delivery["ad_id"])
            # Count limit kinds that were reported by the request cutoff. A visible
            # future-effective row is counted as a trap, but cannot control the plan.
            rows = [
                row for row in store.index("limits_by_scope", scope_id)
                if str(row.get("ad_id")) == ad_id
                and (not row.get("reported_on") or str(row["reported_on"])[:10] <= request["as_of"][:10])
            ]
            chosen, _rulings = controlling_limit(rows, request["as_of"])
            chosen_id = str(chosen.get("limit_id")) if chosen else None
            chosen_kind = ",".join(sorted(_limit_features(chosen))) if chosen else "none"
            for row in rows:
                for kind in _limit_features(row) & set(LIMIT_KINDS):
                    matches[kind].setdefault(case_id, {
                        "case_id": case_id,
                        "ad_id": ad_id,
                        "scope_id": scope_id,
                        "matched_limit_id": str(row.get("limit_id")),
                        "selected_limit_id": chosen_id,
                        "selected_limit_kind": chosen_kind,
                    })
    result = {}
    for kind in LIMIT_KINDS:
        cases = sorted(matches[kind], key=_case_key)
        result[kind] = {"cases": len(cases), "examples": [matches[kind][case_id] for case_id in cases[:2]]}
    return result


def _case_spec_audit(store: DataStore, requests: dict[str, dict[str, str]]) -> dict[str, Any]:
    lower = {case_id: request.get("question", "").lower() for case_id, request in requests.items()}
    regions = {
        case_id: [str(row.get("region") or "") for row in store.index("scopes_by_case", case_id)]
        for case_id in requests
    }
    rules: dict[str, list[tuple[str, Any]]] = {}

    def term_rule(label: str, term: str):
        return (label, lambda case_id: term in lower[case_id])

    def regex_rule(label: str, pattern: str):
        compiled = re.compile(pattern, re.I)
        return (label, lambda case_id: compiled.search(requests[case_id].get("question", "")) is not None)

    rules["markets_mentioned"] = [(f"region:{region}", lambda case_id, region=region: bool(region) and region.lower() in lower[case_id]) for region in sorted({value for rows in regions.values() for value in rows if value}, key=str.lower)]
    rules["choice_mode"] = [term_rule(f"choice_mode:{term}", term) for term in ("indivisible", "no partial booking", "full block", "full-budget alternative", "choose one budget", "either region", "one of the alternatives")]
    rules["max_alternatives"] = []
    rules["min_confirmed_outcomes"] = [regex_rule("regex:(?:at least|minimum of) N confirmed", r"(?:at least|minimum of)\s+(\d+)\s+confirmed")]
    rules["custom_secondary"] = [
        ("regex: formula verb AND rate/denominator", lambda case_id: bool(
            re.search(r"\b(?:divide|calculate|compute|formula|rate is|percentage is|per eligible)\b", requests[case_id].get("question", ""), re.I)
            and re.search(r"\b(?:rate|percent|percentage|divide|denominator|numerator)\b", requests[case_id].get("question", ""), re.I)
        ))
    ]
    rules["projection_rule"] = [regex_rule("regex: project whole qualifying outcomes by multiplying", r"\bproject\s+whole\s+qualifying\s+outcomes\s+by\s+multiplying\b")]
    rules["projection_rounding_rule"] = [regex_rule("regex: round projected count down to whole outcome", r"\bround\s+the\s+projected\s+count\s+down\s+to\s+a\s+whole\s+outcome\b")]
    rules["reference_delivery_id"] = [regex_rule(r"regex:\bdelivery_\d+\b", r"\b(delivery_\d+)\b")]
    rules["conditional_notes"] = [regex_rule("regex: conditional phrase", r"\b(?:only if|unless|provided that|except when|conditional on)\b")]
    claim_rules = (
        ("claim:account_team_credit", r"account team.{0,100}(?:credit|credits|attribute|attributes|claim|claims)"),
        ("claim:performance_deck_credit", r"performance deck.{0,100}(?:credit|credits|attribute|attributes|claim|claims)"),
        ("claim:past_report_looks_stronger", r"past (?:campaign )?report.{0,80}(?:look|looks|stronger|better)"),
        ("claim:dashboard_or_chart_assertion", r"(?:dashboard|chart|deck|report).{0,90}(?:looks? (?:stronger|better)|credits?|claims?|shows?|suggests?)"),
        ("claim:explicit_what_can_we_claim", r"what can (?:we|the team) claim|what is supported by the claim"),
    )
    rules["claim"] = [(name, lambda case_id, pattern=pattern: re.search(pattern, requests[case_id].get("question", ""), re.I) is not None) for name, pattern in claim_rules]
    rules["wants_order_of_booking"] = [term_rule(f"wants_order_of_booking:{term}", term) for term in ("booking order", "which booking to call first", "order to book")]
    rules["wants_breakdown_explanation"] = [term_rule(f"wants_breakdown_explanation:{term}", term) for term in ("breakdown", "which dimension matters", "explain which market")]
    rules["wants_ab_analysis"] = [
        *(term_rule(f"wants_ab_analysis:{term}", term) for term in ("completed comparison", "finished test", "finished comparison", "a/b test", "ab test")),
        ("conjunction:completed AND comparison", lambda case_id: "completed" in lower[case_id] and "comparison" in lower[case_id]),
        ("conjunction:finished AND test", lambda case_id: "finished" in lower[case_id] and "test" in lower[case_id]),
        ("conjunction:mature workflow results AND compare", lambda case_id: "mature workflow results" in lower[case_id] and "compare" in lower[case_id]),
    ]
    rules["wants_test_proposal"] = [
        *(term_rule(f"wants_test_proposal:{term}", term) for term in ("propose a test", "propose a single", "follow-up test", "future test", "controlled test", "test proposal", "specify a test", "testable sentence")),
        ("conjunction:propose AND test", lambda case_id: "propose" in lower[case_id] and "test" in lower[case_id]),
        ("conjunction:follow-up AND isolate", lambda case_id: "follow-up" in lower[case_id] and "isolate" in lower[case_id]),
        ("conjunction:experiment AND test", lambda case_id: "experiment" in lower[case_id] and "test" in lower[case_id]),
    ]
    rules["test_prices_given"] = [
        regex_rule(r"regex:\$N [of media] for each arm|per arm", r"\$\s*\d+(?:\.\d+)?\s+(?:of media )?(?:for each arm|per arm)"),
        regex_rule(r"regex:\$N-per-arm", r"\$\s*\d+(?:\.\d+)?[- ]per[- ]arm"),
    ]
    rules["test_result_needed_by"] = [(
        "regex: explicit result-by date (ISO or month-name)",
        lambda case_id: bool(compile_case(requests[case_id], regions[case_id]).test_result_needed_by),
    )]
    rules["wants_creative"] = [
        *(term_rule(f"wants_creative:placement_requirement:{term}", term) for term in ("creative requirement", "footage actually played", "placement requirement")),
        *(term_rule(f"wants_creative:inspect_video:{term}", term) for term in ("video opening", "opening shot", "timestamp", "video segment")),
        *(term_rule(f"wants_creative:inspect_image:{term}", term) for term in ("image", "still", "framing", "cup")),
        *(term_rule(f"wants_creative:inspect_copy:{term}", term) for term in ("copy", "sentence", "headline", "wording", "message")),
        term_rule("wants_creative:new_creative:new creative", "new creative"),
        term_rule("wants_creative:new_creative:write a creative brief", "write a creative brief"),
    ]
    rules["wants_peer_benchmark"] = [term_rule(f"wants_peer_benchmark:{term}", term) for term in ("peer", "borrow that angle")]

    no_rule: dict[str, int] = {}
    no_rule_examples: dict[str, list[str]] = {}
    for field, field_rules in rules.items():
        matched = {case_id for case_id in requests if any(test(case_id) for _name, test in field_rules)}
        no_rule[field] = len(requests) - len(matched)
        no_rule_examples[field] = sorted(set(requests) - matched, key=_case_key)[:5]

    # `max_alternatives` is not inferred by the current compiler.
    for field in ("max_alternatives",):
        no_rule[field] = len(requests)
        no_rule_examples[field] = sorted(requests, key=_case_key)[:5]

    rule_counts = {}
    for field, field_rules in rules.items():
        rule_counts[field] = [
            {"rule": name, "matches": sum(test(case_id) for case_id in requests),
             "examples": [case_id for case_id in sorted(requests, key=_case_key) if test(case_id)][:5]}
            for name, test in field_rules
        ]
    specs = {case_id: compile_case(request, regions[case_id]) for case_id, request in requests.items()}
    coverage_names = {
        "only_if_notes": lambda spec: bool(spec.conditional_notes),
        "custom_rate_formulas": lambda spec: bool(spec.custom_secondary),
        "projection_rules": lambda spec: bool(spec.projection_rule),
        "projection_rounding_rules": lambda spec: bool(spec.projection_rounding_rule),
        "result_by_cases": lambda spec: bool(spec.test_result_needed_by),
        "stakeholder_claims": lambda spec: bool(spec.claim),
    }
    coverage = {name: [case_id for case_id, spec in specs.items() if predicate(spec)] for name, predicate in coverage_names.items()}
    date_groups: dict[str, list[str]] = defaultdict(list)
    for case_id, spec in specs.items():
        if spec.test_result_needed_by:
            date_groups[spec.test_result_needed_by].append(case_id)
    return {
        "no_rule": no_rule,
        "no_rule_examples": no_rule_examples,
        "rule_counts": rule_counts,
        "heuristic_coverage": {name: {"count": len(case_ids), "case_ids": case_ids} for name, case_ids in coverage.items()},
        "distinct_result_by_dates": {value: case_ids for value, case_ids in sorted(date_groups.items())},
    }


STAKEHOLDER_RULES = {
    "account_team_credit": r"account team.{0,100}(?:credit|credits|attribute|attributes|claim|claims)",
    "performance_deck_credit": r"performance deck.{0,100}(?:credit|credits|attribute|attributes|claim|claims)",
    "past_report_looks_stronger": r"past (?:campaign )?report.{0,80}(?:look|looks|stronger|better)",
    "dashboard_or_chart_assertion": r"(?:dashboard|chart|deck|report).{0,90}(?:looks? (?:stronger|better)|credits?|claims?|shows?|suggests?)",
    "explicit_what_can_we_claim": r"what can (?:we|the team) claim|what is supported by the claim",
}

CREATIVE_CUES = {
    "copy": r"\b(copy|sentence|headline|wording|message|caption)\b",
    "image": r"\b(image|still|thumbnail|cover|artwork|picture|photo|framing|visual)\b",
    "video": r"\b(video|footage|playback|segment|cut)\b|opening shot",
    "timestamps": r"\b(timestamp|time stamp|timecode)\b|\b\d{1,2}:\d{2}(?:\.\d+)?\b",
}


def _gap_audit(store: DataStore, requests: dict[str, dict[str, str]], outputs: dict[str, dict[str, str]]) -> dict[str, Any]:
    test_missing: dict[str, list[str]] = {"test_proposal": [], "completed_test_analysis": []}
    creative_missing: dict[str, list[str]] = {kind: [] for kind in CREATIVE_CUES}
    creative_missing["any_creative_cue"] = []
    stakeholder_cases: dict[str, set[str]] = defaultdict(set)
    for case_id, request in requests.items():
        output = outputs.get(case_id, {})
        question = request.get("question", "")
        lower = question.lower()
        regions = [str(row.get("region") or "") for row in store.index("scopes_by_case", case_id)]
        spec = compile_case(request, regions)
        comparisons = _json_list(output, "comparisons_json")
        if not comparisons:
            if spec.wants_test_proposal:
                test_missing["test_proposal"].append(case_id)
            if spec.wants_ab_analysis:
                test_missing["completed_test_analysis"].append(case_id)
        creatives = _json_list(output, "creative_recommendations_json")
        if not creatives:
            matched_cues = [kind for kind, pattern in CREATIVE_CUES.items() if re.search(pattern, lower, re.I)]
            for kind in matched_cues:
                creative_missing[kind].append(case_id)
            if matched_cues or spec.wants_creative != "none":
                creative_missing["any_creative_cue"].append(case_id)
        for rule, pattern in STAKEHOLDER_RULES.items():
            if re.search(pattern, question, re.I):
                stakeholder_cases[rule].add(case_id)

    stakeholder_union = set().union(*stakeholder_cases.values()) if stakeholder_cases else set()
    no_decoy_ref = []
    for case_id in sorted(stakeholder_union, key=_case_key):
        request, output = requests[case_id], outputs.get(case_id, {})
        scope_rows = store.index("scopes_by_case", case_id)
        scope_ids = {str(row["scope_id"]) for row in scope_rows}
        ineligible_scopes = {str(row["scope_id"]) for row in scope_rows if row.get("eligible") != 1}
        decoy_ids = {str(row["delivery_id"]) for row in store.table("delivery_report") if str(row.get("scope_id")) in ineligible_scopes}
        scoped_delivery_ids = {str(row["delivery_id"]) for row in store.table("delivery_report") if str(row.get("scope_id")) in scope_ids}
        for report in store.table("outcome_reports"):
            if str(report.get("delivery_id")) not in scoped_delivery_ids:
                continue
            definition = str(report.get("measurement_definition") or "")
            tag = tag_outcome(definition)
            if tag["authority"] == "non_authoritative" or tag["is_proxy_measure"] or report.get("stage") != "outcome":
                decoy_ids.add(str(report.get("report_id")))
        for delivery in store.table("delivery_report"):
            if str(delivery.get("scope_id")) not in scope_ids:
                continue
            ad = store.row("ads", str(delivery.get("ad_id"))) or {}
            if ad.get("ad_source") == "peer":
                decoy_ids.add(str(ad.get("ad_id")))
        cited = {str(item.get("source_id")) for item in _json_list(output, "evidence_refs_json")}
        if not (cited & decoy_ids):
            matched_rules = [rule for rule, ids in stakeholder_cases.items() if case_id in ids]
            no_decoy_ref.append({"case_id": case_id, "signals": matched_rules, "question_excerpt": request.get("question", "")[:220], "decoy_record_candidates": len(decoy_ids)})

    return {
        "test_without_comparison": {key: sorted(set(values), key=_case_key) for key, values in test_missing.items()},
        "creative_without_recommendation": {key: sorted(set(values), key=_case_key) for key, values in creative_missing.items()},
        "stakeholder_signals": {key: sorted(values, key=_case_key) for key, values in stakeholder_cases.items()},
        "stakeholder_union_count": len(stakeholder_union),
        "stakeholder_without_decoy_ref": no_decoy_ref,
        "stakeholder_rule_definitions": STAKEHOLDER_RULES,
        "creative_cue_definitions": CREATIVE_CUES,
    }


def _source_scan() -> dict[str, Any]:
    source_roots = [CODE_DIR / "admissible", CODE_DIR / "tests", CODE_DIR / "main.py"]
    source_files: list[Path] = []
    for root in source_roots:
        source_files.extend([root] if root.is_file() else sorted(root.rglob("*.py")))
    case_refs: list[dict[str, Any]] = []
    case_dispatch: list[dict[str, Any]] = []
    campaign_dispatch: list[dict[str, Any]] = []
    answer_templates: list[dict[str, Any]] = []
    case_re = re.compile(r"case_\d+")
    case_branch_re = re.compile(r"\b(?:if|elif)\b.*\bcase_id\b.*(?:==|in)\s*['\"]case_\d+['\"]", re.I)
    campaign_branch_re = re.compile(r"\b(?:if|elif)\b.*\bcampaign_id\b.*==\s*['\"]campaign_[A-Za-z0-9_]+['\"]", re.I)
    template_re = re.compile(r"oolong|da hong pao|single.cup|cup framing|cup count|starter[- ]test|expected.output|release.notes|northeast ios facebook feed|pickup.time selector|practice organization|opening scene|verification instruction|approved first.order delivery message", re.I)
    for path in source_files:
        relative = str(path.relative_to(CODE_DIR))
        runtime_source = "tests/" not in relative
        for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if case_re.search(line):
                case_refs.append({"file": relative, "line": line_number, "text": line.strip()})
            if runtime_source and case_branch_re.search(line):
                case_dispatch.append({"file": relative, "line": line_number, "text": line.strip()})
            if runtime_source and campaign_branch_re.search(line):
                campaign_dispatch.append({"file": relative, "line": line_number, "text": line.strip()})
            if template_re.search(line):
                answer_templates.append({"file": relative, "line": line_number, "text": line.strip()})
    return {
        "case_id_literal_matches": case_refs,
        "literal_case_dispatch_branches": case_dispatch,
        "literal_campaign_id_dispatch_branches": campaign_dispatch,
        "sample_like_answer_template_matches": answer_templates,
    }


def build_audit() -> dict[str, Any]:
    store = DataStore(DATASET_DIR)
    requests = {row["case_id"]: row for row in store.requests}
    output_path = REPO_ROOT / "output.csv"
    with output_path.open(encoding="utf-8-sig", newline="") as handle:
        outputs = {row["case_id"]: row for row in csv.DictReader(handle)}
    return {
        "scored_requests": len(requests),
        "section_6_1_outcome_patterns": _pattern_audit(store, requests),
        "section_6_2_limit_kinds": _limit_audit(store, requests),
        "casespec": _case_spec_audit(store, requests),
        "request_output_gaps": _gap_audit(store, requests, outputs),
        "source_scan": _source_scan(),
    }


def _markdown(result: dict[str, Any]) -> str:
    lines = ["# Offline Generalization Audit", "", f"Scored requests: {result['scored_requests']}", "",
             "Counts are case counts: a case is counted once per category. 6.1 also reports the number of case-delivery groups. Pattern classification uses the measurement-definition sequences named in BUILD_SPEC.md. The selected record is the result of the current `choose_outcome` canon for that request's event and cutoff.",
             "", "## Section 6.1 outcome-conflict patterns", "", "| Pattern | Cases | Case-delivery groups | Example case → delivery → selected report (status) |", "|---|---:|---:|---|"]
    for key, item in result["section_6_1_outcome_patterns"].items():
        examples = "; ".join(f"{x['case_id']} → {x['delivery_id']} → {x['selected_report_id'] or 'none'} ({x['selected_status']})" for x in item["examples"])
        lines.append(f"| {item['pattern']} | {item['cases']} | {item['case_delivery_groups']} | {examples or 'No scored eligible candidate hit'} |")
    lines.extend(["", "## Section 6.2 limit kinds", "", "Kinds are non-exclusive. The selected limit is shown for each example candidate; `none` means no reported and effective limit controlled at that request's cutoff.", "", "| Limit kind | Cases | Example case / ad / scope: matched record → selected record (selected kind) |", "|---|---:|---|"])
    for kind, item in result["section_6_2_limit_kinds"].items():
        examples = "; ".join(f"{x['case_id']} / {x['ad_id']} / {x['scope_id']}: {x['matched_limit_id']} → {x['selected_limit_id'] or 'none'} ({x['selected_limit_kind']})" for x in item["examples"])
        lines.append(f"| {kind} | {item['cases']} | {examples or 'No scored candidate hit'} |")
    lines.extend(["", "## CaseSpec keyword and regex rules", "", "### Heuristic coverage", "", "| Category | Cases |", "|---|---:|"])
    for field, item in result["casespec"]["heuristic_coverage"].items():
        lines.append(f"| {field} | {item['count']} |")
    lines.append(f"| distinct result-by dates | {len(result['casespec']['distinct_result_by_dates'])} |")
    for date_value, case_ids in result["casespec"]["distinct_result_by_dates"].items():
        lines.append(f"- {date_value}: {', '.join(case_ids)}")
    lines.extend(["", "### Per-field questions with no rule match", "", "| CaseSpec field | No rule match |", "|---|---:|"])
    for field, count in result["casespec"]["no_rule"].items():
        lines.append(f"| {field} | {count} |")
    lines.extend(["", "### Individual trigger counts", "", "Rule counts can overlap because each literal is counted independently.", "", "| Field | Trigger | Matches | Example case IDs |", "|---|---|---:|---|"])
    for field, items in result["casespec"]["rule_counts"].items():
        for item in items:
            lines.append(f"| {field} | `{item['rule']}` | {item['matches']} | {', '.join(item['examples'])} |")
    gaps = result["request_output_gaps"]
    lines.extend(["", "## Request/output gaps", "", "### CaseSpec recognizes a test request but `comparisons_json` is empty", ""])
    for kind, case_ids in gaps["test_without_comparison"].items():
        lines.append(f"- {kind}: {len(case_ids)} — {', '.join(case_ids) or 'none'}")
    lines.extend(["", "### Creative cues but no creative recommendation", ""])
    for kind, case_ids in gaps["creative_without_recommendation"].items():
        lines.append(f"- {kind}: {len(case_ids)} — {', '.join(case_ids) or 'none'}")
    lines.extend(["", "### Stakeholder claim cues without a decoy evidence reference", "", f"Stakeholder cue union: {gaps['stakeholder_union_count']} cases. Decoy reference means a citation to a non-authoritative/proxy/funnel outcome, an ineligible-scope delivery, or a peer ad. The cue regexes are listed in the machine-readable JSON.", ""])
    lines.extend([f"- Stakeholder cue `{rule}`: {len(case_ids)} cases" for rule, case_ids in gaps["stakeholder_signals"].items()])
    lines.append("")
    for item in gaps["stakeholder_without_decoy_ref"]:
        lines.append(f"- {item['case_id']} ({', '.join(item['signals'])}; {item['decoy_record_candidates']} decoy candidates): {item['question_excerpt']}")
    scan = result["source_scan"]
    lines.extend(["", "## Code grep audit", "", "Sample case IDs remain in tests and docstrings. The runtime scan checks for literal case/campaign dispatches and sample-like answer templates.", "", "| Grep audit | Matches |", "|---|---:|"])
    lines.append(f"| `case_[0-9]+` references in Python sources | {len(scan['case_id_literal_matches'])} |")
    lines.append(f"| Literal case-ID dispatcher branches | {len(scan['literal_case_dispatch_branches'])} |")
    lines.append(f"| Literal campaign-ID dispatcher branches | {len(scan['literal_campaign_id_dispatch_branches'])} |")
    lines.append(f"| Sample-like answer/template lines | {len(scan['sample_like_answer_template_matches'])} |")
    lines.extend(["", "Sample-like template matches:"])
    for item in scan["sample_like_answer_template_matches"]:
        lines.append(f"- `{item['file']}:{item['line']}`: {item['text']}")
    lines.extend(["", "Raw case-ID references (tests/comments are included):"])
    for item in scan["case_id_literal_matches"]:
        lines.append(f"- `{item['file']}:{item['line']}`: {item['text']}")
    lines.append("")
    return "\n".join(lines)


def main() -> int:
    result = build_audit()
    json_path = CODE_DIR / "evaluation" / "generalization_audit.json"
    md_path = CODE_DIR / "evaluation" / "generalization_audit.md"
    json_path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    md_path.write_text(_markdown(result), encoding="utf-8")
    print(json.dumps({
        "scored_requests": result["scored_requests"],
        "section_6_1": {key: {"cases": value["cases"], "case_delivery_groups": value["case_delivery_groups"], "examples": value["examples"]} for key, value in result["section_6_1_outcome_patterns"].items()},
        "section_6_2": {key: value["cases"] for key, value in result["section_6_2_limit_kinds"].items()},
        "casespec_no_rule": result["casespec"]["no_rule"],
        "request_output_gaps": {
            "test_without_comparison": {key: len(value) for key, value in result["request_output_gaps"]["test_without_comparison"].items()},
            "creative_without_recommendation": {key: len(value) for key, value in result["request_output_gaps"]["creative_without_recommendation"].items()},
            "stakeholder_union": result["request_output_gaps"]["stakeholder_union_count"],
            "stakeholder_without_decoy_ref": len(result["request_output_gaps"]["stakeholder_without_decoy_ref"]),
        },
        "source_scan": {
            "case_id_literal_matches": len(result["source_scan"]["case_id_literal_matches"]),
            "literal_case_dispatch_branches": len(result["source_scan"]["literal_case_dispatch_branches"]),
            "literal_campaign_id_dispatch_branches": len(result["source_scan"]["literal_campaign_id_dispatch_branches"]),
            "sample_like_answer_template_matches": len(result["source_scan"]["sample_like_answer_template_matches"]),
        },
        "reports": [str(md_path), str(json_path)],
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
