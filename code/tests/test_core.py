from __future__ import annotations

import sys
import unittest
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))
sys.path.insert(0, str(ROOT / "code" / "evaluation"))

from admissible.canons import choose_outcome, choose_secondary, visible
from admissible.casespec import compile_case
from admissible.clerk import tag_ab, tag_limit
from admissible.data import DataStore
from admissible.metrics import build_candidates
from admissible.mcp_server import _test_timing
from admissible.planner import plan_case
from admissible.receipts import check_receipt
from admissible.abtests import analyze_visible_comparisons
from admissible.creative import recommend_creatives
from admissible.model_runner import full_agent_reasons
from mutations import directional_cases, invariance_cases


class DeterministicCoreTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.store = DataStore(ROOT / "dataset")

    def test_cost_rounding_uses_python_ties_to_even(self) -> None:
        self.assertEqual(round(82 / 16, 2), 5.12)
        self.assertEqual(round(5.125, 2), 5.12)

    def test_cutoff_is_inclusive_and_future_rows_are_invisible(self) -> None:
        self.assertTrue(visible({"reported_on": "2026-01-17"}, "2026-01-17"))
        self.assertFalse(visible({"reported_on": "2026-01-18"}, "2026-01-17"))

    def test_dashboard_export_cannot_replace_signed_outcome(self) -> None:
        rows = [
            {"report_id": "outcome-report_1", "event": "purchase", "stage": "outcome", "count": 13, "reported_on": "2026-01-01", "measurement_definition": "Signed review"},
            {"report_id": "outcome-report_2", "event": "purchase", "stage": "outcome", "count": 27, "reported_on": "2026-01-02", "measurement_definition": "Operational dashboard export includes repeated submissions"},
        ]
        selected, rulings, status = choose_outcome(rows, "purchase", "2026-01-03")
        self.assertEqual(selected["report_id"], "outcome-report_1")
        self.assertEqual(status, "confirmed")
        self.assertTrue(any(r.record_id == "outcome-report_2" and r.verdict == "excluded" for r in rulings))

    def test_pending_review_blocks_standard_snapshot_until_final_arrives(self) -> None:
        rows = [
            {"report_id": "outcome-report_1", "event": "purchase", "stage": "outcome", "count": 30, "reported_on": "2026-01-01", "measurement_definition": ""},
            {"report_id": "outcome-report_2", "event": "purchase", "stage": "outcome", "count": None, "settles_on": "2026-01-05", "reported_on": "2026-01-02", "measurement_definition": "Qualification review still open"},
        ]
        selected, _, status = choose_outcome(rows, "purchase", "2026-01-03")
        self.assertEqual(selected["report_id"], "outcome-report_2")
        self.assertEqual(status, "pending")
        rows.append({"report_id": "outcome-report_3", "event": "purchase", "stage": "outcome", "count": 12, "reported_on": "2026-01-04", "measurement_definition": "Final unique qualifying outcomes after reconciliation"})
        selected, _, status = choose_outcome(rows, "purchase", "2026-01-04")
        self.assertEqual(selected["report_id"], "outcome-report_3")
        self.assertEqual(status, "confirmed")

    def test_zero_is_confirmed_but_null_with_settle_date_is_pending(self) -> None:
        zero, zero_status = choose_secondary([{"report_id": "secondary-report_1", "metric": "returns", "numerator": 0, "denominator": 10, "reported_on": "2026-01-01"}], "returns", "2026-01-01")
        blank, blank_status = choose_secondary([{"report_id": "secondary-report_2", "metric": "returns", "numerator": None, "denominator": 10, "settles_on": "2026-01-02", "reported_on": "2026-01-01"}], "returns", "2026-01-01")
        self.assertEqual((zero["numerator"], zero_status), (0, "confirmed"))
        self.assertEqual((blank["numerator"], blank_status), (None, "pending"))

    def test_case_02_excludes_ineligible_chicago_lookalike_from_candidates(self) -> None:
        request = next(row for row in self.store.samples if row["case_id"] == "case_02")
        candidates = build_candidates(self.store, request, set())
        self.assertEqual(len(candidates), 10)
        self.assertEqual({candidate.scope_id for candidate in candidates}, {"scope_40", "scope_54"})

    def test_case_25_operator_accepts_exact_quality_floor(self) -> None:
        request = next(row for row in self.store.samples if row["case_id"] == "case_25")
        candidates = build_candidates(self.store, request, set())
        at_floor = next(candidate for candidate in candidates if candidate.ad_id == "ad_113" and candidate.scope_id == "scope_94")
        self.assertEqual(at_floor.secondary["value"], 94.0)
        self.assertIs(at_floor.secondary["meets_limit"], True)

    def _outcomes_for(self, delivery_id: str) -> tuple[str, list[dict[str, object]]]:
        rows = self.store.index("outcomes_by_delivery", delivery_id)
        event = next(row["event"] for row in rows if row.get("stage") == "outcome")
        return event, [row for row in rows if row.get("event") == event and row.get("stage") == "outcome"]

    def test_pending_review_then_final_reconciliation_pattern(self) -> None:
        event, rows = self._outcomes_for("delivery_1003")
        before, _, status = choose_outcome(rows, event, "2026-12-13")
        after, _, final_status = choose_outcome(rows, event, "2026-12-16")
        self.assertEqual((before["report_id"], status), ("outcome-report_2065", "pending"))
        self.assertEqual((after["report_id"], final_status), ("outcome-report_2066", "confirmed"))

    def test_plain_cumulative_then_final_randomized_pilot_pattern(self) -> None:
        event, rows = self._outcomes_for("delivery_1531")
        selected, _, status = choose_outcome(rows, event, "2026-06-05")
        self.assertEqual((selected["report_id"], selected["count"], status), ("outcome-report_5218", 28, "confirmed"))

    def test_plain_snapshot_then_signed_replacement_pattern(self) -> None:
        event, rows = self._outcomes_for("delivery_1000")
        selected, _, status = choose_outcome(rows, event, "2026-08-28")
        self.assertEqual((selected["report_id"], selected["count"], status), ("outcome-report_2059", 70, "confirmed"))

    def test_migration_pending_then_reconciled_unique_pattern(self) -> None:
        groups: dict[str, list[dict[str, object]]] = {}
        for row in self.store.table("outcome_reports"):
            groups.setdefault(str(row["delivery_id"]), []).append(row)
        matched = False
        for rows in groups.values():
            pending = next((row for row in rows if "migration reconciliation pending" in str(row.get("measurement_definition") or "").lower()), None)
            final = next((row for row in rows if "reconciled unique" in str(row.get("measurement_definition") or "").lower()), None)
            if pending and final and pending.get("event") == final.get("event"):
                selected, _, status = choose_outcome(rows, str(pending["event"]), str(pending["reported_on"]))
                settled, _, final_status = choose_outcome(rows, str(final["event"]), str(final["reported_on"]))
                self.assertEqual((selected["report_id"], status), (pending["report_id"], "pending"))
                self.assertEqual((settled["report_id"], final_status), (final["report_id"], "confirmed"))
                matched = True
        self.assertTrue(matched)

    def test_later_dashboard_never_replaces_signed_reconciliation(self) -> None:
        event, rows = self._outcomes_for("delivery_1061")
        selected, rulings, status = choose_outcome(rows, event, "2026-01-29")
        self.assertEqual((selected["report_id"], selected["count"], status), ("outcome-report_2200", 13, "confirmed"))
        self.assertTrue(any(r.record_id == "outcome-report_5211" and r.verdict == "excluded" for r in rulings))

    def test_signed_row_after_dashboard_controls(self) -> None:
        event, rows = self._outcomes_for("delivery_923")
        selected, _, status = choose_outcome(rows, event, "2026-01-30")
        self.assertEqual((selected["report_id"], selected["count"], status), ("outcome-report_1882", 13, "confirmed"))

    def test_signed_return_reconciliation_removes_returned_orders(self) -> None:
        event, rows = self._outcomes_for("delivery_649")
        selected, _, status = choose_outcome(rows, event, "2026-09-25")
        self.assertEqual((selected["report_id"], selected["count"], status), ("outcome-report_5217", 83, "confirmed"))

    def test_case_receipts_recompute_through_raw_sql(self) -> None:
        request = next(row for row in self.store.samples if row["case_id"] == "case_32")
        _, trace = plan_case(self.store, request)
        self.assertTrue(trace["receipts"])
        self.assertTrue(all(check_receipt(receipt, ROOT / "dataset") for receipt in trace["receipts"]))

    def test_planted_irrelevant_decoys_leave_sample_plan_unchanged(self) -> None:
        request = next(row for row in self.store.samples if row["case_id"] == "case_02")
        baseline, _ = plan_case(self.store, request)
        checks = invariance_cases(self.store, request, baseline)
        applicable = [item for item in checks if item.get("tested")]
        self.assertGreaterEqual(len(applicable), 5)
        self.assertTrue(all(item["unchanged"] for item in applicable))

    def test_secondary_tipping_point_flips_at_k_but_not_k_minus_one(self) -> None:
        request = next(row for row in self.store.samples if row["case_id"] == "case_25")
        row, trace = plan_case(self.store, request)
        trace["rendered_row"] = row
        checks = directional_cases(self.store, request, trace)
        self.assertTrue(checks)
        self.assertTrue(all(item["flipped_as_claimed"] for item in checks))
        self.assertTrue(all(not item["also_flipped_at_k_minus_1"] for item in checks))

    def test_case_91_comparison_uses_visible_campaign_ab_test_records(self) -> None:
        request = next(row for row in self.store.requests if row["case_id"] == "case_91")
        regions = [str(row.get("region") or "") for row in self.store.index("scopes_by_case", request["case_id"])]
        spec = compile_case(request, regions)
        candidates = build_candidates(self.store, request, set())
        comparisons = analyze_visible_comparisons(self.store, request, spec, candidates, set())
        comparison = next(item for item in comparisons if item["comparison_id"] == "ab-test_47")
        self.assertEqual(comparison["arms"], ["arm_01", "arm_02"])
        source_rows = [row for row in self.store.table("ab_tests") if row["comparison_id"] == "ab-test_47"]
        self.assertEqual(comparison["varied"], list(dict.fromkeys(tag for row in source_rows for tag in tag_ab(row["changed_element"], "changed_element")["varied"])))
        self.assertIsNone(comparison["finding"])
        self.assertTrue(all(item["outcome"]["report_id"] for item in comparison["arm_results"]))

    def test_case_71_creative_output_contains_source_facts_without_authored_copy(self) -> None:
        request = next(row for row in self.store.requests if row["case_id"] == "case_71")
        regions = [str(row.get("region") or "") for row in self.store.index("scopes_by_case", request["case_id"])]
        spec = compile_case(request, regions)
        candidates = build_candidates(self.store, request, set())
        allocations = []
        recommendations, _ = recommend_creatives(self.store, request, spec, candidates, allocations)
        self.assertTrue(recommendations)
        recommendation = recommendations[0]
        self.assertIsNone(recommendation["proposed_change"])
        self.assertIsNone(recommendation["reason"])
        self.assertEqual(recommendation["evidence"]["ad_copy"], self.store.row("ads", recommendation["ad_variant_id"])["ad_copy"])

    def test_case_71_played_footage_limit_is_extracted_and_routes_to_agent(self) -> None:
        request = next(row for row in self.store.requests if row["case_id"] == "case_71")
        selected = next(row for row in self.store.table("ad_limits") if row["limit_id"] == "ad-limit_819")
        requirement = tag_limit(selected["reason"])["creative_requirement"]
        self.assertIn("forward-facing outdoor running footage", requirement)
        self.assertNotIn("approved package uses", requirement)
        row, _ = plan_case(self.store, request)
        self.assertIn("placement_requirement", full_agent_reasons(self.store, request, row))

    def test_case_78_served_image_limit_is_extracted(self) -> None:
        selected = next(row for row in self.store.table("ad_limits") if row["limit_id"] == "ad-limit_927")
        requirement = tag_limit(selected["reason"])["creative_requirement"]
        self.assertIn("white SKU display", requirement)
        self.assertIn("light upper and contrasting Swoosh", requirement)

    def test_case_52_86_93_409_limits_retain_positive_and_exclusion_details(self) -> None:
        expected = {
            "ad-limit_703": ("top 76%", "another store address"),
            "ad-limit_867": ("train rider visibly holding", "isolated pack shot"),
            "ad-limit_904": ("dark device hero", "silver-device front-and-back render"),
            "ad-limit_897": ("actual image shows the tilted dresser", "headline-only comparison asset"),
        }
        for limit_id, phrases in expected.items():
            with self.subTest(limit_id=limit_id):
                row = next(row for row in self.store.table("ad_limits") if row["limit_id"] == limit_id)
                requirement = tag_limit(row["reason"])["creative_requirement"]
                for phrase in phrases:
                    self.assertIn(phrase, requirement)

    def test_operational_sku_limit_is_not_a_creative_requirement(self) -> None:
        tag = tag_limit("Updated operations approval for eligible SKU units with a holiday pickup promise. Availability is local and cannot be transferred.")
        self.assertIsNone(tag["creative_requirement"])

    def test_case_spec_rule_coverage_counts_and_result_dates(self) -> None:
        specs = {row["case_id"]: compile_case(row, []) for row in self.store.requests}
        self.assertEqual(sum(bool(spec.conditional_notes) for spec in specs.values()), 33)
        self.assertEqual(sum(bool(spec.custom_secondary) for spec in specs.values()), 20)
        self.assertEqual(sum(bool(spec.projection_rule) for spec in specs.values()), 10)
        self.assertEqual(sum(bool(spec.projection_rounding_rule) for spec in specs.values()), 10)
        self.assertEqual(sum(bool(spec.claim) for spec in specs.values()), 105)
        date_cases = {case_id: spec.test_result_needed_by for case_id, spec in specs.items() if spec.test_result_needed_by}
        self.assertEqual(len(date_cases), 6)
        self.assertEqual(set(date_cases.values()), {"2026-01-31", "2026-12-13", "2026-02-25"})

    def test_price_test_computes_result_date_and_only_reports_requested_deadlines(self) -> None:
        terms = {"min_recipients_per_arm": 15, "assigned_per_arm_per_day": 18, "review_days_after_delivery": 2, "start_date": "2026-01-20"}
        fits = _test_timing(terms, "2026-01-23")
        misses = _test_timing(terms, "2026-01-22")
        self.assertEqual((fits["delivery_days"], fits["result_date"], fits["fits_deadline"]), (1, "2026-01-23", True))
        self.assertFalse(misses["fits_deadline"])
        self.assertEqual(_test_timing(terms, None), {})
        self.assertNotIn("fits_deadline", _test_timing(None, "2026-01-23"))

    def test_case_221_and_case_500_do_not_invent_unapproved_test_arms(self) -> None:
        for case_id in ("case_221", "case_500"):
            with self.subTest(case_id=case_id):
                request = next(row for row in self.store.requests if row["case_id"] == case_id)
                row, _ = plan_case(self.store, request)
                self.assertEqual(json.loads(row["comparisons_json"]), [])


if __name__ == "__main__":
    unittest.main()
