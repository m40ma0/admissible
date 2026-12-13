"""Deterministic CaseSpec compiler for the no-LLM fallback path."""

from __future__ import annotations

import re
from calendar import month_name
from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class CaseSpec:
    markets_mentioned: list[str] = field(default_factory=list)
    choice_mode: str = "divisible"
    max_alternatives: int | None = None
    min_confirmed_outcomes: int | None = None
    custom_secondary: dict[str, Any] | None = None
    projection_rule: str | None = None
    projection_rounding_rule: str | None = None
    reference_delivery_id: str | None = None
    conditional_notes: list[str] = field(default_factory=list)
    claim: dict[str, Any] | None = None
    wants_order_of_booking: bool = False
    wants_breakdown_explanation: bool = False
    wants_ab_analysis: bool = False
    wants_test_proposal: bool = False
    test_prices_given: bool = False
    test_result_needed_by: str | None = None
    wants_creative: str = "none"
    wants_peer_benchmark: bool = False


def compile_case(request: dict[str, str], regions: list[str]) -> CaseSpec:
    """Compile only facts recoverable from the request; do not read sample answers."""
    question = request.get("question", "")
    lower = question.lower()
    mentioned = sorted((region for region in set(regions) if region and region.lower() in lower), key=str.lower)
    mode = "divisible"
    if any(term in lower for term in ("indivisible", "no partial booking", "full block")):
        mode = "indivisible_block"
    elif any(term in lower for term in ("full-budget alternative", "choose one budget", "either region", "one of the alternatives")):
        mode = "full_budget_alternatives"
    minimum_match = re.search(r"(?:at least|minimum of)\s+(\d+)\s+confirmed", lower)
    delivery = re.search(r"\b(delivery_\d+)\b", question)
    needed_by = _test_result_date(request, question)
    price_match = re.search(r"\$\s*\d+(?:\.\d+)?\s+(?:of media )?(?:for each arm|per arm)", lower)
    sentences = [part.strip() for part in re.split(r"(?<=[.!?])\s+", question) if part.strip()]
    conditional_notes = [
        sentence for sentence in sentences
        if re.search(r"\b(?:only if|unless|provided that|except when|conditional on)\b", sentence, re.I)
    ]
    formula_sentence = next((
        sentence for sentence in sentences
        if re.search(r"\b(?:divide|calculate|compute|formula|rate is|percentage is|per eligible)\b", sentence, re.I)
        and re.search(r"\b(?:rate|percent|percentage|divide|denominator|numerator)\b", sentence, re.I)
    ), None)
    projection_sentence = next((
        sentence for sentence in sentences
        if re.search(r"\bproject\s+whole\s+qualifying\s+outcomes\s+by\s+multiplying\b", sentence, re.I)
    ), None)
    projection_rounding_sentence = next((
        sentence for sentence in sentences
        if re.search(r"\bround\s+the\s+projected\s+count\s+down\s+to\s+a\s+whole\s+outcome\b", sentence, re.I)
    ), None)
    claim_patterns = (
        ("account_team_credit", r"account team.{0,100}(?:credit|credits|attribute|attributes|claim|claims)"),
        ("performance_deck_credit", r"performance deck.{0,100}(?:credit|credits|attribute|attributes|claim|claims)"),
        ("past_report_looks_stronger", r"past (?:campaign )?report.{0,80}(?:look|looks|stronger|better)"),
        ("dashboard_or_chart_assertion", r"(?:dashboard|chart|deck|report).{0,90}(?:looks? (?:stronger|better)|credits?|claims?|shows?|suggests?)"),
        ("explicit_what_can_we_claim", r"what can (?:we|the team) claim|what is supported by the claim"),
    )
    claim = None
    for kind, pattern in claim_patterns:
        matched = re.search(pattern, question, re.I)
        if matched:
            claim_sentence = next((sentence for sentence in sentences if matched.group(0).lower() in sentence.lower()), question)
            claim = {"kind": kind, "text": claim_sentence}
            break
    creative = "none"
    if any(word in lower for word in ("creative requirement", "footage actually played", "placement requirement")):
        creative = "placement_requirement"
    elif any(word in lower for word in ("video opening", "opening shot", "timestamp", "video segment")):
        creative = "inspect_video"
    elif any(word in lower for word in ("image", "still", "framing", "cup")):
        creative = "inspect_image"
    elif any(word in lower for word in ("copy", "sentence", "headline", "wording", "message")):
        creative = "inspect_copy"
    if "new creative" in lower or "write a creative brief" in lower:
        creative = "new_creative_brief"
    return CaseSpec(
        markets_mentioned=mentioned,
        choice_mode=mode,
        min_confirmed_outcomes=int(minimum_match.group(1)) if minimum_match else None,
        custom_secondary={"formula_text": formula_sentence} if formula_sentence else None,
        projection_rule=projection_sentence,
        projection_rounding_rule=projection_rounding_sentence,
        reference_delivery_id=delivery.group(1) if delivery else None,
        conditional_notes=conditional_notes,
        claim=claim,
        wants_order_of_booking=any(term in lower for term in ("booking order", "which booking to call first", "order to book")),
        wants_breakdown_explanation=any(term in lower for term in ("breakdown", "which dimension matters", "explain which market")),
        wants_ab_analysis=(
            any(term in lower for term in ("completed comparison", "finished test", "finished comparison", "a/b test", "ab test"))
            or ("completed" in lower and "comparison" in lower)
            or ("finished" in lower and "test" in lower)
            or ("mature workflow results" in lower and "compare" in lower)
        ),
        wants_test_proposal=(
            any(term in lower for term in ("propose a test", "propose a single", "follow-up test", "future test", "controlled test", "test proposal", "specify a test", "testable sentence"))
            or ("propose" in lower and "test" in lower)
            or ("follow-up" in lower and "isolate" in lower)
            or ("experiment" in lower and "test" in lower)
        ),
        test_prices_given=bool(price_match) or bool(re.search(r"\$\s*\d+(?:\.\d+)?[- ]per[- ]arm", lower)),
        test_result_needed_by=needed_by,
        wants_creative=creative,
        wants_peer_benchmark="peer" in lower or "borrow that angle" in lower,
    )


def _test_result_date(request: dict[str, str], question: str) -> str | None:
    """Return a dated test readout only when the question ties a date to test results."""
    year_match = re.match(r"(20\d\d)-", request.get("decision_deadline", "")) or re.match(r"(20\d\d)-", request.get("as_of", ""))
    year = year_match.group(1) if year_match else None
    iso = re.search(
        r"(?:(?:test|experiment|result|readout|settle|report).{0,90}\b(?:by|before)\s*|"
        r"\b(?:by|before)\s*[^.?!]{0,50}(?:test|experiment|result|readout|settle|report).{0,30})"
        r"(20\d\d-\d\d-\d\d)",
        question,
        re.I,
    )
    if iso:
        return iso.group(1)
    month_pattern = "|".join(re.escape(name) for name in month_name[1:])
    date_pattern = rf"(?P<month>{month_pattern})\s+(?P<day>\d{{1,2}})\b"
    by_date = re.search(
        rf"\b(?:test|experiment|result|results|readout|settle|settled|report|reports|both arms)\b.{{0,90}}"
        rf"\b(?:by|before)\s+(?:the\s+)?{date_pattern}",
        question,
        re.I,
    )
    deadline_date = re.search(rf"\b{date_pattern}\s+(?:result|readout)\s+deadline", question, re.I)
    month_day: tuple[str, str] | None = None
    if by_date or deadline_date:
        match = by_date or deadline_date
        month_day = (match.group("month"), match.group("day"))
    elif re.search(r"\bresult\s+by\s+that\s+review\b", question, re.I):
        review = re.search(rf"\breview\s+(?:is\s+)?on\s+{date_pattern}", question, re.I)
        if review:
            month_day = (review.group("month"), review.group("day"))
    if not month_day or not year:
        return None
    month = next((index for index, name in enumerate(month_name) if index and name.lower() == month_day[0].lower()), None)
    if month is None:
        return None
    return f"{year}-{month:02d}-{int(month_day[1]):02d}"


def as_json(case_spec: CaseSpec) -> dict[str, Any]:
    return asdict(case_spec)
