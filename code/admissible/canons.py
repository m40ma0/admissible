"""Keyword evidence canons used by the offline deterministic core."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from .clerk import tag_limit, tag_outcome


@dataclass(frozen=True)
class Ruling:
    record_id: str
    verdict: str
    canon: str
    reason: str


def visible(record: dict[str, Any], as_of: str, field: str = "reported_on") -> bool:
    """No ex post facto: dated evidence after as_of is invisible (case_01, case_02)."""
    date = record.get(field)
    return date is None or str(date)[:10] <= as_of[:10]


def _number(record_id: str) -> int:
    match = re.search(r"(\d+)$", str(record_id))
    return int(match.group(1)) if match else -1


def outcome_authority(definition: str | None) -> tuple[int, str, str]:
    """Authority beats recency; dashboard exports never control (case_636/637, delivery_1061)."""
    tag = tag_outcome(definition or "")
    authority = tag["authority"]
    if authority == "non_authoritative":
        return 0, "excluded", "non_authoritative snapshot"
    if authority == "pending_review":
        return 1, "pending", "review remains open"
    if authority == "signed_final":
        return 3, "controls", "signed or final outcome definition"
    return 2, "controls", f"{authority} outcome definition"


def choose_outcome(rows: list[dict[str, Any]], event: str, as_of: str) -> tuple[dict[str, Any] | None, list[Ruling], str]:
    """Apply event/stage, cutoff, authority, then recency to outcome snapshots."""
    eligible = [
        row for row in rows
        if row.get("event") == event and row.get("stage") == "outcome" and visible(row, as_of)
    ]
    rulings: list[Ruling] = []
    ranked: list[tuple[int, dict[str, Any], str, str]] = []
    for row in eligible:
        rank, verdict, reason = outcome_authority(row.get("measurement_definition"))
        record_id = str(row.get("report_id"))
        if rank == 0:
            rulings.append(Ruling(record_id, "excluded", "lex_superior", reason))
        else:
            ranked.append((rank, row, verdict, reason))
    if not ranked:
        return None, rulings, "unavailable"
    highest = max(item[0] for item in ranked)
    # A visible final/signed row resolves an earlier pending review. Without one,
    # a pending review blocks a plain cumulative snapshot even when it arrived earlier.
    pending_rows = [item for item in ranked if item[2] == "pending"]
    if highest < 3 and pending_rows:
        pending = pending_rows
        selected = max(pending, key=lambda item: (str(item[1].get("reported_on") or ""), _number(item[1].get("report_id"))))
        rulings.append(Ruling(str(selected[1]["report_id"]), "pending", "pending_is_not_evidence", selected[3]))
        return selected[1], rulings, "pending"
    pool = [item for item in ranked if item[0] == highest]
    selected = max(pool, key=lambda item: (str(item[1].get("reported_on") or ""), _number(item[1].get("report_id"))))
    for rank, row, verdict, reason in ranked:
        if row is not selected[1]:
            rulings.append(Ruling(str(row["report_id"]), "excluded", "lex_superior" if rank < highest else "lex_posterior", reason))
    value = selected[1].get("count")
    if value is None:
        status = "pending" if selected[1].get("settles_on") else "unavailable"
        rulings.append(Ruling(str(selected[1]["report_id"]), status, "pending_is_not_evidence", "outcome count is NULL"))
        return selected[1], rulings, status
    rulings.append(Ruling(str(selected[1]["report_id"]), "controls", "lex_posterior", selected[3]))
    return selected[1], rulings, "confirmed"


def choose_secondary(rows: list[dict[str, Any]], metric: str, as_of: str) -> tuple[dict[str, Any] | None, str]:
    """Select the latest visible report for the requested secondary metric."""
    matching = [row for row in rows if row.get("metric") == metric and visible(row, as_of)]
    if not matching:
        return None, "unavailable"
    selected = max(matching, key=lambda row: (str(row.get("reported_on") or ""), _number(row.get("report_id"))))
    if selected.get("numerator") is None:
        return selected, "pending" if selected.get("settles_on") else "unavailable"
    if selected.get("settles_on") and str(selected["settles_on"])[:10] > as_of[:10]:
        return selected, "partial_window"
    return selected, "confirmed"


def limit_authority(reason: str | None) -> tuple[int, str]:
    """Signed/current beats provisional; future booking language cannot cap today's plan."""
    authority = tag_limit(reason or "")["authority"]
    ranks = {"future_window": 0, "provisional": 1, "standard": 2, "signed_current": 3, "closed": 4}
    return ranks[authority], authority


def controlling_limit(rows: list[dict[str, Any]], as_of: str) -> tuple[dict[str, Any] | None, list[Ruling]]:
    visible_rows = [row for row in rows if visible(row, as_of) and visible(row, as_of, "effective_on")]
    ranked: list[tuple[int, dict[str, Any], str]] = []
    rulings: list[Ruling] = []
    for row in visible_rows:
        rank, kind = limit_authority(row.get("reason"))
        if rank == 0:
            rulings.append(Ruling(str(row.get("limit_id")), "not_applicable", "lex_specialis", "limit describes a future booking window"))
        else:
            ranked.append((rank, row, kind))
    if not ranked:
        return None, rulings
    rank = max(item[0] for item in ranked)
    peers = [item for item in ranked if item[0] == rank]
    selected = max(peers, key=lambda item: (str(item[1].get("effective_on") or ""), str(item[1].get("reported_on") or ""), _number(item[1].get("limit_id"))))
    for other_rank, row, _ in ranked:
        if row is not selected[1]:
            rulings.append(Ruling(str(row.get("limit_id")), "excluded", "lex_superior" if other_rank < rank else "lex_posterior", "superseded placement limit"))
    rulings.append(Ruling(str(selected[1].get("limit_id")), "controls", "lex_posterior", selected[2]))
    return selected[1], rulings
