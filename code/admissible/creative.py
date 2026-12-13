"""Collect creative facts for later model-authored recommendations."""

from __future__ import annotations

import json
from typing import Any

from .casespec import CaseSpec
from .data import DataStore
from .metrics import Candidate


def _id_key(value: Any) -> tuple[str, int]:
    text = str(value)
    suffix = "".join(char for char in text if char.isdigit())
    return text.rstrip("0123456789"), int(suffix or -1)


def _format_ms(value: int) -> str:
    seconds = value / 1000
    minutes = int(seconds // 60)
    within_minute = seconds - minutes * 60
    if abs(within_minute - round(within_minute)) < 1e-8:
        return f"{minutes:02d}:{int(round(within_minute)):02d}"
    return f"{minutes:02d}:{within_minute:04.1f}".rstrip("0").rstrip(".")


def _visible_segments(store: DataStore, candidate: Candidate, request: dict[str, str]) -> list[dict[str, Any]]:
    segments = [
        row
        for delivery_id in candidate.delivery_ids
        for row in store.index("segments_by_delivery", delivery_id)
        if not row.get("reported_on") or str(row["reported_on"])[:10] <= request["as_of"][:10]
    ]
    return sorted(segments, key=lambda row: (_id_key(row.get("segment_start_ms")), _id_key(row.get("segment_report_id"))))


def recommend_creatives(
    store: DataStore,
    request: dict[str, str],
    case_spec: CaseSpec,
    candidates: list[Candidate],
    allocations: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, str]]]:
    """Return source facts only; no case-specific edit language is generated."""
    if case_spec.wants_creative == "none":
        return [], []

    selected: Candidate | None = None
    if allocations:
        pair = (str(allocations[0]["ad_variant_id"]), str(allocations[0]["scope"]["scope_id"]))
        selected = next((candidate for candidate in candidates if (candidate.ad_id, candidate.scope_id) == pair), None)
    if selected is None:
        selected = next(iter(candidates), None)
    if selected is None:
        return [], []

    ad = store.row("ads", selected.ad_id) or {}
    segments = _visible_segments(store, selected, request)
    segment_facts = [
        {
            "segment_report_id": row.get("segment_report_id"),
            "delivery_id": row.get("delivery_id"),
            "segment_start_ms": row.get("segment_start_ms"),
            "segment_end_ms": row.get("segment_end_ms"),
            "playbacks_at_start": row.get("playbacks_at_start"),
            "playbacks_at_end": row.get("playbacks_at_end"),
            "cta_clicks": row.get("cta_clicks"),
        }
        for row in segments
    ]

    reference: str | None = ad.get("ad_copy") or ad.get("media_path") or None
    source_id = selected.ad_id
    if segments and case_spec.wants_creative == "inspect_video":
        first = segments[0]
        reference = f"{_format_ms(int(first['segment_start_ms']))}–{_format_ms(int(first['segment_end_ms']))}"
        source_id = str(first["segment_report_id"])

    facts = {
        "ad_copy": ad.get("ad_copy"),
        "cta": ad.get("cta"),
        "media_path": ad.get("media_path"),
        "segments": segment_facts,
    }
    recommendation = {
        "ad_variant_id": selected.ad_id,
        "element": case_spec.wants_creative,
        "proposed_change": None,
        "reference": reference,
        "reason": None,
        "source_id": source_id,
        "evidence": facts,
    }

    extra_refs = [{"source_id": selected.ad_id, "detail": str(ad.get("ad_copy") or ad.get("media_path") or "")}]
    extra_refs.extend(
        {
            "source_id": str(row["segment_report_id"]),
            "detail": json.dumps(fact, ensure_ascii=False, separators=(",", ":")),
        }
        for row, fact in zip(segments, segment_facts)
    )
    return [recommendation], extra_refs
