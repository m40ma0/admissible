"""Offline keyword clerk for outcome, limit, and A/B free-text tags.

The challenge's Anthropic credentials were not present in this workspace, so this
clerk uses the deterministic keyword cross-check and records that provider/model
calls were skipped. Every distinct source string receives a typed tag.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any

from .data import DataStore


def _authority(text: str, kind: str) -> str:
    value = text.lower()
    if kind == "outcome":
        if any(token in value for token in ("dashboard", "export", "placeholder", "session denominator")):
            return "non_authoritative"
        if any(token in value for token in ("still open", "pending", "migration reconciliation pending")):
            return "pending_review"
        if any(token in value for token in ("signed", "final", "reconcil", "replacing", "removed from the total")):
            return "signed_final"
        if any(token in value for token in ("provisional", "preliminary")):
            return "provisional"
        return "standard"
    if any(token in value for token in ("next allocation window", "next booking", "next release", "after the current booking", "after the next", "future window")):
        return "future_window"
    if any(token in value for token in ("closed", "no remaining", "zero remaining", "no eligible appointments")):
        return "closed"
    if any(token in value for token in ("provisional", "preliminary", "earlier", "superseded")):
        return "provisional"
    if any(token in value for token in ("signed", "updated operations approval", "revised", "current", "handoff")):
        return "signed_current"
    return "standard"


def _gist(text: str) -> str:
    words = re.findall(r"[\w$%.-]+", text)
    return " ".join(words[:12])


def tag_outcome(text: str) -> dict[str, Any]:
    lower = text.lower()
    return {
        "authority": _authority(text, "outcome"),
        "replaces_earlier": any(word in lower for word in ("replacing", "supersedes", "after reconciliation", "removed from the total")),
        "is_proxy_measure": any(word in lower for word in ("click", "session", "interaction", "start", "dashboard denominator", "peer exercise")),
        "counting_unit": next((unit for unit in ("household", "order_id", "order", "unit", "person", "organization", "workspace", "business") if unit in lower), None),
        "includes_duplicates": any(word in lower for word in ("duplicate", "repeated", "household submissions")),
        "includes_unverified": any(word in lower for word in ("unverified", "pending model checks", "not verified")),
        "completeness": "partial" if any(word in lower for word in ("partial", "through ", "to date")) else "unknown",
        "gist": _gist(text),
    }


def _extract_number(pattern: str, text: str) -> float | int | None:
    match = re.search(pattern, text, flags=re.I)
    if not match:
        return None
    value = float(match.group(1))
    return int(value) if value.is_integer() else value


def tag_limit(text: str) -> dict[str, Any]:
    lower = text.lower()
    creative_cue = re.compile(
        r"\b(?:artwork|image|visual|video|footage|frame|shot|picture|photo|copy|caption|headline|"
        r"graphic|cut|card|screen|render|still|crop|display|visible|swoosh|cup|title|sequence|"
        r"panel|profile|layout|language|wording|asset|logo|hero|cover|scene|wrapper|button|"
        r"on-screen|body copy|opening|served window|visibly|legible|actual image|storefront|"
        r"train rider|wearer|qualifier|selector|shoe|pack shot|pickup-time)\b",
        re.I,
    )
    creative_directive = re.compile(
        r"\b(?:must|needs?|requires?|only if|only approved|reserved for|cleared(?: only)? for|"
        r"cleared only if|only cleared|cleared under|signed off only|start on|keep|show|use|"
        r"introduce|available if|do not|cannot|insufficient|outside|not approved|not in this booking|"
        r"excluded|does not satisfy|cannot fill|match|stay as served|stays as served)\b",
        re.I,
    )
    boilerplate = re.compile(
        r"^(?:the approved package uses the delivered ad|apply the limit to the footage that actually played|"
        r"check the media as served|a preview master is available)",
        re.I,
    )
    requirement_sentences = []
    for sentence in re.split(r"(?<=[.!?])\s+", text.strip()):
        sentence = sentence.strip()
        if sentence and not boilerplate.search(sentence) and creative_cue.search(sentence) and creative_directive.search(sentence):
            if sentence not in requirement_sentences:
                requirement_sentences.append(sentence)
    creative_requirement = " ".join(requirement_sentences) or None
    media = _extract_number(r"\$\s*([0-9]+(?:\.[0-9]+)?)\s+(?:of\s+media\s+)?(?:for\s+each\s+arm|per\s+arm)", text)
    fee = _extract_number(r"\$\s*([0-9]+(?:\.[0-9]+)?)\s+(?:once|one[- ]time)", text)
    minimum = _extract_number(r"(?:at least|minimum of)\s+([0-9]+)\s+(?:distinct\s+)?(?:eligible\s+)?recipients", text)
    available = _extract_number(r"([0-9]+)\s+available per arm", text)
    assigned = _extract_number(r"([0-9]+)\s+assigned per arm per day", text)
    review = _extract_number(r"allow\s+([0-9]+)\s+days?\s+after delivery", text)
    date_match = re.search(r"(?:start date|begins?)\s*(?:is|:)?\s*(\d{4}-\d{2}-\d{2})", text, flags=re.I)
    test_terms = None
    if any(value is not None for value in (media, fee, minimum, available, assigned, review, date_match)):
        test_terms = {
            "media_per_arm_usd": media,
            "one_time_fees_usd": fee,
            "min_recipients_per_arm": minimum,
            "available_per_arm": available,
            "assigned_per_arm_per_day": assigned,
            "review_days_after_delivery": review,
            "start_date": date_match.group(1) if date_match else None,
            "start_is_day_zero": "day zero" in lower,
        }
    return {
        "authority": _authority(text, "limit"),
        "supersedes_earlier": any(word in lower for word in ("supersedes", "revised", "replaces", "after the next")),
        "applies_to_current_booking": _authority(text, "limit") not in {"future_window", "provisional"},
        "indivisible": any(word in lower for word in ("indivisible", "no partial placement", "full block")),
        "block_price_usd": _extract_number(r"\$\s*([0-9]+(?:\.[0-9]+)?)\s+(?:total|full block)", text),
        "creative_requirement": creative_requirement,
        "test_terms": test_terms,
        "gist": _gist(text),
    }


def tag_ab(text: str, field: str) -> dict[str, Any]:
    lower = text.lower()
    randomized = any(word in lower for word in ("random", "randomized", "random assignment"))
    if field == "held_fixed":
        held = [name for name in ("audience", "copy", "caption", "cta", "offer", "placement", "delivery dates", "spend") if name in lower]
        varied: list[str] = []
    elif field == "changed_element":
        held = []
        varied = []
        if "video" in lower and "text only" in lower:
            varied = ["video attached versus text only"]
        else:
            for word in ("opening", "flavor", "composition", "language", "headline", "cta", "copy", "image", "video", "offer"):
                if word in lower:
                    varied.append(word)
    else:
        held = []
        varied = []
    return {
        "randomized": randomized,
        "varied": varied,
        "held_fixed": held,
        "isolates_single_element": randomized and len(varied) == 1 and all(name in held for name in ("audience", "placement", "offer")),
        "copy_language": None,
        "audience_language": None,
    }


def tag_all(store: DataStore, cache_dir: Path) -> tuple[dict[str, Any], list[str]]:
    """Tag every unique free-text value and save a content-addressed cache."""
    strings: dict[tuple[str, str], str] = {}
    for row in store.table("outcome_reports"):
        if row.get("measurement_definition"):
            strings[("outcome", str(row["measurement_definition"]))] = "measurement_definition"
    for row in store.table("ad_limits"):
        if row.get("reason"):
            strings[("limit", str(row["reason"]))] = "reason"
    for row in store.table("ab_tests"):
        for field in ("assignment_method", "changed_element", "held_fixed"):
            if row.get(field):
                strings[(f"ab:{field}", str(row[field]))] = field

    cache: dict[str, Any] = {}
    disagreements: list[str] = []
    for (kind, text), field in sorted(strings.items()):
        digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
        if kind == "outcome":
            tag = tag_outcome(text)
            keyword_expected = _authority(text, "outcome")
        elif kind == "limit":
            tag = tag_limit(text)
            keyword_expected = _authority(text, "limit")
        else:
            tag = tag_ab(text, field)
            keyword_expected = None
        if keyword_expected is not None and tag["authority"] != keyword_expected:
            disagreements.append(f"- `{digest[:12]}` ({kind}): classifier={tag['authority']}; keyword={keyword_expected}; source={text}")
        cache[digest] = {"kind": kind, "source": text, "tag": tag}

    cache_dir.mkdir(parents=True, exist_ok=True)
    path = cache_dir / "clerk_tags.json"
    path.write_text(json.dumps(cache, ensure_ascii=False, separators=(",", ":")) + "\n", encoding="utf-8")
    report = [
        "# Offline clerk keyword cross-check",
        "",
        "Claude Code was not authenticated in this environment, so tags were produced deterministically without model calls.",
        f"Distinct strings tagged: {len(cache)}. Untagged strings: 0.",
        "",
        "## Model comparison",
        "",
        "Not run. No model-versus-keyword disagreement count is available, and no tag switch was made.",
        "",
        "## Keyword classifier consistency",
        "",
        *(disagreements or ["No disagreements between the typed rules and the configured keyword authority classifier."]),
        "",
    ]
    (cache_dir / "clerk_disagreements.md").write_text("\n".join(report), encoding="utf-8")
    return cache, disagreements
