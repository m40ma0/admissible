"""Compact JSONL execution traces for the deterministic offline tool loop."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


class TraceWriter:
    def __init__(self, case_id: str, as_of: str, path: Path) -> None:
        self.case_id = case_id
        self.as_of = as_of
        self.path = path
        self.events: list[dict[str, Any]] = []

    def add(self, step: int, event_type: str, *, tool: str | None = None, args: Any = None, result: Any = None, records_read: list[str] | None = None, fallback: bool = False) -> None:
        rendered = json.dumps(result, ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=str) if result is not None else ""
        self.events.append({
            "ts": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "step": step,
            "type": event_type,
            "model": "offline-deterministic",
            "tokens": {"input": 0, "output": 0, "cache_read": 0, "cache_write": 0},
            "tool": tool,
            "args": args,
            "result_digest": {"sha256": hashlib.sha256(rendered.encode("utf-8")).hexdigest(), "summary": rendered[:180]},
            "as_of": self.as_of,
            "records_read": sorted(set(records_read or [])),
            "fallback": fallback,
        })

    def write(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("w", encoding="utf-8", newline="\n") as handle:
            for event in self.events:
                handle.write(json.dumps(event, ensure_ascii=False, separators=(",", ":")) + "\n")
