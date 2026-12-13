"""Small typed records used by the initial offline scaffold."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class Request:
    case_id: str
    campaign_id: str
    question: str
    as_of: str
    budget_usd: float
    fields: dict[str, str] = field(default_factory=dict)


@dataclass
class ReadLog:
    case_id: str
    as_of: str
    records_read: list[str] = field(default_factory=list)

    def record(self, record_id: Any) -> None:
        if record_id is not None:
            value = str(record_id)
            if value not in self.records_read:
                self.records_read.append(value)
