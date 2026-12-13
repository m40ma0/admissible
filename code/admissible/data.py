"""Read-only challenge data loading and indexed access."""

from __future__ import annotations

import csv
import re
import sqlite3
from collections import defaultdict
from pathlib import Path
from typing import Any

from config import DATASET_DIR
from .db import connect_readonly


DATABASE_TABLES = {
    "case_scopes": "case_scopes",
    "delivery_report": "delivery_report",
    "ads": "ads",
    "outcome_reports": "outcome_reports",
    "secondary_reports": "secondary_reports",
    "ad_limits": "ad_limits",
    "ab_tests": "ab_tests",
    "video_segment_metrics": "video_segment_metrics",
}


def _read_table(path: Path, table: str) -> list[dict[str, Any]]:
    connection = connect_readonly(path)
    try:
        return [dict(row) for row in connection.execute(f'SELECT * FROM "{table}" ORDER BY rowid')]
    finally:
        connection.close()


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


class DataStore:
    """Load challenge tables once and index common joins by their IDs."""

    def __init__(self, dataset_dir: Path = DATASET_DIR) -> None:
        self.dataset_dir = Path(dataset_dir)
        self.tables: dict[str, list[dict[str, Any]]] = {}
        for database, table in DATABASE_TABLES.items():
            self.tables[table] = _read_table(self.dataset_dir / f"{database}.sqlite", table)
        self.requests = _read_csv(self.dataset_dir / "marketing_requests.csv")
        self.samples = _read_csv(self.dataset_dir / "sample_marketing_requests.csv")
        self.sample_outputs = _read_csv(self.dataset_dir / "sample_output.csv")
        self.by_id: dict[str, dict[str, dict[str, Any]]] = {}
        self.by_foreign_key: dict[str, dict[str, list[dict[str, Any]]]] = {}
        self.by_id["ads"] = {str(row["ad_id"]): row for row in self.tables["ads"]}
        for table, id_column in (
            ("case_scopes", "scope_id"),
            ("delivery_report", "delivery_id"),
            ("outcome_reports", "report_id"),
            ("secondary_reports", "report_id"),
            ("ad_limits", "limit_id"),
            ("ab_tests", "arm_id"),
            ("video_segment_metrics", "segment_report_id"),
        ):
            self.by_id[table] = {str(row[id_column]): row for row in self.tables[table]}
        self.by_foreign_key = {
            "scopes_by_case": self._index(self.tables["case_scopes"], "case_id"),
            "deliveries_by_scope": self._index(self.tables["delivery_report"], "scope_id"),
            "outcomes_by_delivery": self._index(self.tables["outcome_reports"], "delivery_id"),
            "secondary_by_delivery": self._index(self.tables["secondary_reports"], "delivery_id"),
            "limits_by_scope": self._index(self.tables["ad_limits"], "scope_id"),
            "arms_by_delivery": self._index(self.tables["ab_tests"], "delivery_id"),
            "segments_by_delivery": self._index(self.tables["video_segment_metrics"], "delivery_id"),
        }
        self.briefs = self._load_briefs()

    @staticmethod
    def _index(rows: list[dict[str, Any]], field: str) -> dict[str, list[dict[str, Any]]]:
        result: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for row in rows:
            result[str(row.get(field))].append(row)
        return dict(result)

    def _load_briefs(self) -> dict[str, str]:
        briefs: dict[str, str] = {}
        for path in sorted((self.dataset_dir / "campaign_briefs").glob("*.md")):
            body = path.read_text(encoding="utf-8")
            match = re.search(r"Campaign ID\s*`([^`]+)`", body)
            if match:
                briefs[match.group(1)] = body
        return briefs

    def table(self, name: str) -> list[dict[str, Any]]:
        return self.tables[name]

    def index(self, name: str, key: str) -> list[dict[str, Any]]:
        return self.by_foreign_key.get(name, {}).get(str(key), [])

    def row(self, table: str, record_id: str) -> dict[str, Any] | None:
        return self.by_id.get(table, {}).get(str(record_id))
