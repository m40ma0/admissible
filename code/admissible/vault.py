"""Point-in-time, read-logged access to challenge records."""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any

from .db import connect_readonly
from .models import ReadLog


class Vault:
    """Expose only rows visible by as_of and record every returned ID."""

    def __init__(self, case_id: str, as_of: str) -> None:
        self.case_id = case_id
        self.as_of = as_of
        self.read_log = ReadLog(case_id, as_of)

    def fetch_visible(
        self,
        database: Path,
        table: str,
        *,
        where: str = "1=1",
        parameters: tuple[Any, ...] = (),
        id_column: str,
        reported_column: str = "reported_on",
    ) -> list[dict[str, Any]]:
        """Fetch visible rows from a known local table and retain their IDs."""
        # Table/column identifiers are supplied only by repository code, never by an LLM.
        connection = connect_readonly(database)
        try:
            query = (
                f'SELECT * FROM "{table}" WHERE ({where}) '
                f'AND ("{reported_column}" IS NULL OR "{reported_column}" <= ?) '
                f'ORDER BY "{id_column}"'
            )
            rows = [dict(row) for row in connection.execute(query, (*parameters, self.as_of))]
        finally:
            connection.close()
        for row in rows:
            self.read_log.record(row.get(id_column))
        return rows
