"""Read-only SQLite helpers; all evidence queries go through Vault."""

from __future__ import annotations

import sqlite3
from pathlib import Path
from urllib.parse import quote


def connect_readonly(path: Path) -> sqlite3.Connection:
    """Open a challenge database without allowing writes."""
    resolved = Path(path).expanduser().resolve()
    uri = f"file:{quote(str(resolved))}?mode=ro"
    connection = sqlite3.connect(uri, uri=True)
    connection.row_factory = sqlite3.Row
    return connection
