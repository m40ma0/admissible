"""Paths and runtime defaults for the Admissible challenge."""

from __future__ import annotations

import os
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parent
REPO_ROOT = CODE_DIR.parent
DATASET_DIR = Path(os.environ.get("DATASET_DIR") or REPO_ROOT / "dataset").expanduser()
OUTPUT_PATH = REPO_ROOT / "output.csv"
RUNS_DIR = CODE_DIR / "runs"

CLAUDE_SESSION_TIMEOUT_SECONDS = 180
MCP_STARTUP_TIMEOUT_MS = 90_000

OUTPUT_HEADER = [
    "case_id",
    "allocations_json",
    "unallocated_budget_usd",
    "decision_metrics_json",
    "creative_recommendations_json",
    "comparisons_json",
    "evidence_refs_json",
    "rationale",
]
