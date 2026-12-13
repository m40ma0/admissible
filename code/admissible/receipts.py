"""Auditable metric receipts and an independent SQLite recomputation path."""

from __future__ import annotations

import sqlite3
from decimal import Decimal
from pathlib import Path
from typing import Any

from config import DATASET_DIR
from .metrics import Candidate


def _operand(table: str, record_id: str, column: str, value: Any) -> dict[str, Any]:
    return {"table": table, "record_id": record_id, "column": column, "value": value}


def build_case_receipts(request: dict[str, str], candidates: list[Candidate]) -> list[dict[str, Any]]:
    receipts = []
    for candidate in candidates:
        spend_ops = []
        for delivery_id in candidate.delivery_ids:
            # Candidate metrics retain the delivery rows through the stable IDs;
            # the value is refreshed by the independent checker from SQLite.
            spend_ops.append(_operand("delivery_report", delivery_id, "spend_usd", None))
        count_ops = [_operand("outcome_reports", str(row["report_id"]), "count", row.get("count")) for row in candidate.outcome_rows]
        sec_num_ops = [_operand("secondary_reports", str(row["report_id"]), "numerator", row.get("numerator")) for row in candidate.secondary_rows]
        sec_den_ops = [_operand("secondary_reports", str(row["report_id"]), "denominator", row.get("denominator")) for row in candidate.secondary_rows]
        key = f"{candidate.ad_id}@{candidate.scope_id}"
        receipts.append({
            "receipt_id": f"{request['case_id']}:{key}:spend",
            "metric": "spend_usd",
            "formula": "sum",
            "operands": spend_ops,
            "result": candidate.spend_usd,
            "rounding": None,
        })
        receipts.append({
            "receipt_id": f"{request['case_id']}:{key}:outcomes",
            "metric": "qualifying_outcomes",
            "formula": "sum",
            "operands": count_ops,
            "result": candidate.qualifying_outcomes if candidate.primary.get("status") == "confirmed" else None,
            "rounding": None,
        })
        if candidate.primary.get("name") == "cost_per_outcome":
            receipts.append({
                "receipt_id": f"{request['case_id']}:{key}:primary",
                "metric": "cost_per_outcome",
                "formula": "round(sum(spend_usd)/sum(count),2)",
                "operands": spend_ops + count_ops,
                "result": candidate.primary.get("value"),
                "rounding": "python_round_2",
            })
        elif candidate.primary.get("name") == "net_value":
            receipts.append({
                "receipt_id": f"{request['case_id']}:{key}:primary",
                "metric": "net_value",
                "formula": "round(sum(count)*(outcome_value-incentive_cost)-sum(spend_usd),2)",
                "operands": spend_ops + count_ops,
                "outcome_value_usd": request.get("outcome_value_usd"),
                "incentive_cost_usd": request.get("incentive_cost_usd"),
                "result": candidate.primary.get("value"),
                "rounding": "python_round_2",
            })
        if sec_num_ops and sec_den_ops:
            receipts.append({
                "receipt_id": f"{request['case_id']}:{key}:secondary",
                "metric": candidate.secondary.get("name"),
                "formula": "round(sum(numerator)/sum(denominator)*100,2)",
                "operands": sec_num_ops + sec_den_ops,
                "result": candidate.secondary.get("value"),
                "rounding": "python_round_2",
            })
    return receipts


def _fetch(database: str, table: str, record_id: str, column: str, dataset_dir: Path) -> Any:
    allowed = {
        "delivery_report": ("delivery_report", "delivery_id"),
        "outcome_reports": ("outcome_reports", "report_id"),
        "secondary_reports": ("secondary_reports", "report_id"),
    }
    if table not in allowed:
        raise ValueError(f"Unsupported receipt table: {table}")
    database_name, id_column = allowed[table]
    path = (dataset_dir / f"{database_name}.sqlite").resolve()
    connection = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    try:
        row = connection.execute(f'SELECT "{column}" FROM "{table}" WHERE "{id_column}"=?', (record_id,)).fetchone()
        if not row:
            raise KeyError(record_id)
        return row[0]
    finally:
        connection.close()


def check_receipt(receipt: dict[str, Any], dataset_dir: Path = DATASET_DIR) -> bool:
    """Re-fetch operand values with plain SQL and recompute without ledger objects."""
    operands = receipt.get("operands", [])
    values = []
    for operand in operands:
        actual = _fetch("", operand["table"], str(operand["record_id"]), str(operand["column"]), dataset_dir)
        if actual != operand.get("value") and not (operand.get("value") is None and actual is not None):
            # Spend operands are populated by the ledger-independent SQL path below.
            if operand.get("value") is not None:
                return False
        values.append(actual)
    formula = receipt.get("formula")
    if formula == "sum":
        result = sum(float(value or 0) for value in values)
    elif formula == "round(sum(spend_usd)/sum(count),2)":
        spends = [float(value or 0) for operand, value in zip(operands, values) if operand["table"] == "delivery_report"]
        counts = [float(value or 0) for operand, value in zip(operands, values) if operand["table"] == "outcome_reports"]
        denominator = sum(counts)
        result = round(sum(spends) / denominator, 2) if denominator else None
    elif formula == "round(sum(numerator)/sum(denominator)*100,2)":
        numerators = [float(value or 0) for operand, value in zip(operands, values) if operand["column"] == "numerator"]
        denominators = [float(value or 0) for operand, value in zip(operands, values) if operand["column"] == "denominator"]
        denominator = sum(denominators)
        result = round(sum(numerators) / denominator * 100, 2) if denominator else None
    elif formula == "round(sum(count)*(outcome_value-incentive_cost)-sum(spend_usd),2)":
        spends = [float(value or 0) for operand, value in zip(operands, values) if operand["table"] == "delivery_report"]
        counts = [float(value or 0) for operand, value in zip(operands, values) if operand["table"] == "outcome_reports"]
        outcome_value = float(receipt.get("outcome_value_usd") or 0)
        incentive = float(receipt.get("incentive_cost_usd") or 0)
        result = round(sum(counts) * (outcome_value - incentive) - sum(spends), 2)
    else:
        raise ValueError(f"Unknown receipt formula: {formula}")
    target = receipt.get("result")
    if target is None:
        return all(operand.get("value") is None or Decimal(str(value)) == Decimal(str(operand.get("value"))) for operand, value in zip(operands, values))
    if result is None:
        return False
    return Decimal(str(result)) == Decimal(str(target))
