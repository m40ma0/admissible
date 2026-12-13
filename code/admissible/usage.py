"""Per-response token and API-equivalent cost report for Claude subscription runs."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any


def read_usage(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            item = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(item, dict):
            rows.append(item)
    return rows


def write_usage_report(path: Path, run_id: str, request_count: int, provider_calls: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    if provider_calls is None:
        provider_calls = read_usage(path.with_name("usage.jsonl"))
    calls = provider_calls
    totals = {
        "calls": len(calls),
        "successful_calls": sum(item.get("status") == "success" for item in calls),
        "failed_calls": sum(item.get("status") != "success" for item in calls),
        "input_tokens": sum(int(item.get("input_tokens", 0)) for item in calls),
        "output_tokens": sum(int(item.get("output_tokens", 0)) for item in calls),
        "cache_read_tokens": sum(int(item.get("cache_read_tokens", 0)) for item in calls),
        "cache_write_tokens": sum(int(item.get("cache_write_tokens", 0)) for item in calls),
        "estimated_cost_usd": sum(float(item.get("estimated_cost_usd", 0)) for item in calls),
    }
    totals["total_tokens"] = totals["input_tokens"] + totals["output_tokens"]
    averages = {key: value / request_count if request_count else 0 for key, value in {
        "tokens": totals["total_tokens"], "input_tokens": totals["input_tokens"], "output_tokens": totals["output_tokens"], "estimated_cost_usd": totals["estimated_cost_usd"]
    }.items()}
    models: dict[tuple[str, str], dict[str, Any]] = defaultdict(lambda: {"calls": 0, "successful_calls": 0, "failed_calls": 0, "input_tokens": 0, "output_tokens": 0, "cache_read_tokens": 0, "cache_write_tokens": 0, "estimated_cost_usd": 0.0})
    for call in calls:
        slot = models[(str(call.get("provider", "unknown")), str(call.get("model", "unknown")))]
        for key in slot:
            if key == "calls":
                slot[key] += 1
            elif key == "successful_calls":
                slot[key] += int(call.get("status") == "success")
            elif key == "failed_calls":
                slot[key] += int(call.get("status") != "success")
            else:
                slot[key] += float(call.get(key, 0) or 0)
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Token Usage and Cost Report",
        "",
        f"Run: `{run_id}` ({request_count} requests)",
        "",
        "Claude Code calls use the signed-in Claude subscription. Dollar amounts are API-equivalent estimates from public token rates; they are not per-call subscription invoices.",
        "",
        "| Provider | Model | Calls | Successful | Failed | Input tokens | Output tokens | Cache read | Cache write | API-equivalent estimate |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    if models:
        for (provider, model), item in sorted(models.items()):
            lines.append(f"| {provider} | {model} | {item['calls']} | {item['successful_calls']} | {item['failed_calls']} | {int(item['input_tokens'])} | {int(item['output_tokens'])} | {int(item['cache_read_tokens'])} | {int(item['cache_write_tokens'])} | ${item['estimated_cost_usd']:.4f} |")
    else:
        lines.append("| None | None | 0 | 0 | 0 | 0 | 0 | 0 | 0 | $0.0000 |")
    lines.extend([
        "",
        f"- Total tokens: {totals['total_tokens']} (input {totals['input_tokens']}, output {totals['output_tokens']})",
        f"- Average per request: {averages['tokens']:.1f} tokens (input {averages['input_tokens']:.1f}, output {averages['output_tokens']:.1f})",
        f"- API-equivalent estimated total: ${totals['estimated_cost_usd']:.4f}; per request: ${averages['estimated_cost_usd']:.5f}",
        f"- Call results: {totals['successful_calls']} successful, {totals['failed_calls']} failed.",
        "- Keyword tags remain active; the independent model comparison is summarized in `code/evaluation/clerk_disagreements.md`.",
        "",
    ])
    path.write_text("\n".join(lines), encoding="utf-8")
    return {"run_id": run_id, "request_count": request_count, **totals, "average_tokens_per_request": averages["tokens"], "average_cost_per_request_usd": averages["estimated_cost_usd"], "models": {f"{provider}:{model}": value for (provider, model), value in models.items()}}
