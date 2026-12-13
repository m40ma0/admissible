"""Claude Code headless provider with subscription token accounting."""

from __future__ import annotations

import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from config import CLAUDE_SESSION_TIMEOUT_SECONDS, MCP_STARTUP_TIMEOUT_MS


MODEL = "claude-sonnet-5-5"
MODEL_PRICES_PER_MILLION = {
    "input_tokens": 2.00,
    "output_tokens": 10.00,
    "cache_write_tokens": 2.50,
    "cache_read_tokens": 0.10,
}
SUBSCRIPTION_BILLING_LABEL = "Claude subscription (API-equivalent cost estimate; no per-call invoice amount)"
_USAGE_LOCK = threading.Lock()


def _clean_temp_parent() -> Path:
    repo_root = Path(__file__).resolve().parents[2]
    candidates = [Path(tempfile.gettempdir()), Path("/tmp"), Path("/var/tmp")]
    for candidate in candidates:
        parent = candidate.expanduser().resolve()
        if parent.is_dir() and os.access(parent, os.W_OK) and parent != repo_root and repo_root not in parent.parents:
            return parent
    raise ProviderUnavailable("Could not find a writable temporary directory outside the repository for Claude sessions")


class ProviderUnavailable(RuntimeError):
    def __init__(self, message: str, *, raw_result: dict[str, Any] | None = None, raw_output: str | None = None) -> None:
        super().__init__(message)
        self.raw_result = raw_result
        self.raw_output = raw_output


@dataclass
class ModelResponse:
    text: str
    data: Any
    usage: dict[str, Any]
    elapsed_ms: int
    num_turns: int | None
    session_id: str | None
    raw: dict[str, Any]


def configured() -> bool:
    return shutil.which("claude") is not None


def _int_from(*values: Any) -> int:
    for value in values:
        try:
            if value is not None:
                return int(value)
        except (TypeError, ValueError):
            continue
    return 0


def _usage(raw: dict[str, Any]) -> dict[str, int]:
    usage = raw.get("usage") if isinstance(raw.get("usage"), dict) else {}
    model_usage = raw.get("modelUsage") if isinstance(raw.get("modelUsage"), dict) else {}
    if model_usage:
        aggregate = {"inputTokens": 0, "outputTokens": 0, "cacheReadInputTokens": 0, "cacheCreationInputTokens": 0}
        for item in model_usage.values():
            if isinstance(item, dict):
                for key in aggregate:
                    aggregate[key] += _int_from(item.get(key))
        model_usage = aggregate
    return {
        "input_tokens": _int_from(usage.get("input_tokens"), model_usage.get("inputTokens")),
        "output_tokens": _int_from(usage.get("output_tokens"), model_usage.get("outputTokens")),
        "cache_read_tokens": _int_from(usage.get("cache_read_input_tokens"), usage.get("cache_read_tokens"), model_usage.get("cacheReadInputTokens")),
        "cache_write_tokens": _int_from(usage.get("cache_creation_input_tokens"), usage.get("cache_write_tokens"), model_usage.get("cacheCreationInputTokens")),
    }


def estimate_cost(usage: dict[str, int]) -> float:
    return round(sum(usage.get(key, 0) * rate for key, rate in MODEL_PRICES_PER_MILLION.items()) / 1_000_000, 8)


def _json_data(text: str) -> Any:
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    start, end = text.find("{"), text.rfind("}")
    if start >= 0 and end > start:
        try:
            return json.loads(text[start : end + 1])
        except json.JSONDecodeError:
            return None
    return None


def _append_usage(path: Path | None, item: dict[str, Any]) -> None:
    if not path:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with _USAGE_LOCK:
        with path.open("a", encoding="utf-8", newline="\n") as handle:
            handle.write(json.dumps(item, ensure_ascii=False, separators=(",", ":")) + "\n")


def _process_log_paths(usage_path: Path | None, request_id: str) -> dict[str, Path] | None:
    if usage_path is None:
        return None
    safe_id = re.sub(r"[^A-Za-z0-9_.-]+", "_", request_id).strip("._") or uuid.uuid4().hex
    log_dir = usage_path.parent / "claude-io"
    log_dir.mkdir(parents=True, exist_ok=True)
    return {
        "stdout": log_dir / f"{safe_id}.json",
        "stderr": log_dir / f"{safe_id}.stderr.txt",
        "command": log_dir / f"{safe_id}.command.txt",
        "cwd": log_dir / f"{safe_id}.cwd.txt",
        "debug": log_dir / f"{safe_id}.debug.log",
    }


def _as_text(value: str | bytes | None) -> str:
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    return value or ""


def _save_process_logs(paths: dict[str, Path] | None, stdout: str | bytes | None, stderr: str | bytes | None) -> None:
    if paths is None:
        return
    paths["stdout"].write_text(_as_text(stdout), encoding="utf-8")
    paths["stderr"].write_text(_as_text(stderr), encoding="utf-8")


def call_model(
    prompt: str,
    *,
    system_prompt: str,
    json_schema: dict[str, Any] | None = None,
    mcp_config: Path | None = None,
    allowed_tools: list[str] | None = None,
    timeout_seconds: int = CLAUDE_SESSION_TIMEOUT_SECONDS,
    usage_path: Path | None = None,
    request_id: str | None = None,
    case_ids: list[str] | None = None,
) -> ModelResponse:
    """Call `claude -p` and record usage billed to the signed-in subscription.

    Claude Code 2.1.312 exposes JSON output, model and tool controls, but its
    `--help` does not expose a max-turns flag. Agent turn limits are therefore
    enforced by the MCP tool-call cap and a three-minute wall timeout. MCP
    startup has a separate 90-second allowance for the local data-backed server.
    """
    executable = shutil.which("claude")
    if not executable:
        raise ProviderUnavailable("Claude Code CLI not found; run with --offline or install Claude Code.")

    request_id = request_id or uuid.uuid4().hex
    log_paths = _process_log_paths(usage_path, request_id)
    command = [
        executable,
        "-p",
        "--output-format",
        "json",
        "--model",
        MODEL,
        "--system-prompt",
        system_prompt,
        "--tools",
        "",
        "--no-session-persistence",
    ]
    if mcp_config:
        command.extend(["--restricted", "--strict-mcp-config", "--mcp-config", str(mcp_config.expanduser().resolve())])
        command.append("--debug=mcp,startup")
        if log_paths:
            command.extend(["--debug-file", str(log_paths["debug"].resolve())])
    if allowed_tools:
        command.append("--allowedTools")
        command.extend(allowed_tools)
    if json_schema:
        command.extend(["--json-schema", json.dumps(json_schema, separators=(",", ":"))])

    if request_id == "provider-preflight":
        print(f"Claude preflight command: {shlex.join(command)}", file=sys.stderr, flush=True)
    if log_paths:
        log_paths["command"].write_text(shlex.join(command) + "\n", encoding="utf-8")

    started = time.monotonic()
    try:
        with tempfile.TemporaryDirectory(prefix="admissible-claude-", dir=_clean_temp_parent()) as clean_cwd:
            if log_paths:
                log_paths["cwd"].write_text(str(Path(clean_cwd).resolve()) + "\n", encoding="utf-8")
            run_env = os.environ.copy()
            if mcp_config:
                try:
                    current_mcp_timeout = int(run_env.get("MCP_TIMEOUT", "0"))
                except ValueError:
                    current_mcp_timeout = 0
                run_env["MCP_TIMEOUT"] = str(max(current_mcp_timeout, MCP_STARTUP_TIMEOUT_MS))
            completed = subprocess.run(
                command,
                input=prompt,
                text=True,
                capture_output=True,
                timeout=timeout_seconds,
                check=False,
                cwd=clean_cwd,
                env=run_env,
            )
    except subprocess.TimeoutExpired as exc:
        _save_process_logs(log_paths, exc.stdout, exc.stderr)
        elapsed = int((time.monotonic() - started) * 1000)
        _append_usage(usage_path, {
            "request_id": request_id, "case_ids": case_ids or [], "provider": "claude_code_subscription",
            "model": MODEL, "status": "timeout", "input_tokens": 0, "output_tokens": 0,
            "cache_read_tokens": 0, "cache_write_tokens": 0, "estimated_cost_usd": 0,
            "elapsed_ms": elapsed, "billing": SUBSCRIPTION_BILLING_LABEL,
        })
        partial_output = _as_text(exc.stdout)
        raise ProviderUnavailable(f"Claude Code timed out after {timeout_seconds}s", raw_output=partial_output) from exc
    except OSError as exc:
        _save_process_logs(log_paths, "", str(exc))
        elapsed = int((time.monotonic() - started) * 1000)
        _append_usage(usage_path, {
            "request_id": request_id, "case_ids": case_ids or [], "provider": "claude_code_subscription",
            "model": MODEL, "status": "error", "input_tokens": 0, "output_tokens": 0,
            "cache_read_tokens": 0, "cache_write_tokens": 0, "estimated_cost_usd": 0,
            "elapsed_ms": elapsed, "error": str(exc), "billing": SUBSCRIPTION_BILLING_LABEL,
        })
        raise ProviderUnavailable(f"Claude Code could not start: {exc}") from exc

    _save_process_logs(log_paths, completed.stdout, completed.stderr)

    elapsed = int((time.monotonic() - started) * 1000)
    if completed.returncode:
        error_raw = _json_data(completed.stdout or "")
        if isinstance(error_raw, dict):
            error_usage = _usage(error_raw)
            message = str(error_raw.get("result") or error_raw.get("subtype") or completed.stderr or "Claude Code returned a nonzero exit status")[-1000:]
            status = "error"
        else:
            error_usage = {"input_tokens": 0, "output_tokens": 0, "cache_read_tokens": 0, "cache_write_tokens": 0}
            message = (completed.stderr or completed.stdout or "Claude Code returned a nonzero exit status")[-1000:]
            status = "error"
        _append_usage(usage_path, {
            "request_id": request_id, "case_ids": case_ids or [], "provider": "claude_code_subscription",
            "model": MODEL, "status": status, **error_usage,
            "estimated_cost_usd": estimate_cost(error_usage), "total_tokens": error_usage["input_tokens"] + error_usage["output_tokens"],
            "elapsed_ms": elapsed, "error": message, "billing": SUBSCRIPTION_BILLING_LABEL,
        })
        raise ProviderUnavailable(message, raw_result=error_raw if isinstance(error_raw, dict) else None, raw_output=completed.stdout)

    try:
        raw = json.loads(completed.stdout)
    except json.JSONDecodeError as exc:
        _append_usage(usage_path, {"request_id": request_id, "case_ids": case_ids or [], "provider": "claude_code_subscription", "model": MODEL, "status": "invalid_json", "input_tokens": 0, "output_tokens": 0, "cache_read_tokens": 0, "cache_write_tokens": 0, "estimated_cost_usd": 0, "elapsed_ms": elapsed, "billing": SUBSCRIPTION_BILLING_LABEL})
        raise ProviderUnavailable("Claude Code did not return --output-format json output", raw_output=completed.stdout) from exc
    if not isinstance(raw, dict):
        raise ProviderUnavailable("Claude Code JSON result was not an object", raw_output=completed.stdout)

    usage = _usage(raw)
    cost = estimate_cost(usage)
    text = str(raw.get("result") or "")
    data = raw.get("structured_output")
    if data is None:
        data = _json_data(text)
    is_error = bool(raw.get("is_error")) or str(raw.get("subtype", "")).startswith("error")
    _append_usage(usage_path, {
        "request_id": request_id,
        "case_ids": case_ids or [],
        "provider": "claude_code_subscription",
        "model": MODEL,
        "status": "error" if is_error else "success",
        **usage,
        "total_tokens": usage["input_tokens"] + usage["output_tokens"],
        "estimated_cost_usd": cost,
        "cost_basis": "public Claude Sonnet 5.5 token rates; API-equivalent estimate, subscription billed",
        "elapsed_ms": elapsed,
        "num_turns": raw.get("num_turns"),
        "session_id": raw.get("session_id"),
        "billing": SUBSCRIPTION_BILLING_LABEL,
        **({"error": text or str(raw.get("subtype") or "Claude Code provider error")} if is_error else {}),
    })
    if is_error:
        raise ProviderUnavailable(text or str(raw.get("subtype") or "Claude Code reported a provider or usage-limit error"), raw_result=raw, raw_output=completed.stdout)
    return ModelResponse(
        text=text,
        data=data,
        usage=usage,
        elapsed_ms=elapsed,
        num_turns=raw.get("num_turns") if isinstance(raw.get("num_turns"), int) else None,
        session_id=str(raw.get("session_id")) if raw.get("session_id") else None,
        raw=raw,
    )


def preflight_provider(usage_path: Path | None = None) -> ModelResponse:
    """Run the single shared provider check used before any online batch."""
    return call_model(
        "Reply with READY.",
        system_prompt="You are a provider connectivity check. Reply with READY and no other text.",
        usage_path=usage_path,
        request_id="provider-preflight",
    )
