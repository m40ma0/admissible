from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))

from admissible.llm import MODEL, ProviderUnavailable, call_model


class ClaudeCodeProviderTests(unittest.TestCase):
    def test_json_response_records_subscription_usage_and_mcp_allowlist(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            usage_path = Path(temporary) / "usage.jsonl"
            response = {
                "result": "READY",
                "structured_output": {"ok": True},
                "usage": {"input_tokens": 100, "output_tokens": 20, "cache_read_input_tokens": 5, "cache_creation_input_tokens": 3},
                "num_turns": 2,
                "session_id": "session-test",
                "is_error": False,
            }
            completed = type("Completed", (), {"returncode": 0, "stdout": json.dumps(response), "stderr": ""})()
            with patch("admissible.llm.shutil.which", return_value="/bin/claude"), patch("admissible.llm.subprocess.run", return_value=completed) as run:
                result = call_model(
                    "prompt",
                    system_prompt="fixed system",
                    mcp_config=Path(temporary) / "mcp.json",
                    allowed_tools=["mcp__admissible__submit_plan"],
                    usage_path=usage_path,
                    request_id="case-test",
                    case_ids=["case_02"],
                )
            command = run.call_args.args[0]
            self.assertEqual(result.data, {"ok": True})
            self.assertEqual(result.usage["input_tokens"], 100)
            self.assertIn("--output-format", command)
            self.assertIn("json", command)
            self.assertIn("--restricted", command)
            self.assertIn("--strict-mcp-config", command)
            self.assertIn("--tools", command)
            self.assertIn("", command)
            self.assertIn("mcp__admissible__submit_plan", command)
            self.assertEqual(command[command.index("--model") + 1], MODEL)
            logged = json.loads(usage_path.read_text(encoding="utf-8").splitlines()[0])
            self.assertEqual(logged["status"], "success")
            self.assertEqual(logged["input_tokens"], 100)
            self.assertEqual(logged["cache_read_tokens"], 5)
            self.assertEqual(logged["cache_write_tokens"], 3)
            self.assertIn("subscription", logged["billing"].lower())

    def test_provider_error_is_logged_with_usage_then_falls_back(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            usage_path = Path(temporary) / "usage.jsonl"
            response = {"result": "Not logged in", "usage": {"input_tokens": 0, "output_tokens": 0}, "is_error": True, "subtype": "error"}
            completed = type("Completed", (), {"returncode": 0, "stdout": json.dumps(response), "stderr": ""})()
            with patch("admissible.llm.shutil.which", return_value="/bin/claude"), patch("admissible.llm.subprocess.run", return_value=completed):
                with self.assertRaises(ProviderUnavailable):
                    call_model("prompt", system_prompt="system", usage_path=usage_path)
            logged = json.loads(usage_path.read_text(encoding="utf-8").splitlines()[0])
            self.assertEqual(logged["status"], "error")
            self.assertEqual(logged["error"], "Not logged in")

    def test_nonzero_cli_json_error_keeps_readable_reason_and_usage(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            usage_path = Path(temporary) / "usage.jsonl"
            response = {"result": "Not logged in · Please run /login", "usage": {"input_tokens": 7, "output_tokens": 2}, "is_error": True}
            completed = type("Completed", (), {"returncode": 1, "stdout": json.dumps(response), "stderr": ""})()
            with patch("admissible.llm.shutil.which", return_value="/bin/claude"), patch("admissible.llm.subprocess.run", return_value=completed):
                with self.assertRaisesRegex(ProviderUnavailable, "Please run /login"):
                    call_model("prompt", system_prompt="system", usage_path=usage_path)
            rows = [json.loads(line) for line in usage_path.read_text(encoding="utf-8").splitlines()]
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["error"], "Not logged in · Please run /login")
            self.assertEqual((rows[0]["input_tokens"], rows[0]["output_tokens"]), (7, 2))


if __name__ == "__main__":
    unittest.main()
