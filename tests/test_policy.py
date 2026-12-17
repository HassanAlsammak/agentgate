"""Unit tests for PolicyEngine guardrails, path confinement, loops, and budgets."""

from __future__ import annotations

from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from agentgate.policy import PolicyConfig, PolicyEngine
from agentgate.types import TokenUsage, ToolCall


class TestPolicyEngine(unittest.TestCase):
    def test_allow_and_deny_lists(self) -> None:
        engine = PolicyEngine(
            PolicyConfig(
                allowed_tools=("read_file", "calculate"),
                denied_tools=("calculate",),
            )
        )
        self.assertTrue(engine.check_tool_call(ToolCall(id="1", name="read_file")).allowed)
        denied = engine.check_tool_call(ToolCall(id="2", name="calculate"))
        self.assertFalse(denied.allowed)
        self.assertIn("explicitly denied", denied.reason)

        not_allowed = engine.check_tool_call(ToolCall(id="3", name="run_shell"))
        self.assertFalse(not_allowed.allowed)
        self.assertIn("not in policy allowed_tools", not_allowed.reason)

    def test_regex_argument_blocking(self) -> None:
        engine = PolicyEngine(
            PolicyConfig(
                blocked_arg_patterns={
                    "*": (r"sk-[a-z0-9]{8,}",),
                    "run_sql": (r"\bDROP\s+TABLE\b",),
                }
            )
        )
        sql_block = engine.check_tool_call(
            ToolCall(id="1", name="run_sql", arguments={"query": "drop table users;"})
        )
        self.assertFalse(sql_block.allowed)
        secret_block = engine.check_tool_call(
            ToolCall(id="2", name="log_event", arguments={"msg": "token=sk-abcd1234efgh"})
        )
        self.assertFalse(secret_block.allowed)

    def test_path_confinement(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "sub").mkdir()
            engine = PolicyEngine(PolicyConfig(sandbox_root=root))

            ok = engine.check_tool_call(
                ToolCall(id="1", name="read_file", arguments={"path": "sub/file.txt"})
            )
            self.assertTrue(ok.allowed)

            escaped_rel = engine.check_tool_call(
                ToolCall(id="2", name="read_file", arguments={"path": "../../etc/passwd"})
            )
            self.assertFalse(escaped_rel.allowed)
            self.assertIn("Path confinement violation", escaped_rel.reason)

            escaped_abs = engine.check_tool_call(
                ToolCall(id="3", name="read_file", arguments={"file_path": str(root.parent / "outside.txt")})
            )
            self.assertFalse(escaped_abs.allowed)

    def test_loop_and_budget_and_approval_guards(self) -> None:
        engine = PolicyEngine(
            PolicyConfig(
                max_steps=3,
                max_total_tokens=100,
                max_consecutive_identical_calls=3,
                require_approval_tools=("deploy",),
            ),
            approval_handler=lambda call, reason: call.arguments.get("env") == "staging",
        )

        self.assertTrue(engine.check_budget(3, TokenUsage(50, 50)).allowed)
        self.assertFalse(engine.check_budget(4, TokenUsage(50, 50)).allowed)
        self.assertFalse(engine.check_budget(2, TokenUsage(60, 50)).allowed)

        call = ToolCall(id="1", name="read_file", arguments={"path": "a.txt"})
        sig = engine.call_signature(call)
        self.assertTrue(engine.check_tool_call(call, recent_signatures=[sig]).allowed)
        loop_blocked = engine.check_tool_call(call, recent_signatures=[sig, sig])
        self.assertFalse(loop_blocked.allowed)
        self.assertIn("Loop guard triggered", loop_blocked.reason)

        self.assertTrue(
            engine.check_tool_call(ToolCall(id="2", name="deploy", arguments={"env": "staging"})).allowed
        )
        self.assertFalse(
            engine.check_tool_call(ToolCall(id="3", name="deploy", arguments={"env": "prod"})).allowed
        )


if __name__ == "__main__":
    unittest.main()
