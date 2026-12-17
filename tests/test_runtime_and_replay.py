"""Tests for AgentRunner execution loop, JSONL trace persistence, replay, diff, and HTML report."""

from __future__ import annotations

from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from agentgate.policy import PolicyConfig
from agentgate.providers import ReplayProvider, ScriptedProvider
from agentgate.runtime import Agent, AgentConfig, AgentRunner
from agentgate.tools import create_workspace_tools
from agentgate.trace import TraceRecorder, compare_traces, render_html_report
from agentgate.types import ModelResponse, TokenUsage, ToolCall


class TestRuntimeAndReplay(unittest.TestCase):
    def test_agent_run_trace_replay_and_html_report(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "hello.txt").write_text("agentgate rocks", encoding="utf-8")
            trace_file = root / "run.jsonl"

            provider = ScriptedProvider(
                [
                    ModelResponse(
                        tool_calls=(
                            ToolCall(id="c1", name="read_file", arguments={"path": "../../etc/passwd"}),
                            ToolCall(id="c2", name="read_file", arguments={"path": "hello.txt"}),
                        ),
                        usage=TokenUsage(50, 15),
                    ),
                    ModelResponse(
                        content="Read hello.txt: <agentgate rocks>",
                        usage=TokenUsage(70, 12),
                    ),
                ]
            )
            agent = Agent(
                provider=provider,
                tools=create_workspace_tools(root),
                config=AgentConfig(
                    name="verifier",
                    policy=PolicyConfig(sandbox_root=root, max_steps=5),
                ),
            )
            recorder = TraceRecorder()
            runner = AgentRunner()
            result = runner.run(agent, "Inspect hello.txt", recorder=recorder)

            self.assertEqual(result.status, "completed")
            self.assertEqual(result.steps, 2)
            self.assertEqual(result.usage.total_tokens, 147)
            self.assertEqual(len(result.blocked_calls), 1)
            self.assertEqual(result.blocked_calls[0]["tool"], "read_file")

            recorder.save_jsonl(trace_file)
            loaded_events = TraceRecorder.load_jsonl(trace_file)
            self.assertEqual(len(loaded_events), len(recorder.events))

            # Deterministic offline replay from saved JSONL trace
            replay_agent = Agent(
                provider=ReplayProvider.from_jsonl(trace_file, agent_name="verifier", strict=True),
                tools=create_workspace_tools(root),
                config=AgentConfig(
                    name="verifier",
                    policy=PolicyConfig(sandbox_root=root, max_steps=5),
                ),
            )
            replay_recorder = TraceRecorder()
            replay_result = runner.run(replay_agent, "Inspect hello.txt", recorder=replay_recorder)
            self.assertEqual(replay_result.output, result.output)

            diff = compare_traces(loaded_events, replay_recorder.events)
            self.assertFalse(diff["deltas"]["tool_sequence_changed"])
            self.assertFalse(diff["deltas"]["output_changed"])
            self.assertEqual(diff["deltas"]["tokens_delta"], 0)

            html_doc = render_html_report(loaded_events, title="Test <Trace>")
            self.assertIn("Test &lt;Trace&gt;", html_doc)
            self.assertIn("&lt;agentgate rocks&gt;", html_doc)
            self.assertIn("policy_block", html_doc)


if __name__ == "__main__":
    unittest.main()
