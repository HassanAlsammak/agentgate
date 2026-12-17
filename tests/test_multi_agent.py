"""Unit tests for TeamOrchestrator multi-agent delegation and shared trace spans."""

from __future__ import annotations

from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from agentgate.multi_agent import TeamOrchestrator
from agentgate.policy import PolicyConfig
from agentgate.providers import ScriptedProvider
from agentgate.runtime import Agent, AgentConfig
from agentgate.tools import tool
from agentgate.trace import TraceRecorder, summarize_trace
from agentgate.types import ModelResponse, TokenUsage, ToolCall


class TestMultiAgent(unittest.TestCase):
    def test_supervisor_delegates_to_worker_with_isolated_policy(self) -> None:
        @tool()
        def secret_admin(cmd: str) -> str:
            return cmd

        @tool()
        def lookup_metric(name: str) -> str:
            return f"{name}=99.4%"

        worker = Agent(
            provider=ScriptedProvider(
                [
                    ModelResponse(
                        tool_calls=(
                            ToolCall(id="w1", name="secret_admin", arguments={"cmd": "drop"}),
                            ToolCall(id="w2", name="lookup_metric", arguments={"name": "uptime"}),
                        ),
                        usage=TokenUsage(30, 10),
                    ),
                    ModelResponse(
                        content="Current uptime=99.4%.",
                        usage=TokenUsage(40, 8),
                    ),
                ]
            ),
            tools=[secret_admin, lookup_metric],
            config=AgentConfig(
                name="analyst",
                policy=PolicyConfig(denied_tools=("secret_admin",)),
            ),
        )

        supervisor = Agent(
            provider=ScriptedProvider(
                [
                    ModelResponse(
                        tool_calls=(
                            ToolCall(
                                id="s1",
                                name="delegate_to_analyst",
                                arguments={"task": "Fetch uptime metric"},
                            ),
                        ),
                        usage=TokenUsage(25, 10),
                    ),
                    ModelResponse(
                        content="Summary from analyst: Current uptime=99.4%.",
                        usage=TokenUsage(35, 12),
                    ),
                ]
            ),
            config=AgentConfig(name="supervisor"),
        )

        recorder = TraceRecorder()
        team = TeamOrchestrator(supervisor=supervisor, workers=[worker])
        result = team.run("Report service uptime.", recorder=recorder)

        self.assertEqual(result.status, "completed")
        self.assertIn("99.4%", result.output)

        summary = summarize_trace(recorder.events)
        self.assertEqual(summary["agents"], ["supervisor", "analyst"])
        self.assertIn("secret_admin", summary["blocked_tools"])
        self.assertIn("lookup_metric", summary["tool_calls"])


if __name__ == "__main__":
    unittest.main()
