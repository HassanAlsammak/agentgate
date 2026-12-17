"""Unit tests for LLM provider adapters (Scripted, OpenAI-compatible, Gemini, Replay)."""

from __future__ import annotations

from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from agentgate.providers import (
    GeminiProvider,
    OpenAICompatibleProvider,
    ProviderError,
    ReplayProvider,
    ScriptedProvider,
)
from agentgate.tools import extract_tool_spec, tool
from agentgate.types import Message, ModelResponse, TokenUsage, ToolCall, TraceEvent


class TestProviders(unittest.TestCase):
    def test_scripted_provider_records_requests_and_exhausts(self) -> None:
        provider = ScriptedProvider([ModelResponse(content="hello")])
        resp = provider.generate([Message(role="user", content="hi")], tools=[])
        self.assertEqual(resp.content, "hello")
        self.assertEqual(len(provider.recorded_requests), 1)
        with self.assertRaises(ProviderError):
            provider.generate([Message(role="user", content="again")], tools=[])

    def test_openai_payload_and_response_parsing(self) -> None:
        @tool()
        def ping(host: str) -> str:
            return host

        provider = OpenAICompatibleProvider(api_key="test-key", default_model="gpt-4o-mini")
        payload = provider.build_payload(
            messages=[Message(role="user", content="ping localhost")],
            tools=[extract_tool_spec(ping)],
            system_prompt="Be concise.",
        )
        self.assertEqual(payload["model"], "gpt-4o-mini")
        self.assertEqual(payload["messages"][0]["role"], "system")
        self.assertEqual(payload["tools"][0]["function"]["name"], "ping")

        parsed = provider.parse_response(
            {
                "model": "gpt-4o-mini",
                "choices": [
                    {
                        "finish_reason": "tool_calls",
                        "message": {
                            "content": "",
                            "tool_calls": [
                                {
                                    "id": "call_abc",
                                    "type": "function",
                                    "function": {"name": "ping", "arguments": '{"host": "localhost"}'},
                                }
                            ],
                        },
                    }
                ],
                "usage": {"prompt_tokens": 12, "completion_tokens": 8},
            }
        )
        self.assertEqual(parsed.tool_calls[0].name, "ping")
        self.assertEqual(parsed.tool_calls[0].arguments["host"], "localhost")
        self.assertEqual(parsed.usage.total_tokens, 20)

    def test_gemini_payload_and_response_parsing(self) -> None:
        @tool()
        def add(a: int, b: int) -> int:
            return a + b

        provider = GeminiProvider(api_key="test-key", default_model="gemini-2.5-flash")
        payload = provider.build_payload(
            messages=[
                Message(role="user", content="Add 2 and 3"),
                Message(
                    role="assistant",
                    tool_calls=(ToolCall(id="g1", name="add", arguments={"a": 2, "b": 3}),),
                ),
                Message(role="tool", name="add", tool_call_id="g1", content="5"),
            ],
            tools=[extract_tool_spec(add)],
            system_prompt="Use tools.",
        )
        self.assertEqual(payload["systemInstruction"]["parts"][0]["text"], "Use tools.")
        self.assertEqual(payload["tools"][0]["functionDeclarations"][0]["name"], "add")
        self.assertEqual(payload["contents"][2]["parts"][0]["functionResponse"]["name"], "add")

        parsed = provider.parse_response(
            {
                "candidates": [
                    {
                        "finishReason": "STOP",
                        "content": {
                            "parts": [
                                {"functionCall": {"name": "add", "args": {"a": 2, "b": 3}}}
                            ]
                        },
                    }
                ],
                "usageMetadata": {"promptTokenCount": 15, "candidatesTokenCount": 5},
            },
            model_name="gemini-2.5-flash",
        )
        self.assertEqual(parsed.tool_calls[0].name, "add")
        self.assertEqual(parsed.tool_calls[0].arguments, {"a": 2, "b": 3})
        self.assertEqual(parsed.usage.total_tokens, 20)

    def test_replay_provider_strict_drift_check(self) -> None:
        ev = TraceEvent(
            seq=1,
            timestamp="2026-01-01T00:00:00+00:00",
            event_type="llm_response",
            agent="agent",
            span_id="s1",
            payload={
                "message_count": 1,
                "response": ModelResponse(
                    content="done",
                    usage=TokenUsage(10, 5),
                ).to_dict(),
            },
        )
        replay = ReplayProvider([ev], strict=True)
        with self.assertRaises(ProviderError):
            replay.generate([Message(role="user", content="1"), Message(role="user", content="2")], [])


if __name__ == "__main__":
    unittest.main()
