"""LLM provider abstractions: scripted, trace replay, OpenAI-compatible, Gemini, and Ollama."""

from __future__ import annotations

from abc import ABC, abstractmethod
import json
import os
from pathlib import Path
from typing import Any, Callable, Iterable
import urllib.error
import urllib.request

from .tools import ToolSpec
from .types import Message, ModelResponse, TokenUsage, ToolCall, TraceEvent


class ProviderError(RuntimeError):
    """Raised when an LLM provider fails or exhausts scripted/replayed turns."""


class BaseProvider(ABC):
    """Abstract interface implemented by all model providers."""

    @abstractmethod
    def generate(
        self,
        messages: list[Message],
        tools: list[ToolSpec],
        system_prompt: str = "",
        model: str | None = None,
    ) -> ModelResponse:
        """Generate a model response given conversation history and tool declarations."""


class ScriptedProvider(BaseProvider):
    """Deterministic provider returning pre-scripted responses for tests and offline demos."""

    def __init__(
        self,
        responses: Iterable[ModelResponse] | Callable[[list[Message], list[ToolSpec]], ModelResponse],
    ) -> None:
        self._callable = responses if callable(responses) else None
        self._queue: list[ModelResponse] = [] if callable(responses) else list(responses)
        self._index = 0
        self.recorded_requests: list[list[Message]] = []

    def generate(
        self,
        messages: list[Message],
        tools: list[ToolSpec],
        system_prompt: str = "",
        model: str | None = None,
    ) -> ModelResponse:
        self.recorded_requests.append(list(messages))
        if self._callable is not None:
            return self._callable(messages, tools)
        if self._index >= len(self._queue):
            raise ProviderError(
                f"ScriptedProvider exhausted after {self._index} turns (no more responses)."
            )
        response = self._queue[self._index]
        self._index += 1
        return response


class ReplayProvider(BaseProvider):
    """Replays recorded ModelResponse events deterministically from a JSONL trace."""

    def __init__(
        self,
        events: Iterable[TraceEvent],
        *,
        agent_name: str | None = None,
        strict: bool = False,
    ) -> None:
        self._responses: list[tuple[int, ModelResponse]] = []
        for event in events:
            if event.event_type != "llm_response":
                continue
            if agent_name is not None and event.agent != agent_name:
                continue
            raw_resp = event.payload.get("response") or {}
            msg_count = int(event.payload.get("message_count", -1))
            self._responses.append((msg_count, ModelResponse.from_dict(raw_resp)))
        self._index = 0
        self._strict = strict

    @classmethod
    def from_jsonl(
        cls,
        path: str | Path,
        *,
        agent_name: str | None = None,
        strict: bool = False,
    ) -> ReplayProvider:
        """Load a ReplayProvider directly from a saved JSONL trace file."""
        events: list[TraceEvent] = []
        with Path(path).open("r", encoding="utf-8") as handle:
            for line in handle:
                stripped = line.strip()
                if stripped:
                    events.append(TraceEvent.from_dict(json.loads(stripped)))
        return cls(events, agent_name=agent_name, strict=strict)

    def generate(
        self,
        messages: list[Message],
        tools: list[ToolSpec],
        system_prompt: str = "",
        model: str | None = None,
    ) -> ModelResponse:
        if self._index >= len(self._responses):
            raise ProviderError(f"ReplayProvider exhausted after {self._index} recorded turns.")
        expected_count, response = self._responses[self._index]
        if self._strict and expected_count >= 0 and len(messages) != expected_count:
            raise ProviderError(
                f"Replay drift on turn {self._index + 1}: expected {expected_count} messages, "
                f"got {len(messages)}."
            )
        self._index += 1
        return response


def _post_json(
    url: str,
    payload: dict[str, Any],
    headers: dict[str, str],
    timeout: float = 60.0,
) -> dict[str, Any]:
    """Send an HTTP POST JSON request using Python stdlib urllib."""
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url=url, data=body, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8")
            return json.loads(raw)
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise ProviderError(f"HTTP {exc.code} from {url}: {detail}") from exc
    except urllib.error.URLError as exc:
        raise ProviderError(f"Network error calling {url}: {exc.reason}") from exc


class OpenAICompatibleProvider(BaseProvider):
    """Adapter for OpenAI and OpenAI-compatible chat completions APIs (OpenRouter, Groq, vLLM)."""

    def __init__(
        self,
        api_key: str | None = None,
        base_url: str = "https://api.openai.com/v1",
        default_model: str = "gpt-4o-mini",
        timeout: float = 60.0,
    ) -> None:
        self.api_key = api_key if api_key is not None else os.environ.get("OPENAI_API_KEY", "")
        self.base_url = base_url.rstrip("/")
        self.default_model = default_model
        self.timeout = timeout

    def build_payload(
        self,
        messages: list[Message],
        tools: list[ToolSpec],
        system_prompt: str = "",
        model: str | None = None,
    ) -> dict[str, Any]:
        """Build an OpenAI Chat Completions JSON request body."""
        formatted: list[dict[str, Any]] = []
        if system_prompt:
            formatted.append({"role": "system", "content": system_prompt})

        for msg in messages:
            item: dict[str, Any] = {"role": msg.role, "content": msg.content}
            if msg.tool_calls:
                item["tool_calls"] = [
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {
                            "name": tc.name,
                            "arguments": json.dumps(tc.arguments),
                        },
                    }
                    for tc in msg.tool_calls
                ]
            if msg.tool_call_id is not None:
                item["tool_call_id"] = msg.tool_call_id
            if msg.name is not None:
                item["name"] = msg.name
            formatted.append(item)

        payload: dict[str, Any] = {
            "model": model or self.default_model,
            "messages": formatted,
        }
        if tools:
            payload["tools"] = [spec.to_openai_definition() for spec in tools]
        return payload

    @staticmethod
    def parse_response(data: dict[str, Any]) -> ModelResponse:
        """Parse an OpenAI Chat Completions JSON response into ModelResponse."""
        choices = data.get("choices") or []
        if not choices:
            raise ProviderError(f"OpenAI response contained no choices: {data}")
        choice = choices[0]
        message = choice.get("message") or {}
        raw_calls = message.get("tool_calls") or []
        parsed_calls: list[ToolCall] = []
        for idx, raw_call in enumerate(raw_calls):
            fn = raw_call.get("function") or {}
            raw_args = fn.get("arguments") or "{}"
            args = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args)
            parsed_calls.append(
                ToolCall(
                    id=str(raw_call.get("id") or f"call_{idx}"),
                    name=str(fn.get("name") or ""),
                    arguments=args,
                )
            )
        usage_raw = data.get("usage") or {}
        usage = TokenUsage(
            prompt_tokens=int(usage_raw.get("prompt_tokens", 0)),
            completion_tokens=int(usage_raw.get("completion_tokens", 0)),
        )
        return ModelResponse(
            content=str(message.get("content") or ""),
            tool_calls=tuple(parsed_calls),
            usage=usage,
            finish_reason=str(choice.get("finish_reason") or "stop"),
            model=str(data.get("model") or ""),
        )

    def generate(
        self,
        messages: list[Message],
        tools: list[ToolSpec],
        system_prompt: str = "",
        model: str | None = None,
    ) -> ModelResponse:
        if not self.api_key:
            raise ProviderError("OPENAI_API_KEY is not set for OpenAICompatibleProvider.")
        payload = self.build_payload(messages, tools, system_prompt, model)
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}",
        }
        data = _post_json(
            f"{self.base_url}/chat/completions",
            payload,
            headers,
            timeout=self.timeout,
        )
        return self.parse_response(data)


class GeminiProvider(BaseProvider):
    """Adapter for the Google Gemini REST generateContent API with function calling."""

    def __init__(
        self,
        api_key: str | None = None,
        base_url: str = "https://generativelanguage.googleapis.com/v1beta",
        default_model: str = "gemini-2.5-flash",
        timeout: float = 60.0,
    ) -> None:
        self.api_key = api_key if api_key is not None else os.environ.get("GEMINI_API_KEY", "")
        self.base_url = base_url.rstrip("/")
        self.default_model = default_model
        self.timeout = timeout

    def build_payload(
        self,
        messages: list[Message],
        tools: list[ToolSpec],
        system_prompt: str = "",
    ) -> dict[str, Any]:
        """Build a Gemini generateContent JSON request payload."""
        contents: list[dict[str, Any]] = []
        for msg in messages:
            if msg.role == "user":
                contents.append({"role": "user", "parts": [{"text": msg.content}]})
            elif msg.role == "assistant":
                parts: list[dict[str, Any]] = []
                if msg.content:
                    parts.append({"text": msg.content})
                for tc in msg.tool_calls:
                    parts.append({"functionCall": {"name": tc.name, "args": dict(tc.arguments)}})
                contents.append({"role": "model", "parts": parts or [{"text": ""}]})
            elif msg.role == "tool":
                contents.append(
                    {
                        "role": "user",
                        "parts": [
                            {
                                "functionResponse": {
                                    "name": msg.name or "tool",
                                    "response": {"output": msg.content},
                                }
                            }
                        ],
                    }
                )

        payload: dict[str, Any] = {"contents": contents}
        if system_prompt:
            payload["systemInstruction"] = {"parts": [{"text": system_prompt}]}
        if tools:
            payload["tools"] = [
                {"functionDeclarations": [spec.to_gemini_declaration() for spec in tools]}
            ]
        return payload

    @staticmethod
    def parse_response(data: dict[str, Any], model_name: str = "") -> ModelResponse:
        """Parse a Gemini generateContent JSON response into ModelResponse."""
        candidates = data.get("candidates") or []
        if not candidates:
            raise ProviderError(f"Gemini response contained no candidates: {data}")
        candidate = candidates[0]
        parts = (candidate.get("content") or {}).get("parts") or []
        texts: list[str] = []
        calls: list[ToolCall] = []
        for idx, part in enumerate(parts):
            if "text" in part:
                texts.append(str(part["text"]))
            elif "functionCall" in part:
                fc = part["functionCall"]
                calls.append(
                    ToolCall(
                        id=f"gemini_call_{idx}",
                        name=str(fc.get("name") or ""),
                        arguments=dict(fc.get("args") or {}),
                    )
                )
        usage_meta = data.get("usageMetadata") or {}
        usage = TokenUsage(
            prompt_tokens=int(usage_meta.get("promptTokenCount", 0)),
            completion_tokens=int(usage_meta.get("candidatesTokenCount", 0)),
        )
        return ModelResponse(
            content="\n".join(texts).strip(),
            tool_calls=tuple(calls),
            usage=usage,
            finish_reason=str(candidate.get("finishReason") or "STOP"),
            model=model_name,
        )

    def generate(
        self,
        messages: list[Message],
        tools: list[ToolSpec],
        system_prompt: str = "",
        model: str | None = None,
    ) -> ModelResponse:
        if not self.api_key:
            raise ProviderError("GEMINI_API_KEY is not set for GeminiProvider.")
        target_model = model or self.default_model
        payload = self.build_payload(messages, tools, system_prompt)
        url = f"{self.base_url}/models/{target_model}:generateContent"
        headers = {
            "Content-Type": "application/json",
            "x-goog-api-key": self.api_key,
        }
        data = _post_json(url, payload, headers, timeout=self.timeout)
        return self.parse_response(data, model_name=target_model)


class OllamaProvider(BaseProvider):
    """Adapter for local Ollama `/api/chat` endpoints with tool calling."""

    def __init__(
        self,
        base_url: str = "http://localhost:11434",
        default_model: str = "llama3.2",
        timeout: float = 120.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.default_model = default_model
        self.timeout = timeout

    def generate(
        self,
        messages: list[Message],
        tools: list[ToolSpec],
        system_prompt: str = "",
        model: str | None = None,
    ) -> ModelResponse:
        formatted: list[dict[str, Any]] = []
        if system_prompt:
            formatted.append({"role": "system", "content": system_prompt})
        for msg in messages:
            formatted.append({"role": msg.role, "content": msg.content})

        payload: dict[str, Any] = {
            "model": model or self.default_model,
            "messages": formatted,
            "stream": False,
        }
        if tools:
            payload["tools"] = [spec.to_openai_definition() for spec in tools]

        data = _post_json(
            f"{self.base_url}/api/chat",
            payload,
            {"Content-Type": "application/json"},
            timeout=self.timeout,
        )
        msg_obj = data.get("message") or {}
        raw_calls = msg_obj.get("tool_calls") or []
        calls = tuple(
            ToolCall(
                id=f"ollama_call_{idx}",
                name=str((rc.get("function") or {}).get("name") or ""),
                arguments=dict((rc.get("function") or {}).get("arguments") or {}),
            )
            for idx, rc in enumerate(raw_calls)
        )
        usage = TokenUsage(
            prompt_tokens=int(data.get("prompt_eval_count", 0)),
            completion_tokens=int(data.get("eval_count", 0)),
        )
        return ModelResponse(
            content=str(msg_obj.get("content") or ""),
            tool_calls=calls,
            usage=usage,
            finish_reason="stop",
            model=str(data.get("model") or model or self.default_model),
        )
