"""Core data models for agentgate."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(frozen=True)
class TokenUsage:
    """Tracks prompt and completion token counts for an execution or turn."""

    prompt_tokens: int = 0
    completion_tokens: int = 0

    @property
    def total_tokens(self) -> int:
        """Return total prompt + completion tokens."""
        return self.prompt_tokens + self.completion_tokens

    def __add__(self, other: TokenUsage) -> TokenUsage:
        return TokenUsage(
            prompt_tokens=self.prompt_tokens + other.prompt_tokens,
            completion_tokens=self.completion_tokens + other.completion_tokens,
        )

    def to_dict(self) -> dict[str, int]:
        """Serialize token usage to a plain dictionary."""
        return {
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.total_tokens,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> TokenUsage:
        """Deserialize token usage from a dictionary."""
        if not data:
            return cls()
        return cls(
            prompt_tokens=int(data.get("prompt_tokens", 0)),
            completion_tokens=int(data.get("completion_tokens", 0)),
        )


@dataclass(frozen=True)
class ToolCall:
    """Represents a model-requested tool invocation."""

    id: str
    name: str
    arguments: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Serialize tool call to a JSON-compatible dictionary."""
        return {"id": self.id, "name": self.name, "arguments": dict(self.arguments)}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ToolCall:
        """Deserialize tool call from a dictionary."""
        return cls(
            id=str(data["id"]),
            name=str(data["name"]),
            arguments=dict(data.get("arguments") or {}),
        )


@dataclass(frozen=True)
class ToolResult:
    """Result returned from executing or blocking a tool call."""

    call_id: str
    name: str
    output: str
    is_error: bool = False
    blocked: bool = False
    duration_ms: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        """Serialize tool result to a plain dictionary."""
        return asdict(self)


@dataclass(frozen=True)
class Message:
    """A single turn message in an agent conversation."""

    role: str
    content: str = ""
    tool_calls: tuple[ToolCall, ...] = ()
    tool_call_id: str | None = None
    name: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize message for logging, replay, or debugging."""
        payload: dict[str, Any] = {"role": self.role, "content": self.content}
        if self.tool_calls:
            payload["tool_calls"] = [tc.to_dict() for tc in self.tool_calls]
        if self.tool_call_id is not None:
            payload["tool_call_id"] = self.tool_call_id
        if self.name is not None:
            payload["name"] = self.name
        return payload

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Message:
        """Deserialize message from a dictionary."""
        calls = tuple(ToolCall.from_dict(item) for item in (data.get("tool_calls") or ()))
        return cls(
            role=str(data["role"]),
            content=str(data.get("content", "")),
            tool_calls=calls,
            tool_call_id=data.get("tool_call_id"),
            name=data.get("name"),
        )


@dataclass(frozen=True)
class ModelResponse:
    """Normalized response returned by any LLM provider."""

    content: str = ""
    tool_calls: tuple[ToolCall, ...] = ()
    usage: TokenUsage = field(default_factory=TokenUsage)
    finish_reason: str = "stop"
    model: str = ""

    def to_dict(self) -> dict[str, Any]:
        """Serialize model response for deterministic trace recording."""
        return {
            "content": self.content,
            "tool_calls": [tc.to_dict() for tc in self.tool_calls],
            "usage": self.usage.to_dict(),
            "finish_reason": self.finish_reason,
            "model": self.model,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ModelResponse:
        """Deserialize model response from a trace dictionary."""
        calls = tuple(ToolCall.from_dict(item) for item in (data.get("tool_calls") or ()))
        return cls(
            content=str(data.get("content", "")),
            tool_calls=calls,
            usage=TokenUsage.from_dict(data.get("usage")),
            finish_reason=str(data.get("finish_reason", "stop")),
            model=str(data.get("model", "")),
        )


@dataclass(frozen=True)
class PolicyDecision:
    """Outcome of evaluating a policy guardrail check."""

    allowed: bool
    reason: str = ""
    action: str = "allow"


@dataclass(frozen=True)
class TraceEvent:
    """Structured trace event persisted in JSONL trace logs."""

    seq: int
    timestamp: str
    event_type: str
    agent: str
    span_id: str
    parent_span_id: str | None = None
    payload: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Serialize trace event to a JSON-compatible dictionary."""
        return {
            "seq": self.seq,
            "timestamp": self.timestamp,
            "event_type": self.event_type,
            "agent": self.agent,
            "span_id": self.span_id,
            "parent_span_id": self.parent_span_id,
            "payload": self.payload,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> TraceEvent:
        """Deserialize trace event from JSON."""
        return cls(
            seq=int(data["seq"]),
            timestamp=str(data["timestamp"]),
            event_type=str(data["event_type"]),
            agent=str(data["agent"]),
            span_id=str(data["span_id"]),
            parent_span_id=data.get("parent_span_id"),
            payload=dict(data.get("payload") or {}),
        )


@dataclass
class RunResult:
    """Final output and telemetry produced by an agent run."""

    output: str
    status: str
    steps: int
    usage: TokenUsage
    messages: list[Message] = field(default_factory=list)
    tool_results: list[ToolResult] = field(default_factory=list)
    blocked_calls: list[dict[str, Any]] = field(default_factory=list)
    trace_events: list[TraceEvent] = field(default_factory=list)
    error: str | None = None
