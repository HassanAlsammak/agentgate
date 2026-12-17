"""Public API for agentgate."""

from .evals import EvalCase, EvalCaseResult, EvalRunner, EvalSuite, EvalSummary
from .multi_agent import TeamOrchestrator
from .policy import PolicyConfig, PolicyEngine
from .providers import (
    BaseProvider,
    GeminiProvider,
    OllamaProvider,
    OpenAICompatibleProvider,
    ProviderError,
    ReplayProvider,
    ScriptedProvider,
)
from .runtime import Agent, AgentConfig, AgentRunner
from .tools import ToolRegistry, ToolSpec, create_workspace_tools, safe_eval_math, tool
from .trace import TraceRecorder, compare_traces, render_html_report, summarize_trace
from .types import (
    Message,
    ModelResponse,
    PolicyDecision,
    RunResult,
    TokenUsage,
    ToolCall,
    ToolResult,
    TraceEvent,
)

__all__ = [
    "Agent",
    "AgentConfig",
    "AgentRunner",
    "BaseProvider",
    "EvalCase",
    "EvalCaseResult",
    "EvalRunner",
    "EvalSuite",
    "EvalSummary",
    "GeminiProvider",
    "Message",
    "ModelResponse",
    "OllamaProvider",
    "OpenAICompatibleProvider",
    "PolicyConfig",
    "PolicyDecision",
    "PolicyEngine",
    "ProviderError",
    "ReplayProvider",
    "RunResult",
    "ScriptedProvider",
    "TeamOrchestrator",
    "TokenUsage",
    "ToolCall",
    "ToolRegistry",
    "ToolResult",
    "ToolSpec",
    "TraceEvent",
    "TraceRecorder",
    "compare_traces",
    "create_workspace_tools",
    "render_html_report",
    "safe_eval_math",
    "summarize_trace",
    "tool",
]
