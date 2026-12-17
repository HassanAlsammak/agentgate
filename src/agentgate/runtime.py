"""Core agent execution loop with policy enforcement and structured trace capture."""

from __future__ import annotations

from dataclasses import dataclass, field
import uuid
from typing import Callable

from .policy import ApprovalHandler, PolicyConfig, PolicyEngine
from .providers import BaseProvider
from .tools import ToolRegistry, ToolSpec
from .trace import TraceRecorder
from .types import Message, RunResult, TokenUsage, ToolResult


@dataclass
class AgentConfig:
    """Configuration defining an agent's identity, prompt, model, and guardrails."""

    name: str = "agent"
    system_prompt: str = "You are a helpful, accurate AI assistant."
    model: str | None = None
    policy: PolicyConfig = field(default_factory=PolicyConfig)
    approval_handler: ApprovalHandler | None = None


class Agent:
    """Encapsulates an agent's provider, tool registry, and policy engine."""

    def __init__(
        self,
        provider: BaseProvider,
        tools: list[ToolSpec | Callable[..., object]] | tuple[ToolSpec | Callable[..., object], ...] = (),
        config: AgentConfig | None = None,
    ) -> None:
        self.config = config or AgentConfig()
        self.provider = provider
        self.registry = ToolRegistry(list(tools))
        self.policy_engine = PolicyEngine(
            config=self.config.policy,
            approval_handler=self.config.approval_handler,
        )


class AgentRunner:
    """Executes an Agent against a task prompt with deterministic tracing and guardrails."""

    def run(
        self,
        agent: Agent,
        prompt: str,
        *,
        recorder: TraceRecorder | None = None,
        parent_span_id: str | None = None,
    ) -> RunResult:
        """Execute the agent reasoning + tool loop until completion or policy halt."""
        active_recorder = recorder or TraceRecorder()
        span_id = uuid.uuid4().hex[:12]
        messages: list[Message] = [Message(role="user", content=prompt)]
        total_usage = TokenUsage()
        tool_results: list[ToolResult] = []
        blocked_calls: list[dict[str, object]] = []
        recent_signatures: list[str] = []

        active_recorder.record(
            "run_start",
            agent=agent.config.name,
            span_id=span_id,
            parent_span_id=parent_span_id,
            payload={"prompt": prompt, "tools": agent.registry.names()},
        )

        step = 0
        try:
            while True:
                step += 1
                budget_decision = agent.policy_engine.check_budget(step, total_usage)
                if not budget_decision.allowed:
                    active_recorder.record(
                        "policy_block",
                        agent=agent.config.name,
                        span_id=span_id,
                        parent_span_id=parent_span_id,
                        payload={"stage": "budget", "reason": budget_decision.reason, "step": step},
                    )
                    active_recorder.record(
                        "run_end",
                        agent=agent.config.name,
                        span_id=span_id,
                        parent_span_id=parent_span_id,
                        payload={"status": "halted_by_policy", "steps": step - 1},
                    )
                    return RunResult(
                        output="",
                        status="halted_by_policy",
                        steps=step - 1,
                        usage=total_usage,
                        messages=messages,
                        tool_results=tool_results,
                        blocked_calls=blocked_calls,
                        trace_events=list(active_recorder.events),
                        error=budget_decision.reason,
                    )

                active_recorder.record(
                    "llm_request",
                    agent=agent.config.name,
                    span_id=span_id,
                    parent_span_id=parent_span_id,
                    payload={"step": step, "message_count": len(messages)},
                )
                response = agent.provider.generate(
                    messages=messages,
                    tools=agent.registry.specs(),
                    system_prompt=agent.config.system_prompt,
                    model=agent.config.model,
                )
                total_usage = total_usage + response.usage

                active_recorder.record(
                    "llm_response",
                    agent=agent.config.name,
                    span_id=span_id,
                    parent_span_id=parent_span_id,
                    payload={
                        "step": step,
                        "message_count": len(messages),
                        "response": response.to_dict(),
                    },
                )

                assistant_msg = Message(
                    role="assistant",
                    content=response.content,
                    tool_calls=response.tool_calls,
                )
                messages.append(assistant_msg)

                if not response.tool_calls:
                    active_recorder.record(
                        "run_end",
                        agent=agent.config.name,
                        span_id=span_id,
                        parent_span_id=parent_span_id,
                        payload={
                            "status": "completed",
                            "steps": step,
                            "output": response.content,
                            "usage": total_usage.to_dict(),
                        },
                    )
                    return RunResult(
                        output=response.content,
                        status="completed",
                        steps=step,
                        usage=total_usage,
                        messages=messages,
                        tool_results=tool_results,
                        blocked_calls=blocked_calls,
                        trace_events=list(active_recorder.events),
                    )

                for call in response.tool_calls:
                    decision = agent.policy_engine.check_tool_call(
                        call, recent_signatures=recent_signatures
                    )
                    if not decision.allowed:
                        blocked_entry = {
                            "step": step,
                            "tool": call.name,
                            "arguments": call.arguments,
                            "action": decision.action,
                            "reason": decision.reason,
                        }
                        blocked_calls.append(blocked_entry)
                        blocked_result = ToolResult(
                            call_id=call.id,
                            name=call.name,
                            output=f"POLICY_BLOCKED ({decision.action}): {decision.reason}",
                            is_error=True,
                            blocked=True,
                        )
                        tool_results.append(blocked_result)
                        active_recorder.record(
                            "policy_block",
                            agent=agent.config.name,
                            span_id=span_id,
                            parent_span_id=parent_span_id,
                            payload=blocked_entry,
                        )
                        messages.append(
                            Message(
                                role="tool",
                                name=call.name,
                                tool_call_id=call.id,
                                content=blocked_result.output,
                            )
                        )
                        continue

                    recent_signatures.append(agent.policy_engine.call_signature(call))
                    active_recorder.record(
                        "tool_call",
                        agent=agent.config.name,
                        span_id=span_id,
                        parent_span_id=parent_span_id,
                        payload={"step": step, "call": call.to_dict()},
                    )
                    result = agent.registry.execute(call)
                    tool_results.append(result)
                    active_recorder.record(
                        "tool_result",
                        agent=agent.config.name,
                        span_id=span_id,
                        parent_span_id=parent_span_id,
                        payload={"step": step, "result": result.to_dict()},
                    )
                    messages.append(
                        Message(
                            role="tool",
                            name=call.name,
                            tool_call_id=call.id,
                            content=result.output,
                        )
                    )
        except Exception as exc:
            active_recorder.record(
                "run_error",
                agent=agent.config.name,
                span_id=span_id,
                parent_span_id=parent_span_id,
                payload={"step": step, "error": f"{type(exc).__name__}: {exc}"},
            )
            return RunResult(
                output="",
                status="error",
                steps=step,
                usage=total_usage,
                messages=messages,
                tool_results=tool_results,
                blocked_calls=blocked_calls,
                trace_events=list(active_recorder.events),
                error=f"{type(exc).__name__}: {exc}",
            )
