"""Declarative policy guardrails for AI agent tool calls and budgets."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
import re
from typing import Callable

from .types import PolicyDecision, TokenUsage, ToolCall

ApprovalHandler = Callable[[ToolCall, str], bool]


@dataclass
class PolicyConfig:
    """Configuration rules governing tool access, path safety, budgets, and loops."""

    allowed_tools: tuple[str, ...] | None = None
    denied_tools: tuple[str, ...] = ()
    require_approval_tools: tuple[str, ...] = ()
    blocked_arg_patterns: dict[str, tuple[str, ...]] = field(default_factory=dict)
    sandbox_root: str | Path | None = None
    path_arg_names: tuple[str, ...] = ("path", "file_path", "target", "directory", "dir", "cwd")
    max_steps: int = 12
    max_total_tokens: int | None = None
    max_consecutive_identical_calls: int = 3


class PolicyEngine:
    """Evaluates guardrail policies before LLM steps and tool invocations."""

    def __init__(
        self,
        config: PolicyConfig | None = None,
        approval_handler: ApprovalHandler | None = None,
    ) -> None:
        self.config = config or PolicyConfig()
        self.approval_handler = approval_handler
        self._sandbox_root: Path | None = (
            Path(self.config.sandbox_root).resolve() if self.config.sandbox_root is not None else None
        )
        self._compiled_patterns: dict[str, list[re.Pattern[str]]] = {
            key: [re.compile(pat, re.IGNORECASE) for pat in patterns]
            for key, patterns in self.config.blocked_arg_patterns.items()
        }

    def check_budget(self, step: int, usage: TokenUsage) -> PolicyDecision:
        """Verify that step count and cumulative token usage stay within configured caps."""
        if step > self.config.max_steps:
            return PolicyDecision(
                allowed=False,
                action="deny",
                reason=f"Step budget exceeded ({step} > max_steps={self.config.max_steps}).",
            )
        if self.config.max_total_tokens is not None and usage.total_tokens > self.config.max_total_tokens:
            return PolicyDecision(
                allowed=False,
                action="deny",
                reason=(
                    f"Token budget exceeded ({usage.total_tokens} > "
                    f"max_total_tokens={self.config.max_total_tokens})."
                ),
            )
        return PolicyDecision(allowed=True)

    def check_tool_call(
        self,
        call: ToolCall,
        recent_signatures: list[str] | None = None,
    ) -> PolicyDecision:
        """Evaluate allow/deny lists, loop detection, regex patterns, path confinement, and approvals."""
        if call.name in self.config.denied_tools:
            return PolicyDecision(
                allowed=False,
                action="deny",
                reason=f"Tool '{call.name}' is explicitly denied by policy.",
            )

        if self.config.allowed_tools is not None and call.name not in self.config.allowed_tools:
            return PolicyDecision(
                allowed=False,
                action="deny",
                reason=f"Tool '{call.name}' is not in policy allowed_tools.",
            )

        loop_decision = self._check_loop(call, recent_signatures or [])
        if not loop_decision.allowed:
            return loop_decision

        pattern_decision = self._check_arg_patterns(call)
        if not pattern_decision.allowed:
            return pattern_decision

        path_decision = self._check_path_confinement(call)
        if not path_decision.allowed:
            return path_decision

        if call.name in self.config.require_approval_tools:
            reason = f"Tool '{call.name}' requires explicit human approval."
            if self.approval_handler is None:
                return PolicyDecision(allowed=False, action="require_approval", reason=reason)
            approved = bool(self.approval_handler(call, reason))
            if not approved:
                return PolicyDecision(
                    allowed=False,
                    action="deny",
                    reason=f"Approval denied for tool '{call.name}'.",
                )

        return PolicyDecision(allowed=True)

    @staticmethod
    def call_signature(call: ToolCall) -> str:
        """Produce a canonical signature string for identical-call loop detection."""
        args_json = json.dumps(call.arguments, sort_keys=True, ensure_ascii=False, default=str)
        return f"{call.name}:{args_json}"

    def _check_loop(self, call: ToolCall, recent_signatures: list[str]) -> PolicyDecision:
        limit = self.config.max_consecutive_identical_calls
        if limit <= 1 or len(recent_signatures) < limit - 1:
            return PolicyDecision(allowed=True)

        sig = self.call_signature(call)
        tail = recent_signatures[-(limit - 1) :]
        if all(item == sig for item in tail):
            return PolicyDecision(
                allowed=False,
                action="deny",
                reason=f"Loop guard triggered: '{call.name}' called identically {limit} times in a row.",
            )
        return PolicyDecision(allowed=True)

    def _check_arg_patterns(self, call: ToolCall) -> PolicyDecision:
        patterns = list(self._compiled_patterns.get("*", ())) + list(
            self._compiled_patterns.get(call.name, ())
        )
        if not patterns:
            return PolicyDecision(allowed=True)

        for arg_name, arg_value in call.arguments.items():
            text = arg_value if isinstance(arg_value, str) else json.dumps(arg_value, default=str)
            for pattern in patterns:
                if pattern.search(text):
                    return PolicyDecision(
                        allowed=False,
                        action="deny",
                        reason=(
                            f"Blocked argument '{arg_name}' in '{call.name}' "
                            f"(matched pattern: {pattern.pattern})."
                        ),
                    )
        return PolicyDecision(allowed=True)

    def _check_path_confinement(self, call: ToolCall) -> PolicyDecision:
        if self._sandbox_root is None:
            return PolicyDecision(allowed=True)

        for arg_name in self.config.path_arg_names:
            if arg_name not in call.arguments:
                continue
            raw_path = call.arguments[arg_name]
            if not isinstance(raw_path, str) or not raw_path.strip():
                continue
            candidate = Path(raw_path)
            resolved = candidate.resolve() if candidate.is_absolute() else (self._sandbox_root / candidate).resolve()
            if not resolved.is_relative_to(self._sandbox_root):
                return PolicyDecision(
                    allowed=False,
                    action="deny",
                    reason=(
                        f"Path confinement violation on '{arg_name}': "
                        f"'{raw_path}' escapes sandbox root '{self._sandbox_root}'."
                    ),
                )
        return PolicyDecision(allowed=True)
