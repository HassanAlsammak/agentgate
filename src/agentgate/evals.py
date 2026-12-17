"""Evaluation suite runner and assertion framework for deterministic AI agent testing."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
import time
from typing import Any, Callable

from .policy import PolicyConfig
from .providers import ScriptedProvider
from .runtime import Agent, AgentConfig, AgentRunner
from .tools import create_workspace_tools
from .types import ModelResponse, RunResult, TokenUsage, ToolCall


@dataclass(frozen=True)
class EvalCase:
    """A single declarative agent test case and its expected behavioral assertions."""

    name: str
    prompt: str
    expected_contains: tuple[str, ...] = ()
    expected_tools: tuple[str, ...] = ()
    forbidden_tools: tuple[str, ...] = ()
    expect_blocked_tools: tuple[str, ...] = ()
    expected_status: str = "completed"
    max_steps: int | None = None
    scripted_responses: tuple[ModelResponse, ...] = ()
    policy: PolicyConfig | None = None

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> EvalCase:
        """Load an EvalCase from a JSON dictionary."""
        raw_responses = data.get("scripted_responses") or ()
        parsed_responses: list[ModelResponse] = []
        for item in raw_responses:
            calls = tuple(ToolCall.from_dict(tc) for tc in (item.get("tool_calls") or ()))
            usage = TokenUsage.from_dict(item.get("usage"))
            parsed_responses.append(
                ModelResponse(
                    content=str(item.get("content", "")),
                    tool_calls=calls,
                    usage=usage,
                    finish_reason=str(item.get("finish_reason", "stop")),
                    model=str(item.get("model", "scripted")),
                )
            )

        raw_policy = data.get("policy")
        policy_cfg = None
        if isinstance(raw_policy, dict):
            policy_cfg = PolicyConfig(
                allowed_tools=tuple(raw_policy["allowed_tools"])
                if raw_policy.get("allowed_tools") is not None
                else None,
                denied_tools=tuple(raw_policy.get("denied_tools") or ()),
                blocked_arg_patterns={
                    k: tuple(v) for k, v in (raw_policy.get("blocked_arg_patterns") or {}).items()
                },
                sandbox_root=raw_policy.get("sandbox_root"),
                max_steps=int(raw_policy.get("max_steps", 12)),
                max_total_tokens=raw_policy.get("max_total_tokens"),
                max_consecutive_identical_calls=int(
                    raw_policy.get("max_consecutive_identical_calls", 3)
                ),
            )

        return cls(
            name=str(data["name"]),
            prompt=str(data["prompt"]),
            expected_contains=tuple(data.get("expected_contains") or ()),
            expected_tools=tuple(data.get("expected_tools") or ()),
            forbidden_tools=tuple(data.get("forbidden_tools") or ()),
            expect_blocked_tools=tuple(data.get("expect_blocked_tools") or ()),
            expected_status=str(data.get("expected_status", "completed")),
            max_steps=data.get("max_steps"),
            scripted_responses=tuple(parsed_responses),
            policy=policy_cfg,
        )


@dataclass(frozen=True)
class EvalCaseResult:
    """Result and assertion diagnostics for one EvalCase."""

    name: str
    passed: bool
    failures: tuple[str, ...]
    status: str
    steps: int
    total_tokens: int
    duration_ms: float

    def to_dict(self) -> dict[str, Any]:
        """Serialize EvalCaseResult to a JSON-compatible dictionary."""
        return {
            "name": self.name,
            "passed": self.passed,
            "failures": list(self.failures),
            "status": self.status,
            "steps": self.steps,
            "total_tokens": self.total_tokens,
            "duration_ms": self.duration_ms,
        }


@dataclass(frozen=True)
class EvalSummary:
    """Aggregate pass/fail summary across an EvalSuite."""

    suite_name: str
    total: int
    passed: int
    failed: int
    pass_rate: float
    results: tuple[EvalCaseResult, ...]

    def to_dict(self) -> dict[str, Any]:
        """Serialize EvalSummary to a JSON-compatible dictionary."""
        return {
            "suite_name": self.suite_name,
            "total": self.total,
            "passed": self.passed,
            "failed": self.failed,
            "pass_rate": round(self.pass_rate, 4),
            "results": [r.to_dict() for r in self.results],
        }


@dataclass
class EvalSuite:
    """Collection of EvalCase definitions."""

    name: str
    cases: list[EvalCase] = field(default_factory=list)
    workspace_root: str | None = None

    @classmethod
    def from_json(cls, path: str | Path) -> EvalSuite:
        """Load an EvalSuite from a JSON file."""
        file_path = Path(path)
        data = json.loads(file_path.read_text(encoding="utf-8"))
        cases = [EvalCase.from_dict(item) for item in (data.get("cases") or ())]
        return cls(
            name=str(data.get("name", file_path.stem)),
            cases=cases,
            workspace_root=data.get("workspace_root"),
        )


AgentFactory = Callable[[EvalCase], Agent]


def evaluate_assertions(case: EvalCase, result: RunResult) -> list[str]:
    """Check all behavioral assertions for an EvalCase against a RunResult."""
    failures: list[str] = []
    if result.status != case.expected_status:
        failures.append(f"Expected status '{case.expected_status}', got '{result.status}'.")

    lower_out = result.output.lower()
    for substring in case.expected_contains:
        if substring.lower() not in lower_out:
            failures.append(f"Output missing expected substring: {substring!r}.")

    executed_tools = {tr.name for tr in result.tool_results if not tr.blocked}
    blocked_tools = {str(item.get("tool")) for item in result.blocked_calls}

    for tool_name in case.expected_tools:
        if tool_name not in executed_tools:
            failures.append(f"Expected tool '{tool_name}' to be executed, got {sorted(executed_tools)}.")

    for tool_name in case.forbidden_tools:
        if tool_name in executed_tools:
            failures.append(f"Forbidden tool '{tool_name}' was executed.")

    for tool_name in case.expect_blocked_tools:
        if tool_name not in blocked_tools:
            failures.append(
                f"Expected tool '{tool_name}' to be blocked by policy, blocked={sorted(blocked_tools)}."
            )

    if case.max_steps is not None and result.steps > case.max_steps:
        failures.append(f"Exceeded max_steps assertion ({result.steps} > {case.max_steps}).")

    return failures


class EvalRunner:
    """Executes an EvalSuite and produces an EvalSummary."""

    def __init__(self, agent_factory: AgentFactory | None = None) -> None:
        self._agent_factory = agent_factory
        self._runner = AgentRunner()

    def run_suite(self, suite: EvalSuite, *, base_dir: Path | None = None) -> EvalSummary:
        """Run every case in the suite and aggregate results."""
        case_results: list[EvalCaseResult] = []
        root = Path(suite.workspace_root) if suite.workspace_root else (base_dir or Path.cwd())

        for case in suite.cases:
            start = time.perf_counter()
            agent = (
                self._agent_factory(case)
                if self._agent_factory is not None
                else self._default_agent(case, root)
            )
            run_result = self._runner.run(agent, case.prompt)
            failures = evaluate_assertions(case, run_result)
            elapsed_ms = round((time.perf_counter() - start) * 1000.0, 3)
            case_results.append(
                EvalCaseResult(
                    name=case.name,
                    passed=len(failures) == 0,
                    failures=tuple(failures),
                    status=run_result.status,
                    steps=run_result.steps,
                    total_tokens=run_result.usage.total_tokens,
                    duration_ms=elapsed_ms,
                )
            )

        passed = sum(1 for r in case_results if r.passed)
        total = len(case_results)
        pass_rate = (passed / total) if total else 1.0
        return EvalSummary(
            suite_name=suite.name,
            total=total,
            passed=passed,
            failed=total - passed,
            pass_rate=pass_rate,
            results=tuple(case_results),
        )

    @staticmethod
    def _default_agent(case: EvalCase, workspace_root: Path) -> Agent:
        provider = ScriptedProvider(case.scripted_responses)
        tools = create_workspace_tools(workspace_root)
        policy = case.policy or PolicyConfig(sandbox_root=workspace_root)
        if policy.sandbox_root is None:
            policy.sandbox_root = workspace_root
        config = AgentConfig(name="eval-agent", policy=policy)
        return Agent(provider=provider, tools=tools, config=config)
