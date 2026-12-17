"""Supervisor-worker multi-agent delegation with shared trace spans and isolated policies."""

from __future__ import annotations

import uuid

from .runtime import Agent, AgentRunner
from .tools import ToolSpec, tool
from .trace import TraceRecorder
from .types import RunResult


class TeamOrchestrator:
    """Connects a supervisor Agent to specialist worker Agents via generated delegation tools."""

    def __init__(
        self,
        supervisor: Agent,
        workers: list[Agent] | tuple[Agent, ...],
        *,
        max_delegation_depth: int = 2,
    ) -> None:
        self.supervisor = supervisor
        self.workers = {worker.config.name: worker for worker in workers}
        self.max_delegation_depth = max_delegation_depth
        self._runner = AgentRunner()

    def run(self, prompt: str, *, recorder: TraceRecorder | None = None) -> RunResult:
        """Run the supervisor agent with synthesized `delegate_to_<worker>` tools."""
        shared_recorder = recorder or TraceRecorder()
        root_span_id = uuid.uuid4().hex[:12]

        # Build a fresh supervisor wrapper per run so delegation tools bind safely to this trace.
        delegation_tools: list[ToolSpec] = []
        depth_state = {"depth": 0}

        for worker_name, worker_agent in self.workers.items():
            delegation_tools.append(
                self._make_delegation_tool(
                    worker_name=worker_name,
                    worker_agent=worker_agent,
                    recorder=shared_recorder,
                    parent_span_id=root_span_id,
                    depth_state=depth_state,
                )
            )

        combined_tools = list(self.supervisor.registry.specs()) + delegation_tools
        ephemeral_supervisor = Agent(
            provider=self.supervisor.provider,
            tools=combined_tools,
            config=self.supervisor.config,
        )
        return self._runner.run(
            ephemeral_supervisor,
            prompt,
            recorder=shared_recorder,
            parent_span_id=root_span_id,
        )

    def _make_delegation_tool(
        self,
        *,
        worker_name: str,
        worker_agent: Agent,
        recorder: TraceRecorder,
        parent_span_id: str,
        depth_state: dict[str, int],
    ) -> ToolSpec:
        tool_name = f"delegate_to_{worker_name}"

        @tool(
            name=tool_name,
            description=f"Delegate a focused subtask to specialist agent '{worker_name}'.",
        )
        def _delegate(task: str) -> str:
            if depth_state["depth"] >= self.max_delegation_depth:
                return (
                    f"DELEGATION_BLOCKED: maximum delegation depth "
                    f"({self.max_delegation_depth}) reached."
                )
            depth_state["depth"] += 1
            try:
                worker_result = self._runner.run(
                    worker_agent,
                    task,
                    recorder=recorder,
                    parent_span_id=parent_span_id,
                )
                if worker_result.status != "completed":
                    return f"[{worker_name}:{worker_result.status}] {worker_result.error or worker_result.output}"
                return worker_result.output
            finally:
                depth_state["depth"] -= 1

        return getattr(_delegate, "__agentgate_tool__")
