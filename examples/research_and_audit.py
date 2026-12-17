"""Example: running a guarded multi-agent workflow and exporting a JSONL trace + HTML report."""

from __future__ import annotations

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from agentgate import (
    Agent,
    AgentConfig,
    ModelResponse,
    PolicyConfig,
    ScriptedProvider,
    TeamOrchestrator,
    TokenUsage,
    ToolCall,
    TraceRecorder,
    create_workspace_tools,
    render_html_report,
)


def main() -> None:
    repo_root = Path(__file__).resolve().parents[1]

    researcher = Agent(
        provider=ScriptedProvider(
            [
                ModelResponse(
                    tool_calls=(
                        ToolCall(
                            id="c1",
                            name="read_file",
                            arguments={"path": "pyproject.toml", "start_line": 1, "end_line": 20},
                        ),
                    ),
                    usage=TokenUsage(prompt_tokens=80, completion_tokens=20),
                ),
                ModelResponse(
                    content="Confirmed package name `agentgate` in pyproject.toml.",
                    usage=TokenUsage(prompt_tokens=110, completion_tokens=15),
                ),
            ]
        ),
        tools=create_workspace_tools(repo_root),
        config=AgentConfig(
            name="researcher",
            policy=PolicyConfig(sandbox_root=repo_root, max_steps=5),
        ),
    )

    supervisor = Agent(
        provider=ScriptedProvider(
            [
                ModelResponse(
                    tool_calls=(
                        ToolCall(
                            id="s1",
                            name="delegate_to_researcher",
                            arguments={"task": "Verify package metadata in pyproject.toml"},
                        ),
                    ),
                    usage=TokenUsage(prompt_tokens=60, completion_tokens=16),
                ),
                ModelResponse(
                    content="Audit finished: pyproject.toml defines `agentgate`.",
                    usage=TokenUsage(prompt_tokens=95, completion_tokens=12),
                ),
            ]
        ),
        config=AgentConfig(name="supervisor"),
    )

    recorder = TraceRecorder()
    team = TeamOrchestrator(supervisor=supervisor, workers=[researcher])
    result = team.run("Check package metadata.", recorder=recorder)

    out_dir = repo_root / "artifacts"
    out_dir.mkdir(exist_ok=True)
    trace_path = recorder.save_jsonl(out_dir / "example_trace.jsonl")
    html_path = out_dir / "example_report.html"
    html_path.write_text(render_html_report(recorder.events), encoding="utf-8")

    print(f"Status: {result.status}")
    print(f"Output: {result.output}")
    print(f"Saved trace: {trace_path}")
    print(f"Saved report: {html_path}")


if __name__ == "__main__":
    main()
