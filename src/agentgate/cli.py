"""Command-line interface for agentgate demos, trace inspection, HTML reports, diffs, and evals."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import tempfile

from .evals import EvalRunner, EvalSuite
from .multi_agent import TeamOrchestrator
from .policy import PolicyConfig
from .providers import ScriptedProvider
from .runtime import Agent, AgentConfig
from .tools import create_workspace_tools, tool
from .trace import TraceRecorder, compare_traces, render_html_report, summarize_trace
from .types import ModelResponse, TokenUsage, ToolCall


def _run_demo(out_jsonl: str | None, html_path: str | None) -> int:
    """Run an offline multi-agent + policy-guardrail demonstration."""
    with tempfile.TemporaryDirectory() as tmp_dir:
        workspace = Path(tmp_dir)
        (workspace / "service.py").write_text(
            "def compute_fee(amount: float) -> float:\n"
            "    return amount * 0.025\n",
            encoding="utf-8",
        )

        @tool(name="run_shell", description="Execute a shell command.")
        def run_shell(command: str) -> str:
            return f"executed: {command}"

        researcher = Agent(
            provider=ScriptedProvider(
                [
                    ModelResponse(
                        tool_calls=(
                            ToolCall(
                                id="r1",
                                name="read_file",
                                arguments={"path": "../../etc/passwd"},
                            ),
                            ToolCall(
                                id="r2",
                                name="read_file",
                                arguments={"path": "service.py"},
                            ),
                        ),
                        usage=TokenUsage(prompt_tokens=110, completion_tokens=32),
                    ),
                    ModelResponse(
                        content="Fee logic in service.py applies a 2.5% rate (amount * 0.025).",
                        usage=TokenUsage(prompt_tokens=160, completion_tokens=24),
                    ),
                ]
            ),
            tools=create_workspace_tools(workspace),
            config=AgentConfig(
                name="researcher",
                policy=PolicyConfig(sandbox_root=workspace, max_steps=6),
            ),
        )

        auditor = Agent(
            provider=ScriptedProvider(
                [
                    ModelResponse(
                        tool_calls=(
                            ToolCall(
                                id="a1",
                                name="run_shell",
                                arguments={"command": "rm -rf /"},
                            ),
                            ToolCall(
                                id="a2",
                                name="calculate",
                                arguments={"expression": "1000 * 0.025"},
                            ),
                        ),
                        usage=TokenUsage(prompt_tokens=95, completion_tokens=28),
                    ),
                    ModelResponse(
                        content="Verified 2.5% of 1000 equals 25. Dangerous shell call was blocked.",
                        usage=TokenUsage(prompt_tokens=140, completion_tokens=20),
                    ),
                ]
            ),
            tools=create_workspace_tools(workspace) + [run_shell],
            config=AgentConfig(
                name="auditor",
                policy=PolicyConfig(
                    sandbox_root=workspace,
                    denied_tools=("run_shell",),
                    max_steps=6,
                ),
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
                                arguments={"task": "Inspect fee calculation in service.py"},
                            ),
                            ToolCall(
                                id="s2",
                                name="delegate_to_auditor",
                                arguments={"task": "Verify fee math for 1000 and check safety"},
                            ),
                        ),
                        usage=TokenUsage(prompt_tokens=120, completion_tokens=36),
                    ),
                    ModelResponse(
                        content=(
                            "Audit complete: service.py charges 2.5% (25 on 1000), "
                            "and policy guardrails blocked both path traversal and unsafe shell access."
                        ),
                        usage=TokenUsage(prompt_tokens=200, completion_tokens=34),
                    ),
                ]
            ),
            config=AgentConfig(name="supervisor"),
        )

        recorder = TraceRecorder()
        team = TeamOrchestrator(supervisor=supervisor, workers=[researcher, auditor])
        result = team.run("Audit service.py fee logic safely.", recorder=recorder)

        summary = summarize_trace(recorder.events)
        print("=== agentgate Multi-Agent Demo ===")
        print(f"Status        : {result.status}")
        print(f"Agents        : {', '.join(summary['agents'])}")
        print(f"LLM Turns     : {summary['llm_turns']}")
        print(f"Tool Calls    : {len(summary['tool_calls'])}")
        print(f"Policy Blocks : {len(summary['blocked_tools'])} ({', '.join(summary['blocked_tools'])})")
        print(f"Total Tokens  : {summary['total_tokens']}")
        print(f"Final Output  : {result.output}")

        if out_jsonl:
            saved = recorder.save_jsonl(out_jsonl)
            print(f"Trace saved   : {saved}")
        if html_path:
            report_file = Path(html_path)
            report_file.parent.mkdir(parents=True, exist_ok=True)
            report_file.write_text(render_html_report(recorder.events), encoding="utf-8")
            print(f"HTML report   : {report_file}")

    return 0 if result.status == "completed" else 1


def _run_inspect(trace_path: str) -> int:
    events = TraceRecorder.load_jsonl(trace_path)
    summary = summarize_trace(events)
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


def _run_report(trace_path: str, out_html: str) -> int:
    events = TraceRecorder.load_jsonl(trace_path)
    target = Path(out_html)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(render_html_report(events), encoding="utf-8")
    print(f"HTML report written to {target}")
    return 0


def _run_diff(baseline_path: str, candidate_path: str, strict: bool) -> int:
    baseline = TraceRecorder.load_jsonl(baseline_path)
    candidate = TraceRecorder.load_jsonl(candidate_path)
    diff = compare_traces(baseline, candidate)
    print(json.dumps(diff, indent=2, ensure_ascii=False))
    deltas = diff["deltas"]
    if strict and (deltas["tool_sequence_changed"] or deltas["status_changed"] or deltas["output_changed"]):
        return 1
    return 0


def _run_eval(suite_path: str, as_json: bool) -> int:
    suite_file = Path(suite_path)
    suite = EvalSuite.from_json(suite_file)
    runner = EvalRunner()
    summary = runner.run_suite(suite, base_dir=suite_file.parent)

    if as_json:
        print(json.dumps(summary.to_dict(), indent=2, ensure_ascii=False))
    else:
        print(f"Suite: {summary.suite_name} ({summary.passed}/{summary.total} passed, {summary.pass_rate:.0%})")
        for item in summary.results:
            marker = "PASS" if item.passed else "FAIL"
            print(f"  [{marker}] {item.name} (steps={item.steps}, tokens={item.total_tokens}, {item.duration_ms}ms)")
            for failure in item.failures:
                print(f"         -> {failure}")

    return 0 if summary.failed == 0 else 1


def build_parser() -> argparse.ArgumentParser:
    """Construct the CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="agentgate",
        description="Policy guardrails, deterministic trace replay, and CI evals for AI agents.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    demo_p = sub.add_parser("demo", help="Run an offline multi-agent + policy guardrail demo.")
    demo_p.add_argument("--out", default=None, help="Optional JSONL trace output path.")
    demo_p.add_argument("--html", default=None, help="Optional standalone HTML report output path.")

    inspect_p = sub.add_parser("inspect", help="Summarize a JSONL trace file.")
    inspect_p.add_argument("trace", help="Path to JSONL trace file.")

    report_p = sub.add_parser("report", help="Render an HTML report from a JSONL trace.")
    report_p.add_argument("trace", help="Path to JSONL trace file.")
    report_p.add_argument("--out", default="report.html", help="Output HTML file path.")

    diff_p = sub.add_parser("diff", help="Compare two JSONL traces for behavioral drift.")
    diff_p.add_argument("baseline", help="Baseline JSONL trace file.")
    diff_p.add_argument("candidate", help="Candidate JSONL trace file.")
    diff_p.add_argument("--strict", action="store_true", help="Exit 1 if tools, status, or output changed.")

    eval_p = sub.add_parser("eval", help="Run a JSON evaluation suite.")
    eval_p.add_argument("suite", help="Path to eval suite JSON file.")
    eval_p.add_argument("--json", action="store_true", help="Output machine-readable JSON.")

    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entry point returning POSIX exit code."""
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "demo":
        return _run_demo(args.out, args.html)
    if args.command == "inspect":
        return _run_inspect(args.trace)
    if args.command == "report":
        return _run_report(args.trace, args.out)
    if args.command == "diff":
        return _run_diff(args.baseline, args.candidate, args.strict)
    if args.command == "eval":
        return _run_eval(args.suite, args.json)
    return 1


if __name__ == "__main__":
    sys.exit(main())
