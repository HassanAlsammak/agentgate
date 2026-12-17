"""JSONL trace persistence, trace diffing, and standalone HTML report rendering."""

from __future__ import annotations

from datetime import datetime, timezone
import html
import json
from pathlib import Path
from typing import Any

from .types import TraceEvent


class TraceRecorder:
    """Records structured execution events in memory and persists them as JSONL."""

    def __init__(self) -> None:
        self.events: list[TraceEvent] = []

    def record(
        self,
        event_type: str,
        *,
        agent: str,
        span_id: str,
        parent_span_id: str | None = None,
        payload: dict[str, Any] | None = None,
    ) -> TraceEvent:
        """Append a new TraceEvent with monotonic sequence number and UTC timestamp."""
        event = TraceEvent(
            seq=len(self.events) + 1,
            timestamp=datetime.now(timezone.utc).isoformat(),
            event_type=event_type,
            agent=agent,
            span_id=span_id,
            parent_span_id=parent_span_id,
            payload=dict(payload or {}),
        )
        self.events.append(event)
        return event

    def save_jsonl(self, path: str | Path) -> Path:
        """Write all recorded trace events to a JSONL file."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("w", encoding="utf-8") as handle:
            for event in self.events:
                handle.write(json.dumps(event.to_dict(), ensure_ascii=False) + "\n")
        return target

    @staticmethod
    def load_jsonl(path: str | Path) -> list[TraceEvent]:
        """Load TraceEvent objects from a JSONL file."""
        events: list[TraceEvent] = []
        with Path(path).open("r", encoding="utf-8") as handle:
            for line in handle:
                stripped = line.strip()
                if stripped:
                    events.append(TraceEvent.from_dict(json.loads(stripped)))
        return events


def summarize_trace(events: list[TraceEvent]) -> dict[str, Any]:
    """Compute high-level telemetry metrics from a list of TraceEvents."""
    agents: list[str] = []
    tool_calls: list[str] = []
    blocked_tools: list[str] = []
    llm_turns = 0
    total_tokens = 0
    final_output = ""
    final_status = "unknown"

    for event in events:
        if event.agent not in agents:
            agents.append(event.agent)
        if event.event_type == "llm_response":
            llm_turns += 1
            usage = (event.payload.get("response") or {}).get("usage") or {}
            total_tokens += int(usage.get("total_tokens", 0))
        elif event.event_type == "tool_call":
            call = event.payload.get("call") or {}
            tool_calls.append(str(call.get("name", "")))
        elif event.event_type == "policy_block":
            tool_name = str(event.payload.get("tool") or event.payload.get("stage") or "unknown")
            blocked_tools.append(tool_name)
        elif event.event_type == "run_end" and event.parent_span_id is None or (
            event.event_type == "run_end" and event.agent == (agents[0] if agents else event.agent)
        ):
            final_status = str(event.payload.get("status", final_status))
            if "output" in event.payload:
                final_output = str(event.payload["output"])

    return {
        "event_count": len(events),
        "agents": agents,
        "llm_turns": llm_turns,
        "tool_calls": tool_calls,
        "blocked_tools": blocked_tools,
        "total_tokens": total_tokens,
        "status": final_status,
        "final_output": final_output,
    }


def compare_traces(
    baseline: list[TraceEvent],
    candidate: list[TraceEvent],
) -> dict[str, Any]:
    """Compare two execution traces to detect behavior, tool, or token regressions."""
    base_summary = summarize_trace(baseline)
    cand_summary = summarize_trace(candidate)

    return {
        "baseline": base_summary,
        "candidate": cand_summary,
        "deltas": {
            "llm_turns_delta": cand_summary["llm_turns"] - base_summary["llm_turns"],
            "tokens_delta": cand_summary["total_tokens"] - base_summary["total_tokens"],
            "tool_sequence_changed": base_summary["tool_calls"] != cand_summary["tool_calls"],
            "blocked_changed": base_summary["blocked_tools"] != cand_summary["blocked_tools"],
            "output_changed": base_summary["final_output"] != cand_summary["final_output"],
            "status_changed": base_summary["status"] != cand_summary["status"],
        },
    }


_BADGE_COLORS: dict[str, str] = {
    "run_start": "#38bdf8",
    "llm_request": "#818cf8",
    "llm_response": "#a78bfa",
    "tool_call": "#22d3ee",
    "tool_result": "#34d399",
    "policy_block": "#f87171",
    "run_end": "#4ade80",
    "run_error": "#ef4444",
}


def render_html_report(events: list[TraceEvent], title: str = "agentgate Execution Trace") -> str:
    """Render a self-contained dark-mode HTML timeline report for a trace."""
    summary = summarize_trace(events)
    rows_html: list[str] = []

    for ev in events:
        color = _BADGE_COLORS.get(ev.event_type, "#94a3b8")
        payload_pretty = html.escape(json.dumps(ev.payload, indent=2, ensure_ascii=False))
        parent_label = f" &larr; {html.escape(ev.parent_span_id)}" if ev.parent_span_id else ""
        rows_html.append(
            f"""
            <div class="event-card" style="border-left: 4px solid {color};">
              <div class="event-header">
                <span class="seq">#{ev.seq}</span>
                <span class="badge" style="background:{color}22; color:{color}; border:1px solid {color}55;">{html.escape(ev.event_type)}</span>
                <span class="agent">{html.escape(ev.agent)}</span>
                <span class="span">span:{html.escape(ev.span_id)}{parent_label}</span>
                <span class="ts">{html.escape(ev.timestamp)}</span>
              </div>
              <details>
                <summary>Payload details</summary>
                <pre>{payload_pretty}</pre>
              </details>
            </div>
            """
        )

    cards_joined = "\n".join(rows_html)
    safe_title = html.escape(title)
    safe_output = html.escape(summary["final_output"] or "(no final text output)")

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>{safe_title}</title>
  <style>
    body {{
      margin: 0;
      padding: 28px;
      background: #0b1120;
      color: #e2e8f0;
      font-family: ui-sans-serif, system-ui, -apple-system, Segoe UI, Roboto, sans-serif;
    }}
    .container {{ max-width: 1020px; margin: 0 auto; }}
    h1 {{ margin: 0 0 18px; font-size: 24px; color: #f8fafc; }}
    .metrics {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(160px, 1fr));
      gap: 12px;
      margin-bottom: 22px;
    }}
    .metric {{
      background: #111827;
      border: 1px solid #1e293b;
      border-radius: 10px;
      padding: 12px 14px;
    }}
    .metric .label {{ font-size: 12px; color: #94a3b8; text-transform: uppercase; }}
    .metric .val {{ font-size: 20px; font-weight: 700; margin-top: 4px; color: #f8fafc; }}
    .final-box {{
      background: #0f172a;
      border: 1px solid #1e293b;
      border-radius: 10px;
      padding: 14px 16px;
      margin-bottom: 22px;
    }}
    .final-box h2 {{ margin: 0 0 8px; font-size: 14px; color: #94a3b8; text-transform: uppercase; }}
    .final-box pre {{ margin: 0; white-space: pre-wrap; color: #e2e8f0; font-size: 13px; }}
    .event-card {{
      background: #111827;
      border: 1px solid #1e293b;
      border-radius: 8px;
      padding: 10px 14px;
      margin-bottom: 10px;
    }}
    .event-header {{
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      gap: 10px;
      font-size: 13px;
    }}
    .seq {{ color: #64748b; font-family: monospace; }}
    .badge {{
      padding: 2px 8px;
      border-radius: 999px;
      font-size: 12px;
      font-weight: 600;
    }}
    .agent {{ font-weight: 600; color: #f1f5f9; }}
    .span {{ font-family: monospace; font-size: 12px; color: #94a3b8; }}
    .ts {{ margin-left: auto; font-size: 11px; color: #64748b; font-family: monospace; }}
    details {{ margin-top: 8px; }}
    summary {{ cursor: pointer; font-size: 12px; color: #94a3b8; }}
    pre {{
      background: #020617;
      border: 1px solid #1e293b;
      border-radius: 6px;
      padding: 10px;
      overflow-x: auto;
      font-size: 12px;
      color: #cbd5e1;
    }}
  </style>
</head>
<body>
  <div class="container">
    <h1>{safe_title}</h1>
    <div class="metrics">
      <div class="metric"><div class="label">Status</div><div class="val">{html.escape(summary["status"])}</div></div>
      <div class="metric"><div class="label">Agents</div><div class="val">{len(summary["agents"])}</div></div>
      <div class="metric"><div class="label">LLM Turns</div><div class="val">{summary["llm_turns"]}</div></div>
      <div class="metric"><div class="label">Tool Calls</div><div class="val">{len(summary["tool_calls"])}</div></div>
      <div class="metric"><div class="label">Policy Blocks</div><div class="val">{len(summary["blocked_tools"])}</div></div>
      <div class="metric"><div class="label">Total Tokens</div><div class="val">{summary["total_tokens"]}</div></div>
    </div>
    <div class="final-box">
      <h2>Final Output</h2>
      <pre>{safe_output}</pre>
    </div>
    {cards_joined}
  </div>
</body>
</html>
"""
