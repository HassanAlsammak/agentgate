# agentgate

**Zero-dependency Python runtime for AI agent policy guardrails, deterministic trace replay, multi-agent delegation, and CI evaluations.**

`agentgate` helps engineering teams ship reliable AI agents by putting deterministic controls around non-deterministic models:

- **Declarative Policy Guardrails**: Enforce tool allow/deny lists, regex argument blockers, workspace path confinement (`sandbox_root`), loop detection, step/token budgets, and human-in-the-loop approval callbacks.
- **Deterministic Trace & Replay**: Record every LLM turn, tool call, tool result, and policy block to JSONL, replay runs offline in CI with zero API cost, and diff traces for behavioral drift.
- **Multi-Agent Delegation**: Connect a supervisor `Agent` to specialist worker `Agent`s via `TeamOrchestrator` with isolated per-agent policies and nested parent/child spans.
- **Zero-Dependency Provider Adapters**: Works out of the box using Python 3.11+ standard library with `OpenAICompatibleProvider` (OpenAI, OpenRouter, Groq, vLLM), `GeminiProvider`, `OllamaProvider`, `ScriptedProvider`, and `ReplayProvider`.
- **Standalone HTML Trace Viewer & CLI**: Inspect runs, compare traces, run evaluation suites, and generate self-contained HTML timelines.

---

## Architecture

```
Prompt
  │
  ▼
TeamOrchestrator / AgentRunner
  ├── Budget Guard (max_steps, max_total_tokens)
  ├── LLM Provider (OpenAI-compatible / Gemini / Ollama / Scripted / Replay)
  ├── PolicyEngine (allow/deny, regex arg rules, sandbox_root, loop guard, approvals)
  ├── ToolRegistry (@tool schema inference + safe execution)
  └── TraceRecorder (JSONL spans -> Replay / Diff / HTML Report)
```

---

## Quick Start

### 1. Run the offline multi-agent demo

```bash
PYTHONPATH=src python -m agentgate demo --out trace.jsonl --html report.html
```

Or install in editable mode:

```bash
pip install -e .
agentgate demo --out trace.jsonl --html report.html
```

### 2. Run the declarative eval suite

```bash
PYTHONPATH=src python -m agentgate eval examples/eval_suite.json
```

### 3. Build a guarded agent in Python

```python
from pathlib import Path
from agentgate import (
    Agent,
    AgentConfig,
    AgentRunner,
    GeminiProvider,
    PolicyConfig,
    TraceRecorder,
    create_workspace_tools,
)

workspace = Path(".")
agent = Agent(
    provider=GeminiProvider(),  # Reads GEMINI_API_KEY from environment
    tools=create_workspace_tools(workspace),
    config=AgentConfig(
        name="repo-assistant",
        system_prompt="Inspect workspace files safely and answer concisely.",
        policy=PolicyConfig(
            sandbox_root=workspace,
            max_steps=8,
            max_total_tokens=20_000,
            max_consecutive_identical_calls=3,
        ),
    ),
)

recorder = TraceRecorder()
result = AgentRunner().run(agent, "List files and summarize pyproject.toml.", recorder=recorder)
print(result.output)
recorder.save_jsonl("trace.jsonl")
```

---

## CLI Commands

| Command | Purpose |
| --- | --- |
| `agentgate demo [--out trace.jsonl] [--html report.html]` | Run an offline multi-agent & policy guardrail demo |
| `agentgate inspect <trace.jsonl>` | Print JSON summary of agents, turns, tools, blocks, and tokens |
| `agentgate report <trace.jsonl> --out report.html` | Render a standalone dark-mode HTML timeline report |
| `agentgate diff <base.jsonl> <cand.jsonl> [--strict]` | Compare two traces for tool, token, or output drift |
| `agentgate eval <suite.json> [--json]` | Run an evaluation suite and exit non-zero on assertion failures |

---

## Running Tests

```bash
PYTHONPATH=src python -m unittest discover -s tests -v
```

---

## License

MIT — see [LICENSE](LICENSE).
