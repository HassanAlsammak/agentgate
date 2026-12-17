"""Tool definition decorator, JSON Schema inference, registry, and safe built-in workspace tools."""

from __future__ import annotations

import ast
from dataclasses import dataclass
import inspect
import json
import operator
from pathlib import Path
import time
from typing import Any, Callable, Literal, Union, get_args, get_origin, get_type_hints

from .types import ToolCall, ToolResult

_PRIMITIVE_SCHEMA_MAP: dict[Any, dict[str, Any]] = {
    str: {"type": "string"},
    int: {"type": "integer"},
    float: {"type": "number"},
    bool: {"type": "boolean"},
    list: {"type": "array"},
    dict: {"type": "object"},
}


def _annotation_to_schema(annotation: Any) -> dict[str, Any]:
    """Convert a Python type annotation into a JSON Schema fragment."""
    if annotation is inspect.Parameter.empty or annotation is Any:
        return {"type": "string"}
    if annotation in _PRIMITIVE_SCHEMA_MAP:
        return dict(_PRIMITIVE_SCHEMA_MAP[annotation])

    origin = get_origin(annotation)
    args = get_args(annotation)

    if origin is Literal:
        values = list(args)
        schema: dict[str, Any] = {"enum": values}
        if values and all(isinstance(v, str) for v in values):
            schema["type"] = "string"
        elif values and all(isinstance(v, int) and not isinstance(v, bool) for v in values):
            schema["type"] = "integer"
        return schema

    if origin in (list, tuple, set):
        item_schema = _annotation_to_schema(args[0]) if args else {"type": "string"}
        return {"type": "array", "items": item_schema}

    if origin is dict:
        return {"type": "object"}

    # Handle Optional[T] / T | None
    if origin is Union or str(origin) == "types.UnionType":
        non_none = [arg for arg in args if arg is not type(None)]
        if len(non_none) == 1:
            return _annotation_to_schema(non_none[0])

    return {"type": "string"}


def build_parameters_schema(fn: Callable[..., Any]) -> dict[str, Any]:
    """Infer an OpenAI/Gemini-compatible JSON Schema object from function parameters."""
    signature = inspect.signature(fn)
    try:
        hints = get_type_hints(fn)
    except Exception:
        hints = {}

    properties: dict[str, Any] = {}
    required: list[str] = []

    for param_name, param in signature.parameters.items():
        if param.kind in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD):
            continue
        annotation = hints.get(param_name, param.annotation)
        prop_schema = _annotation_to_schema(annotation)
        if param.default is not inspect.Parameter.empty and param.default is not None:
            prop_schema["default"] = param.default
        else:
            if param.default is inspect.Parameter.empty:
                required.append(param_name)
        properties[param_name] = prop_schema

    schema: dict[str, Any] = {
        "type": "object",
        "properties": properties,
        "additionalProperties": False,
    }
    if required:
        schema["required"] = required
    return schema


@dataclass(frozen=True)
class ToolSpec:
    """Registered callable tool with inferred JSON Schema and metadata."""

    name: str
    description: str
    parameters: dict[str, Any]
    fn: Callable[..., Any]
    read_only: bool = False
    tags: tuple[str, ...] = ()

    def to_openai_definition(self) -> dict[str, Any]:
        """Return OpenAI tool/function definition format."""
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }

    def to_gemini_declaration(self) -> dict[str, Any]:
        """Return Gemini functionDeclarations entry format."""
        return {
            "name": self.name,
            "description": self.description,
            "parameters": self.parameters,
        }


def tool(
    name: str | None = None,
    description: str | None = None,
    *,
    read_only: bool = False,
    tags: tuple[str, ...] = (),
) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    """Decorator attaching a ToolSpec to a Python function."""

    def decorator(fn: Callable[..., Any]) -> Callable[..., Any]:
        tool_name = name or fn.__name__
        doc = (description or inspect.getdoc(fn) or f"Invoke {tool_name}").strip()
        spec = ToolSpec(
            name=tool_name,
            description=doc,
            parameters=build_parameters_schema(fn),
            fn=fn,
            read_only=read_only,
            tags=tags,
        )
        setattr(fn, "__agentgate_tool__", spec)
        return fn

    return decorator


def extract_tool_spec(item: ToolSpec | Callable[..., Any]) -> ToolSpec:
    """Extract or synthesize a ToolSpec from a decorated function or plain callable."""
    if isinstance(item, ToolSpec):
        return item
    attached = getattr(item, "__agentgate_tool__", None)
    if isinstance(attached, ToolSpec):
        return attached
    doc = (inspect.getdoc(item) or f"Invoke {item.__name__}").strip()
    return ToolSpec(
        name=item.__name__,
        description=doc,
        parameters=build_parameters_schema(item),
        fn=item,
    )


class ToolRegistry:
    """Container managing available tools and safe invocation."""

    def __init__(self, tools: list[ToolSpec | Callable[..., Any]] | tuple[ToolSpec | Callable[..., Any], ...] = ()) -> None:
        self._tools: dict[str, ToolSpec] = {}
        for item in tools:
            self.register(item)

    def register(self, item: ToolSpec | Callable[..., Any]) -> ToolSpec:
        """Register a tool callable or ToolSpec; raises on duplicate names."""
        spec = extract_tool_spec(item)
        if spec.name in self._tools:
            raise ValueError(f"Duplicate tool name: {spec.name}")
        self._tools[spec.name] = spec
        return spec

    def get(self, name: str) -> ToolSpec | None:
        """Return the registered ToolSpec by name, or None if missing."""
        return self._tools.get(name)

    def specs(self) -> list[ToolSpec]:
        """Return all registered ToolSpecs in registration order."""
        return list(self._tools.values())

    def names(self) -> list[str]:
        """Return registered tool names."""
        return list(self._tools.keys())

    def execute(self, call: ToolCall) -> ToolResult:
        """Execute a registered tool call safely and capture timing + errors."""
        start = time.perf_counter()
        spec = self._tools.get(call.name)
        if spec is None:
            elapsed = (time.perf_counter() - start) * 1000.0
            return ToolResult(
                call_id=call.id,
                name=call.name,
                output=f"Tool '{call.name}' is not registered.",
                is_error=True,
                duration_ms=round(elapsed, 3),
            )

        try:
            raw_output = spec.fn(**call.arguments)
            if isinstance(raw_output, str):
                text = raw_output
            else:
                text = json.dumps(raw_output, ensure_ascii=False, indent=2, default=str)
            elapsed = (time.perf_counter() - start) * 1000.0
            return ToolResult(
                call_id=call.id,
                name=call.name,
                output=text,
                is_error=False,
                duration_ms=round(elapsed, 3),
            )
        except Exception as exc:
            elapsed = (time.perf_counter() - start) * 1000.0
            return ToolResult(
                call_id=call.id,
                name=call.name,
                output=f"{type(exc).__name__}: {exc}",
                is_error=True,
                duration_ms=round(elapsed, 3),
            )


_BINARY_OPS: dict[type[ast.operator], Callable[[float, float], float]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}

_UNARY_OPS: dict[type[ast.unaryop], Callable[[float], float]] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}


def safe_eval_math(expression: str) -> float:
    """Safely evaluate basic arithmetic expressions via Python AST without eval()."""
    node = ast.parse(expression, mode="eval").body

    def _eval(expr: ast.AST) -> float:
        if isinstance(expr, ast.Constant) and isinstance(expr.value, (int, float)) and not isinstance(expr.value, bool):
            return float(expr.value)
        if isinstance(expr, ast.UnaryOp) and type(expr.op) in _UNARY_OPS:
            return _UNARY_OPS[type(expr.op)](_eval(expr.operand))
        if isinstance(expr, ast.BinOp) and type(expr.op) in _BINARY_OPS:
            if isinstance(expr.op, ast.Pow):
                exponent = _eval(expr.right)
                if abs(exponent) > 1000:
                    raise ValueError("Exponent magnitude exceeds safe limit (1000)")
            return _BINARY_OPS[type(expr.op)](_eval(expr.left), _eval(expr.right))
        raise ValueError(f"Unsupported arithmetic construct: {type(expr).__name__}")

    return _eval(node)


def create_workspace_tools(root_dir: str | Path) -> list[ToolSpec]:
    """Create read-only workspace inspection tools confined to root_dir."""
    root = Path(root_dir).resolve()

    def _resolve_inside(relative_path: str) -> Path:
        candidate = (root / relative_path).resolve()
        if not candidate.is_relative_to(root):
            raise PermissionError(f"Path '{relative_path}' escapes workspace root")
        return candidate

    @tool(name="list_files", description="List files inside a workspace directory.", read_only=True)
    def list_files(path: str = ".", limit: int = 100) -> list[str]:
        target = _resolve_inside(path)
        if not target.exists():
            raise FileNotFoundError(f"Directory not found: {path}")
        if not target.is_dir():
            raise NotADirectoryError(f"Not a directory: {path}")
        entries: list[str] = []
        for item in sorted(target.rglob("*")):
            if item.is_file():
                entries.append(item.relative_to(root).as_posix())
                if len(entries) >= max(1, limit):
                    break
        return entries

    @tool(name="read_file", description="Read UTF-8 text lines from a file inside the workspace.", read_only=True)
    def read_file(path: str, start_line: int = 1, end_line: int = 200) -> str:
        target = _resolve_inside(path)
        if not target.is_file():
            raise FileNotFoundError(f"File not found: {path}")
        lines = target.read_text(encoding="utf-8", errors="replace").splitlines()
        start_idx = max(0, start_line - 1)
        end_idx = min(len(lines), max(start_idx, end_line))
        numbered = [f"{idx + 1}: {lines[idx]}" for idx in range(start_idx, end_idx)]
        return "\n".join(numbered)

    @tool(name="search_text", description="Search for a substring across workspace files.", read_only=True)
    def search_text(query: str, path: str = ".", max_matches: int = 30) -> list[dict[str, Any]]:
        target = _resolve_inside(path)
        if not query:
            raise ValueError("Search query must not be empty")
        matches: list[dict[str, Any]] = []
        files = [target] if target.is_file() else sorted(p for p in target.rglob("*") if p.is_file())
        for file_path in files:
            try:
                content = file_path.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue
            for line_no, line in enumerate(content.splitlines(), start=1):
                if query in line:
                    matches.append(
                        {
                            "file": file_path.relative_to(root).as_posix(),
                            "line": line_no,
                            "text": line.strip()[:200],
                        }
                    )
                    if len(matches) >= max(1, max_matches):
                        return matches
        return matches

    @tool(name="calculate", description="Safely evaluate an arithmetic expression.", read_only=True)
    def calculate(expression: str) -> str:
        value = safe_eval_math(expression)
        if value.is_integer():
            return str(int(value))
        return f"{value:.6g}"

    return [
        extract_tool_spec(list_files),
        extract_tool_spec(read_file),
        extract_tool_spec(search_text),
        extract_tool_spec(calculate),
    ]
