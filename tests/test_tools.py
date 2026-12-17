"""Unit tests for tool schema generation, registry execution, and safe workspace tools."""

from __future__ import annotations

from pathlib import Path
import sys
import tempfile
from typing import Literal, Optional
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from agentgate.tools import ToolRegistry, create_workspace_tools, safe_eval_math, tool
from agentgate.types import ToolCall


class TestTools(unittest.TestCase):
    def test_schema_inference_types_and_literals(self) -> None:
        @tool(description="Search records with filters.")
        def search(
            query: str,
            limit: int = 10,
            mode: Literal["fast", "accurate"] = "fast",
            tags: Optional[list[str]] = None,
        ) -> str:
            return f"{query}:{limit}:{mode}:{tags}"

        registry = ToolRegistry([search])
        spec = registry.get("search")
        self.assertIsNotNone(spec)
        assert spec is not None
        props = spec.parameters["properties"]
        self.assertEqual(props["query"]["type"], "string")
        self.assertEqual(props["limit"]["type"], "integer")
        self.assertEqual(props["mode"]["enum"], ["fast", "accurate"])
        self.assertEqual(props["tags"]["type"], "array")
        self.assertEqual(spec.parameters["required"], ["query"])

    def test_registry_handles_missing_and_failing_tools(self) -> None:
        @tool()
        def explode(x: int) -> int:
            raise RuntimeError(f"boom {x}")

        registry = ToolRegistry([explode])
        missing = registry.execute(ToolCall(id="1", name="unknown", arguments={}))
        self.assertTrue(missing.is_error)
        self.assertIn("not registered", missing.output)

        failed = registry.execute(ToolCall(id="2", name="explode", arguments={"x": 5}))
        self.assertTrue(failed.is_error)
        self.assertIn("RuntimeError: boom 5", failed.output)

        with self.assertRaises(ValueError):
            registry.register(explode)

    def test_safe_eval_math(self) -> None:
        self.assertEqual(safe_eval_math("2 + 3 * (4 - 1)"), 11.0)
        self.assertEqual(safe_eval_math("-10 / 2"), -5.0)
        with self.assertRaises(ValueError):
            safe_eval_math("2 ** 5000")
        with self.assertRaises(ValueError):
            safe_eval_math("__import__('os').system('echo hi')")

    def test_workspace_tools_confine_paths(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "notes.txt").write_text("alpha\nbeta\ngamma\n", encoding="utf-8")
            registry = ToolRegistry(create_workspace_tools(root))

            listed = registry.execute(ToolCall(id="t1", name="list_files", arguments={}))
            self.assertFalse(listed.is_error)
            self.assertIn("notes.txt", listed.output)

            read_ok = registry.execute(
                ToolCall(id="t2", name="read_file", arguments={"path": "notes.txt", "start_line": 2, "end_line": 3})
            )
            self.assertFalse(read_ok.is_error)
            self.assertIn("2: beta", read_ok.output)

            read_escape = registry.execute(
                ToolCall(id="t3", name="read_file", arguments={"path": "../secret.txt"})
            )
            self.assertTrue(read_escape.is_error)
            self.assertIn("escapes workspace root", read_escape.output)


if __name__ == "__main__":
    unittest.main()
