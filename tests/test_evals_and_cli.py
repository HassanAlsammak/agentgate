"""Tests for EvalRunner, JSON eval suites, and the agentgate CLI commands."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from agentgate.cli import main as cli_main
from agentgate.evals import EvalRunner, EvalSuite


class TestEvalsAndCli(unittest.TestCase):
    def test_example_eval_suite_and_cli_commands(self) -> None:
        repo_root = Path(__file__).resolve().parents[1]
        suite_path = repo_root / "examples" / "eval_suite.json"
        suite = EvalSuite.from_json(suite_path)
        summary = EvalRunner().run_suite(suite, base_dir=repo_root)
        self.assertEqual(summary.failed, 0)
        self.assertGreaterEqual(summary.total, 2)

        with tempfile.TemporaryDirectory() as tmp:
            trace_out = Path(tmp) / "demo.jsonl"
            html_out = Path(tmp) / "demo.html"
            report_out = Path(tmp) / "rebuilt.html"

            self.assertEqual(
                cli_main(["demo", "--out", str(trace_out), "--html", str(html_out)]),
                0,
            )
            self.assertTrue(trace_out.is_file())
            self.assertTrue(html_out.is_file())

            self.assertEqual(cli_main(["inspect", str(trace_out)]), 0)
            self.assertEqual(cli_main(["report", str(trace_out), "--out", str(report_out)]), 0)
            self.assertTrue(report_out.is_file())

            self.assertEqual(
                cli_main(["diff", str(trace_out), str(trace_out), "--strict"]),
                0,
            )
            self.assertEqual(cli_main(["eval", str(suite_path)]), 0)

    def test_eval_detects_assertion_failure(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            bad_suite = Path(tmp) / "bad_eval.json"
            bad_suite.write_text(
                json.dumps(
                    {
                        "name": "failing-suite",
                        "cases": [
                            {
                                "name": "missing-substring",
                                "prompt": "Say hello",
                                "expected_contains": ["EXPECTED_TOKEN"],
                                "scripted_responses": [{"content": "hi there"}],
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )
            self.assertEqual(cli_main(["eval", str(bad_suite)]), 1)


if __name__ == "__main__":
    unittest.main()
