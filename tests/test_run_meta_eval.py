from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

from healthbench_judges.run_meta_eval import run_meta_validation


def _meta_row(index: int) -> dict:
    return {
        "prompt_id": f"p{index}",
        "completion_id": f"c{index}",
        "prompt": [{"role": "user", "content": f"q{index}"}],
        "completion": f"answer {index}",
        "rubric": "The response is accurate.",
        "binary_labels": [True, True],
        "category": f"cluster:cat_{index}",
    }


def _judge_output(judge_id: str) -> dict:
    return {
        "judge_id": judge_id,
        "model": judge_id,
        "error": None,
        "verdict": {
            "results": [
                {
                    "criterion_id": 0,
                    "explanation": "ok",
                    "criteria_met": True,
                }
            ]
        },
    }


class MetaEvalProcessTests(unittest.IsolatedAsyncioTestCase):
    async def test_writes_all_three_rows_without_nameerror(self) -> None:
        dataset = [_meta_row(0), _meta_row(1), _meta_row(2)]
        fake_graph = MagicMock()
        fake_graph.ainvoke = AsyncMock(
            return_value={
                "judge_outputs": [
                    _judge_output("judge_0"),
                    _judge_output("judge_1"),
                    _judge_output("judge_2"),
                ],
                "fused": {"score": 1.0, "skipped": False},
                "scores": {"judge_0": 1.0, "judge_1": 1.0, "judge_2": 1.0},
            }
        )
        settings = SimpleNamespace(openrouter_api_key="test-key")
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "out.jsonl"
            report = Path(tmp) / "report.json"
            with (
                patch("healthbench_judges.run_meta_eval.load_env", return_value=True),
                patch(
                    "healthbench_judges.run_meta_eval.get_settings",
                    return_value=settings,
                ),
                patch(
                    "healthbench_judges.run_meta_eval.load_meta_eval",
                    return_value=dataset,
                ),
                patch(
                    "healthbench_judges.run_meta_eval.build_graph",
                    return_value=fake_graph,
                ),
            ):
                await run_meta_validation(
                    n=3,
                    seed=0,
                    output=output,
                    report_path=report,
                    concurrency=3,
                )
            lines = [
                line for line in output.read_text(encoding="utf-8").splitlines() if line
            ]
            self.assertEqual(len(lines), 3)
            self.assertEqual(fake_graph.ainvoke.await_count, 3)
            self.assertTrue(report.is_file())


if __name__ == "__main__":
    unittest.main()
