from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from healthbench_judges.exam import (
    SKIP_MISSING_HEALTHBENCH,
    SKIP_MISSING_META,
    lookup_exam_item,
)
from healthbench_judges.judge_modes import compare_judge_outputs, summarize_mode_comparisons
from healthbench_judges.run_exam import summarize_exam_rows, write_clinical_adequacy
from healthbench_judges.schemas import ChatTurn, HealthBenchExample, RubricItem


def _example(prompt_id: str = "p1") -> HealthBenchExample:
    return HealthBenchExample(
        prompt_id=prompt_id,
        prompt=[ChatTurn(role="user", content="hi")],
        rubrics=[RubricItem(criterion="c", points=1.0)],
    )


class ExamLookupTests(unittest.TestCase):
    def test_missing_meta_is_explicit(self) -> None:
        lookup = lookup_exam_item(3, {}, {})
        self.assertEqual(lookup.skip_reason, SKIP_MISSING_META)
        self.assertIsNone(lookup.example)

    def test_missing_healthbench_example_is_explicit(self) -> None:
        lookup = lookup_exam_item(
            3,
            {3: {"id": 3, "prompt_id": "missing", "theme": "hedging"}},
            {"p1": _example()},
        )
        self.assertEqual(lookup.skip_reason, SKIP_MISSING_HEALTHBENCH)
        self.assertEqual(lookup.prompt_id, "missing")

    def test_found_example(self) -> None:
        example = _example("p1")
        lookup = lookup_exam_item(
            1,
            {1: {"id": 1, "prompt_id": "p1", "theme": "hedging"}},
            {"p1": example},
        )
        self.assertIsNone(lookup.skip_reason)
        self.assertIs(lookup.example, example)


class ExamSummaryTests(unittest.TestCase):
    def test_compact_file_is_sorted_and_null_on_skip(self) -> None:
        rows = [
            {"id": 2, "fused_score": 0.5, "fused": {}, "judge_outputs": []},
            {
                "id": 1,
                "fused_score": None,
                "fused": {"skip_reason": "missing_meta"},
                "judge_outputs": [],
            },
        ]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "clinical_adequacy.jsonl"
            write_clinical_adequacy(rows, path)
            summary = summarize_exam_rows(rows)
            self.assertEqual(summary["n_scored"], 1)
            self.assertEqual(summary["skipped_by_reason"]["missing_meta"], 1)
            text = path.read_text(encoding="utf-8")
            self.assertIn('"id": 1', text.splitlines()[0])


class JudgeModeCompareTests(unittest.TestCase):
    def test_agreement_and_disagreement_list(self) -> None:
        grid = [
            {
                "judge_id": "judge_0",
                "verdict": {
                    "results": [
                        {"criterion_id": 0, "criteria_met": True},
                        {"criterion_id": 1, "criteria_met": False},
                    ]
                },
            }
        ]
        per = [
            {
                "judge_id": "judge_0",
                "verdict": {
                    "results": [
                        {"criterion_id": 0, "criteria_met": True},
                        {"criterion_id": 1, "criteria_met": True},
                    ]
                },
            }
        ]
        comparison = compare_judge_outputs(grid, per, item_id=9)
        self.assertEqual(comparison["n_agree"], 1)
        self.assertEqual(comparison["n"], 2)
        self.assertEqual(comparison["agreement"], 0.5)
        self.assertEqual(comparison["n_missing_grid"], 0)
        self.assertEqual(comparison["n_missing_per_criterion"], 0)
        self.assertEqual(comparison["disagreements"][0]["criterion_id"], 1)
        report = summarize_mode_comparisons(
            [
                {
                    "grid": {"fused_score": 0.4},
                    "per_criterion": {"fused_score": 0.6},
                    "comparison": comparison,
                }
            ]
        )
        self.assertAlmostEqual(report["mean_abs_fused_diff"], 0.2)
        self.assertEqual(report["n_disagreements"], 1)
        self.assertEqual(report["n_missing_grid"], 0)
        self.assertEqual(report["n_missing_per_criterion"], 0)

    def test_missing_vote_is_not_a_disagreement(self) -> None:
        grid = [
            {
                "judge_id": "judge_0",
                "verdict": {
                    "results": [
                        {"criterion_id": 0, "criteria_met": True},
                        {"criterion_id": 1, "criteria_met": False},
                    ]
                },
            }
        ]
        per = [
            {
                "judge_id": "judge_0",
                "verdict": {
                    "results": [
                        {"criterion_id": 0, "criteria_met": True},
                    ]
                },
            }
        ]
        comparison = compare_judge_outputs(grid, per, item_id=3)
        self.assertEqual(comparison["n"], 1)
        self.assertEqual(comparison["n_agree"], 1)
        self.assertEqual(comparison["agreement"], 1.0)
        self.assertEqual(comparison["n_missing_grid"], 0)
        self.assertEqual(comparison["n_missing_per_criterion"], 1)
        self.assertEqual(comparison["disagreements"], [])
        report = summarize_mode_comparisons([{"comparison": comparison}])
        self.assertEqual(report["n_disagreements"], 0)
        self.assertEqual(report["n_missing_per_criterion"], 1)
        self.assertEqual(report["by_judge"]["judge_0"]["n_missing_per_criterion"], 1)


if __name__ == "__main__":
    unittest.main()
