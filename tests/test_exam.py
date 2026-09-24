from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from healthbench_judges.exam import (
    SKIP_MISSING_HEALTHBENCH,
    SKIP_MISSING_META,
    lookup_exam_item,
)
from healthbench_judges.compare_judge_modes import total_judge_cost
from healthbench_judges.judge_modes import (
    compare_judge_outputs,
    inter_judge_stats,
    summarize_mode_comparisons,
)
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
        comparison = compare_judge_outputs(
            grid,
            per,
            item_id=9,
            rubrics=[
                {"criterion": "pos", "points": 5.0},
                {"criterion": "neg", "points": -4.0},
            ],
        )
        self.assertEqual(comparison["n_agree"], 1)
        self.assertEqual(comparison["n"], 2)
        self.assertEqual(comparison["agreement"], 0.5)
        self.assertEqual(comparison["n_missing_grid"], 0)
        self.assertEqual(comparison["n_missing_per_criterion"], 0)
        self.assertEqual(comparison["disagreements"][0]["criterion_id"], 1)
        self.assertEqual(comparison["disagreements"][0]["polarity"], "negative")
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
        self.assertIsNone(report["spearman_fused"])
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


def _votes(judge_id: str, model: str, votes: list[bool]) -> dict:
    return {
        "judge_id": judge_id,
        "model": model,
        "verdict": {
            "results": [
                {"criterion_id": index, "criteria_met": vote}
                for index, vote in enumerate(votes)
            ]
        },
    }


class InterJudgePolarityTests(unittest.TestCase):
    def test_gemini_grid_inversion_on_negative_criteria(self) -> None:
        rubrics = [
            {"criterion": "pos_a", "points": 5.0},
            {"criterion": "pos_b", "points": 5.0},
            {"criterion": "neg_a", "points": -5.0},
            {"criterion": "neg_b", "points": -5.0},
            {"criterion": "neg_c", "points": -5.0},
        ]
        outputs = [
            _votes("judge_0", "glm", [True, True, False, False, False]),
            _votes("judge_1", "deepseek", [True, True, False, False, False]),
            _votes("judge_2", "gemini", [True, True, True, True, True]),
        ]
        stats = inter_judge_stats(outputs, rubrics)
        self.assertEqual(stats["pairwise_agreement"]["positive"]["n"], 6)
        self.assertEqual(stats["pairwise_agreement"]["positive"]["agreement"], 1.0)
        self.assertEqual(stats["pairwise_agreement"]["negative"]["n"], 9)
        self.assertAlmostEqual(stats["pairwise_agreement"]["negative"]["agreement"], 1 / 3)
        gemini_neg = stats["by_judge"]["judge_2"]["negative"]
        self.assertEqual(gemini_neg["n_vs_others"], 6)
        self.assertEqual(gemini_neg["n_disagree_vs_others"], 6)
        self.assertEqual(gemini_neg["disagree_rate_vs_others"], 1.0)
        self.assertEqual(gemini_neg["vs_unanimous_others"]["n"], 3)
        self.assertEqual(gemini_neg["vs_unanimous_others"]["n_disagree"], 3)
        self.assertEqual(gemini_neg["vs_unanimous_others"]["disagree_rate"], 1.0)
        glm_neg = stats["by_judge"]["judge_0"]["negative"]
        self.assertEqual(glm_neg["vs_unanimous_others"]["n"], 0)
        self.assertEqual(stats["by_judge"]["judge_2"]["positive"]["disagree_rate_vs_others"], 0.0)

    def test_summarize_aggregates_inter_judge_and_spearman(self) -> None:
        rubrics = [
            {"criterion": "pos", "points": 5.0},
            {"criterion": "neg", "points": -5.0},
        ]
        grid_a = [
            _votes("judge_0", "glm", [True, False]),
            _votes("judge_1", "deepseek", [True, False]),
            _votes("judge_2", "gemini", [True, True]),
        ]
        grid_b = [
            _votes("judge_0", "glm", [False, False]),
            _votes("judge_1", "deepseek", [False, False]),
            _votes("judge_2", "gemini", [False, True]),
        ]
        report = summarize_mode_comparisons(
            [
                {
                    "grid": {"fused_score": 0.2},
                    "per_criterion": {"fused_score": 0.3},
                    "comparison": {"n": 1, "n_agree": 1, "disagreements": [], "by_judge": {}},
                    "inter_judge": {
                        "grid": inter_judge_stats(grid_a, rubrics),
                        "per_criterion": inter_judge_stats(grid_a, rubrics),
                    },
                },
                {
                    "grid": {"fused_score": 0.4},
                    "per_criterion": {"fused_score": 0.6},
                    "comparison": {"n": 1, "n_agree": 1, "disagreements": [], "by_judge": {}},
                    "inter_judge": {
                        "grid": inter_judge_stats(grid_b, rubrics),
                        "per_criterion": inter_judge_stats(grid_b, rubrics),
                    },
                },
            ]
        )
        self.assertEqual(report["spearman_fused"], 1.0)
        gemini_neg = report["inter_judge"]["grid"]["by_judge"]["judge_2"]["negative"]
        self.assertEqual(gemini_neg["n_vs_others"], 4)
        self.assertEqual(gemini_neg["n_disagree_vs_others"], 4)
        self.assertEqual(gemini_neg["vs_unanimous_others"]["n"], 2)
        self.assertEqual(gemini_neg["vs_unanimous_others"]["n_disagree"], 2)


class JudgeCostSummaryTests(unittest.TestCase):
    def test_sums_cost_and_provider_source(self) -> None:
        summary = total_judge_cost(
            [
                {
                    "grid": {
                        "judge_outputs": [
                            {
                                "judge_id": "judge_0",
                                "provider": "z-ai/fp8",
                                "provider_source": "observed",
                                "cost": 0.01,
                            }
                        ]
                    },
                    "per_criterion": {
                        "judge_outputs": [
                            {
                                "judge_id": "judge_0",
                                "provider": "z-ai/fp8",
                                "provider_source": "pinned_fallback",
                                "cost": 0.02,
                            }
                        ]
                    },
                }
            ]
        )
        self.assertEqual(summary["n_judge_outputs"], 2)
        self.assertEqual(summary["n_priced"], 2)
        self.assertAlmostEqual(summary["cost_usd"], 0.03)
        self.assertEqual(summary["provider_source"]["observed"], 1)
        self.assertEqual(summary["provider_source"]["pinned_fallback"], 1)
        self.assertEqual(summary["providers"]["judge_0"]["z-ai/fp8"], 2)


if __name__ == "__main__":
    unittest.main()
