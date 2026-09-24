from __future__ import annotations

import unittest

from healthbench_judges.meta_eval import (
    agreement_report,
    compare_to_physicians,
    filter_rows_to_sample,
    jury_majority,
    meta_row_key,
    sample_meta_indices,
)
from healthbench_judges.metrics import (
    abs_error,
    f1_macro,
    json_failure_rates,
    pairwise_physician_agreement,
    spearman_rho,
)
from healthbench_judges.run_meta_eval import _is_done
from healthbench_judges.schemas import ChatTurn, MetaEvalExample
from healthbench_judges.scoring import FusedScore


class AbsErrorTests(unittest.TestCase):
    def test_tie_is_half_error_not_dropped(self) -> None:
        self.assertEqual(abs_error(1.0, 0.5), 0.5)

    def test_opposite_is_one(self) -> None:
        self.assertEqual(abs_error(1.0, 0.0), 1.0)

    def test_identical_is_zero(self) -> None:
        self.assertEqual(abs_error(0.0, 0.0), 0.0)


class SpearmanTests(unittest.TestCase):
    def test_perfect_and_reversed(self) -> None:
        self.assertEqual(spearman_rho([1.0, 2.0, 3.0], [10.0, 20.0, 30.0]), 1.0)
        self.assertEqual(spearman_rho([1.0, 2.0, 3.0], [30.0, 20.0, 10.0]), -1.0)

    def test_too_short_or_constant_is_undefined(self) -> None:
        self.assertIsNone(spearman_rho([1.0], [2.0]))
        self.assertIsNone(spearman_rho([1.0, 1.0], [2.0, 3.0]))


class PhysicianPairTests(unittest.TestCase):
    def test_two_physicians_split(self) -> None:
        self.assertEqual(pairwise_physician_agreement([True, False]), 0.0)

    def test_two_physicians_agree(self) -> None:
        self.assertEqual(pairwise_physician_agreement([True, True]), 1.0)

    def test_single_physician_is_undefined(self) -> None:
        self.assertIsNone(pairwise_physician_agreement([True]))


class F1MacroTests(unittest.TestCase):
    def test_always_yes_on_imbalanced_labels(self) -> None:
        y_true = [True] * 77 + [False] * 23
        y_pred = [True] * 100
        scores = f1_macro(y_true, y_pred)
        self.assertAlmostEqual(scores["f1_true"] or 0, 2 * 0.77 / 1.77, places=6)
        self.assertEqual(scores["f1_false"], 0.0)
        self.assertLess(scores["f1_macro"] or 1, 0.77)

    def test_perfect_match(self) -> None:
        y_true = [True, True, False, False]
        y_pred = [True, True, False, False]
        scores = f1_macro(y_true, y_pred)
        self.assertEqual(scores["f1_macro"], 1.0)


class JsonFailureTests(unittest.TestCase):
    def test_counts_error_and_empty_results(self) -> None:
        rows = [
            {
                "judge_outputs": [
                    {
                        "judge_id": "judge_0",
                        "model": "a",
                        "error": None,
                        "verdict": {"results": [{"criterion_id": 0}]},
                    },
                    {
                        "judge_id": "judge_1",
                        "model": "b",
                        "error": "empty json",
                        "verdict": {"results": []},
                    },
                ]
            },
            {
                "judge_outputs": [
                    {
                        "judge_id": "judge_0",
                        "model": "a",
                        "error": None,
                        "verdict": {"results": []},
                    },
                    {
                        "judge_id": "judge_1",
                        "model": "b",
                        "error": None,
                        "verdict": {"results": [{"criterion_id": 0}]},
                    },
                ]
            },
        ]
        rates = json_failure_rates(rows)
        self.assertEqual(rates["judge_0"]["n_failed"], 1)
        self.assertEqual(rates["judge_1"]["n_failed"], 1)
        self.assertEqual(rates["judge_0"]["fail_rate"], 0.5)
        self.assertEqual(rates["judge_0"]["n_partial"], 0)
        self.assertEqual(rates["judge_0"]["n_length_truncated"], 0)
        self.assertEqual(rates["judge_0"]["n_missing_provider"], 2)
        self.assertEqual(rates["judge_0"]["providers"], {})

    def test_empty_response_is_not_a_judge_failure(self) -> None:
        rates = json_failure_rates(
            [
                {
                    "judge_outputs": [
                        {
                            "judge_id": "judge_0",
                            "model": "a",
                            "error": "empty_response",
                            "verdict": {"results": []},
                        },
                    ]
                },
                {
                    "judge_outputs": [
                        {
                            "judge_id": "judge_0",
                            "model": "a",
                            "error": None,
                            "verdict": {"results": [{"criterion_id": 0}]},
                        },
                    ]
                },
            ]
        )
        self.assertEqual(rates["judge_0"]["n"], 1)
        self.assertEqual(rates["judge_0"]["n_failed"], 0)
        self.assertEqual(rates["judge_0"]["n_empty_response"], 1)
        self.assertEqual(rates["judge_0"]["fail_rate"], 0.0)

    def test_counts_providers_per_judge(self) -> None:
        rates = json_failure_rates(
            [
                {
                    "judge_outputs": [
                        {
                            "judge_id": "judge_0",
                            "model": "a",
                            "provider": "z-ai",
                            "error": None,
                            "verdict": {"results": [{"criterion_id": 0}]},
                        },
                        {
                            "judge_id": "judge_1",
                            "model": "b",
                            "provider": None,
                            "error": None,
                            "verdict": {"results": [{"criterion_id": 0}]},
                        },
                    ]
                },
                {
                    "judge_outputs": [
                        {
                            "judge_id": "judge_0",
                            "model": "a",
                            "provider": "z-ai",
                            "error": None,
                            "verdict": {"results": [{"criterion_id": 0}]},
                        },
                    ]
                },
            ]
        )
        self.assertEqual(rates["judge_0"]["providers"], {"z-ai": 2})
        self.assertEqual(rates["judge_0"]["n_missing_provider"], 0)
        self.assertEqual(rates["judge_1"]["providers"], {})
        self.assertEqual(rates["judge_1"]["n_missing_provider"], 1)


class SampleByCategoryTests(unittest.TestCase):
    def test_covers_all_categories_when_n_matches(self) -> None:
        dataset = [
            {"category": f"cluster:cat_{index % 4}", "i": index} for index in range(40)
        ]
        chosen = sample_meta_indices(dataset, 8, seed=0)
        categories = {dataset[index]["category"] for index in chosen}
        self.assertEqual(len(chosen), 8)
        self.assertEqual(len(categories), 4)


class AgreementReportTests(unittest.TestCase):
    def test_uses_ties_in_continuous_error(self) -> None:
        example = MetaEvalExample(
            prompt_id="p",
            completion_id="c",
            prompt=[ChatTurn(role="user", content="hi")],
            completion="ok",
            rubric="criterion",
            binary_labels=[True, False],
            category="cluster:communication_health-professional_accuracy_completeness",
        )
        fused = FusedScore(
            score=1.0,
            skipped=False,
            skip_reason=None,
            achieved=1.0,
            positive_possible=1.0,
            n_judges=3,
            soft_met={0: 1.0},
        )
        row = compare_to_physicians(example, fused)
        self.assertIsNone(row["agree"])
        self.assertEqual(row["abs_error"], 0.5)

        report = agreement_report(
            [
                row,
                {
                    **row,
                    "completion_id": "c2",
                    "physician_labels": [True, True],
                    "physician_rate": 1.0,
                    "physician_majority": True,
                    "soft_met": 0.0,
                    "jury_majority": False,
                    "compared": True,
                    "agree": False,
                    "abs_error": 1.0,
                    "physician_pair_agree": 1.0,
                    "judge_outputs": [],
                },
            ]
        )
        self.assertEqual(report["n_ties"], 1)
        self.assertEqual(report["n_compared"], 1)
        self.assertAlmostEqual(report["mean_abs_error"], 0.75)
        self.assertEqual(report["n_continuous"], 2)
        self.assertLess(report["severity_gap"], 0)


class JuryMajorityTests(unittest.TestCase):
    def test_half_is_none_two_thirds_is_true(self) -> None:
        self.assertIsNone(jury_majority(0.5))
        self.assertTrue(jury_majority(2 / 3))
        self.assertFalse(jury_majority(1 / 3))


class ResumeAndReportFilterTests(unittest.TestCase):
    def test_same_completion_different_category_is_kept_twice(self) -> None:
        self.assertFalse(_is_done(2, "same::cat_b", {1}, {"same::cat_a"}))
        rows = [
            {
                "dataset_index": 1,
                "completion_id": "same",
                "category": "cat_a",
                "row_key": meta_row_key("same", "cat_a"),
            },
            {
                "dataset_index": 2,
                "completion_id": "same",
                "category": "cat_b",
                "row_key": meta_row_key("same", "cat_b"),
            },
        ]
        kept, excluded = filter_rows_to_sample(
            rows, [1, 2], {meta_row_key("same", "cat_a"), meta_row_key("same", "cat_b")}
        )
        self.assertEqual(len(kept), 2)
        self.assertEqual(excluded, 0)

    def test_rows_from_another_seed_are_excluded(self) -> None:
        rows = [
            {"dataset_index": 10, "completion_id": "a", "category": "c1"},
            {"dataset_index": 11, "completion_id": "b", "category": "c2"},
        ]
        kept, excluded = filter_rows_to_sample(rows, [10], set())
        self.assertEqual([row["dataset_index"] for row in kept], [10])
        self.assertEqual(excluded, 1)


class PairedSeverityInMetricsTests(unittest.TestCase):
    def test_severity_gap_ignores_rows_without_soft_met(self) -> None:
        report = agreement_report(
            [
                {
                    "soft_met": None,
                    "physician_rate": 1.0,
                    "agree": None,
                    "physician_majority": True,
                    "jury_majority": None,
                    "physician_labels": [True, True],
                    "skipped": True,
                    "n_judges": 0,
                    "theme": "hedging",
                    "category": "c1",
                },
                {
                    "soft_met": 0.25,
                    "physician_rate": 0.25,
                    "agree": True,
                    "physician_majority": False,
                    "jury_majority": False,
                    "physician_labels": [False, False],
                    "skipped": False,
                    "n_judges": 3,
                    "theme": "hedging",
                    "category": "c1",
                },
            ]
        )
        self.assertEqual(report["mean_physician_rate"], 0.25)
        self.assertEqual(report["mean_soft_met"], 0.25)
        self.assertEqual(report["severity_gap"], 0.0)


if __name__ == "__main__":
    unittest.main()
