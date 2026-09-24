from __future__ import annotations

import unittest

from healthbench_judges.metrics import json_failure_rates
from healthbench_judges.schemas import CriterionResult, JudgeOutput, JudgeVerdict, RubricItem
from healthbench_judges.scoring import breakdown_as_dict, fuse_judge_votes, score_breakdown


def _rubrics(*points: float) -> list[RubricItem]:
    return [
        RubricItem(criterion=f"c{index}", points=value)
        for index, value in enumerate(points)
    ]


def _output(
    judge_id: str,
    votes: dict[int, bool],
    *,
    error: str | None = None,
) -> JudgeOutput:
    return JudgeOutput(
        judge_id=judge_id,
        model=judge_id,
        error=error,
        verdict=JudgeVerdict(
            results=[
                CriterionResult(
                    criterion_id=criterion_id,
                    explanation="x",
                    criteria_met=met,
                )
                for criterion_id, met in votes.items()
            ]
        ),
    )


class FuseVoteCountTests(unittest.TestCase):
    def test_healthbench_reference_example(self) -> None:
        fused = fuse_judge_votes(
            _rubrics(10.0, 5.0, 8.0, -6.0),
            [
                _output("judge_0", {0: True, 1: True, 2: False, 3: True}),
                _output("judge_1", {0: True, 1: True, 2: False, 3: False}),
                _output("judge_2", {0: False, 1: True, 2: False, 3: False}),
            ],
        )
        self.assertFalse(fused.skipped)
        self.assertAlmostEqual(fused.achieved, 9.6666666667, places=6)
        self.assertEqual(fused.positive_possible, 23.0)
        self.assertAlmostEqual(fused.score or 0, 9.6666666667 / 23.0, places=4)
        self.assertAlmostEqual(fused.score or 0, 0.4203, places=4)

    def test_negative_points_are_clipped_at_zero(self) -> None:
        fused = fuse_judge_votes(
            _rubrics(1.0, -10.0),
            [
                _output("judge_0", {0: False, 1: True}),
                _output("judge_1", {0: False, 1: True}),
                _output("judge_2", {0: False, 1: True}),
            ],
        )
        self.assertFalse(fused.skipped)
        self.assertLess(fused.achieved, 0)
        self.assertEqual(fused.score, 0.0)

    def test_partial_verdict_uses_two_votes_not_three(self) -> None:
        fused = fuse_judge_votes(
            _rubrics(1.0, 1.0, 1.0),
            [
                _output("judge_0", {0: True, 1: True, 2: True}),
                _output("judge_1", {0: True, 1: True}),
                _output("judge_2", {0: True, 1: True, 2: False}),
            ],
        )
        self.assertFalse(fused.skipped)
        self.assertEqual(fused.n_votes[2], 2)
        self.assertEqual(fused.n_judges, 3)
        self.assertEqual(fused.soft_met[2], 0.5)

    def test_all_judges_errored_is_no_votes(self) -> None:
        fused = fuse_judge_votes(
            _rubrics(1.0),
            [
                _output("judge_0", {}, error="empty json"),
                _output("judge_1", {}, error="timeout"),
                _output("judge_2", {}, error="empty json"),
            ],
        )
        self.assertTrue(fused.skipped)
        self.assertEqual(fused.skip_reason, "no_judge_votes")

    def test_no_positive_points_skips(self) -> None:
        fused = fuse_judge_votes(
            _rubrics(-5.0, -1.0),
            [
                _output("judge_0", {0: True, 1: False}),
                _output("judge_1", {0: False, 1: False}),
                _output("judge_2", {0: False, 1: True}),
            ],
        )
        self.assertTrue(fused.skipped)
        self.assertEqual(fused.skip_reason, "no_positive_weight_criteria")

    def test_missing_criterion_is_not_a_no_vote(self) -> None:
        fused = fuse_judge_votes(
            _rubrics(1.0, 1.0),
            [
                _output("judge_0", {0: True}),
                _output("judge_1", {0: True, 1: True}),
            ],
        )
        self.assertFalse(fused.skipped)
        self.assertEqual(fused.n_votes, {0: 2, 1: 1})
        self.assertEqual(fused.soft_met[0], 1.0)
        self.assertEqual(fused.soft_met[1], 1.0)
        self.assertEqual(fused.score, 1.0)

    def test_unresolved_criterion_skips_the_response(self) -> None:
        fused = fuse_judge_votes(
            _rubrics(1.0, 1.0),
            [
                _output("judge_0", {0: True}),
                _output("judge_1", {0: False}),
            ],
        )
        self.assertTrue(fused.skipped)
        self.assertEqual(fused.skip_reason, "unresolved_criteria")
        self.assertIsNone(fused.score)
        self.assertEqual(fused.n_votes, {0: 2, 1: 0})

    def test_errored_judge_does_not_participate(self) -> None:
        fused = fuse_judge_votes(
            _rubrics(1.0),
            [
                _output("judge_0", {0: True}),
                _output("judge_1", {}, error="empty json"),
                _output("judge_2", {0: False}),
            ],
        )
        self.assertFalse(fused.skipped)
        self.assertEqual(fused.n_judges, 2)
        self.assertEqual(fused.n_votes[0], 2)
        self.assertEqual(fused.soft_met[0], 0.5)

    def test_all_empty_response_skips(self) -> None:
        fused = fuse_judge_votes(
            _rubrics(1.0),
            [
                _output("judge_0", {}, error="empty_response"),
                _output("judge_1", {}, error="empty_response"),
                _output("judge_2", {}, error="empty_response"),
            ],
        )
        self.assertTrue(fused.skipped)
        self.assertEqual(fused.skip_reason, "empty_response")
        self.assertIsNone(fused.score)


class ScoreBreakdownMissingTests(unittest.TestCase):
    def test_n_missing_is_visible(self) -> None:
        breakdown = score_breakdown(
            _rubrics(1.0, 1.0, -5.0),
            [CriterionResult(criterion_id=0, explanation="x", criteria_met=True)],
        )
        self.assertEqual(breakdown.n_missing, 2)
        self.assertEqual(breakdown_as_dict(breakdown)["n_missing"], 2)


class JsonDiagnosticTests(unittest.TestCase):
    def test_partial_and_length_truncation(self) -> None:
        rates = json_failure_rates(
            [
                {
                    "judge_outputs": [
                        {
                            "judge_id": "judge_0",
                            "model": "a",
                            "error": None,
                            "missing_ids": [2],
                            "finish_reason": "length",
                            "verdict": {"results": [{"criterion_id": 0}]},
                        }
                    ]
                }
            ]
        )
        self.assertEqual(rates["judge_0"]["n_failed"], 0)
        self.assertEqual(rates["judge_0"]["n_partial"], 1)
        self.assertEqual(rates["judge_0"]["n_length_truncated"], 1)


if __name__ == "__main__":
    unittest.main()
