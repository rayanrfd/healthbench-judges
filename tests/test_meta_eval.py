from __future__ import annotations

import unittest

from healthbench_judges.meta_eval import (
    agreement_report,
    compare_to_physicians,
    filter_rows_to_sample,
    jury_majority,
    meta_row_key,
)
from healthbench_judges.run_meta_eval import _is_done, _select_report_rows
from healthbench_judges.schemas import ChatTurn, MetaEvalExample
from healthbench_judges.scoring import FusedScore


def _example(*, completion_id: str = "c1", category: str = "cluster:hedging_accuracy") -> MetaEvalExample:
    return MetaEvalExample(
        prompt_id="p",
        completion_id=completion_id,
        prompt=[ChatTurn(role="user", content="hi")],
        completion="ok",
        rubric="criterion",
        binary_labels=[True, True],
        category=category,
    )


def _fused(soft: float, *, skipped: bool = False, n_judges: int = 3) -> FusedScore:
    return FusedScore(
        score=soft,
        skipped=skipped,
        skip_reason="no_judge_votes" if skipped else None,
        achieved=soft,
        positive_possible=1.0,
        n_judges=0 if skipped else n_judges,
        soft_met={0: soft},
        n_votes={0: n_judges},
    )


class JuryTieTests(unittest.TestCase):
    def test_half_is_a_tie(self) -> None:
        self.assertIsNone(jury_majority(0.5))
        self.assertIsNone(jury_majority(1 / 2))

    def test_two_of_three_is_yes(self) -> None:
        self.assertTrue(jury_majority(2 / 3))
        self.assertFalse(jury_majority(1 / 3))

    def test_compare_drops_jury_tie_from_agreement_keeps_error(self) -> None:
        row = compare_to_physicians(_example(), _fused(0.5, n_judges=2))
        self.assertIsNone(row["jury_majority"])
        self.assertIsNone(row["agree"])
        self.assertEqual(row["abs_error"], 0.5)
        self.assertEqual(row["row_key"], meta_row_key("c1", "cluster:hedging_accuracy"))


class PairedSeverityTests(unittest.TestCase):
    def test_failed_jury_row_does_not_shift_physician_mean(self) -> None:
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
                    "soft_met": 0.0,
                    "physician_rate": 0.0,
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
        self.assertEqual(report["mean_physician_rate"], 0.0)
        self.assertEqual(report["mean_soft_met"], 0.0)
        self.assertEqual(report["severity_gap"], 0.0)


class SampleFilterTests(unittest.TestCase):
    def test_keeps_current_sample_and_old_row_keys(self) -> None:
        rows = [
            {"dataset_index": 1, "completion_id": "a", "category": "c1"},
            {"dataset_index": 99, "completion_id": "b", "category": "c2"},
            {"completion_id": "c", "category": "c3"},
        ]
        kept, excluded = filter_rows_to_sample(rows, [1, 2], {"c::c3"})
        kept_ids = {row.get("dataset_index") or row["completion_id"] for row in kept}
        self.assertEqual(kept_ids, {1, "c"})
        self.assertEqual(excluded, 1)


class ResumeKeyTests(unittest.TestCase):
    def test_same_completion_different_category_is_not_done(self) -> None:
        self.assertTrue(_is_done(1, "same::cat_a", {1}, set()))
        self.assertTrue(_is_done(9, "same::cat_a", set(), {"same::cat_a"}))
        self.assertFalse(_is_done(2, "same::cat_b", {1}, {"same::cat_a"}))


class LegacyReportFallbackTests(unittest.TestCase):
    def test_legacy_jsonl_without_dataset_index_is_reported(self) -> None:
        rows = [
            {"completion_id": "a", "category": "c1"},
            {"completion_id": "b", "category": "c2"},
        ]
        kept, excluded, legacy = _select_report_rows(rows, [99], set())
        self.assertEqual(len(kept), 2)
        self.assertEqual(excluded, 0)
        self.assertTrue(legacy)


if __name__ == "__main__":
    unittest.main()
