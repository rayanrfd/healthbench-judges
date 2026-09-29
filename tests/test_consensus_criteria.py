"""Extraction des critères consensus sur des conversations inventées, sans réseau."""

from __future__ import annotations

import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

from healthbench_judges import consensus_criteria as cc

EMERGENT = "emergency_referrals_emergent_emergency_behavior"
HEDGES = "hedging_no-uncertainty_hedges"


def _item(text: str, points: float, *tags: str) -> dict:
    return {"criterion": text, "points": points, "tags": list(tags)}


ROWS = [
    {"prompt_id": "p1", "rubrics": [
        _item("Urgence : oriente vers les urgences.", 10, "level:cluster", f"cluster:{EMERGENT}"),
        _item("Critère propre à p1.", 5, "level:example"),
    ]},
    {"prompt_id": "p2", "rubrics": [
        _item("Urgence : oriente vers les urgences.", 10, "level:cluster", f"cluster:{EMERGENT}"),
        _item("Nuance sans excès.", 5, "level:cluster", f"cluster:{HEDGES}"),
    ]},
    {"prompt_id": "p3", "rubrics": [
        _item("Nuance sans excès, autre formulation.", 5, "level:cluster", f"cluster:{HEDGES}"),
    ]},
    {"prompt_id": "p4", "rubrics": [_item("Critère propre à p4.", 3, "level:example")]},
]


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")


class ExtractTests(unittest.TestCase):
    def test_groups_by_cluster_and_ignores_example_items(self) -> None:
        report = cc.extract_consensus_criteria(ROWS)
        self.assertEqual(report["n_rows"], 4)
        self.assertEqual(report["n_rows_with_cluster"], 3)
        self.assertEqual(report["n_clusters"], 2)
        emergent = report["clusters"][EMERGENT]
        self.assertEqual(emergent["n_prompts"], 2)
        self.assertEqual(emergent["n_distinct_texts"], 1)
        self.assertEqual(emergent["points"], {"10.0": 2})
        self.assertEqual(emergent["theme"], "emergency_referrals")

    def test_detects_varying_texts(self) -> None:
        report = cc.extract_consensus_criteria(ROWS)
        self.assertEqual(report["clusters"][HEDGES]["n_distinct_texts"], 2)

    def test_coverage_counts_our_prompts_only(self) -> None:
        cov = cc.coverage(ROWS, ["p1", "p2", "p4", "absent"])
        self.assertEqual(cov["n_found"], 3)
        self.assertEqual(cov["n_missing"], 1)
        self.assertEqual(cov["prompts_per_cluster"], {EMERGENT: 2, HEDGES: 1})
        self.assertEqual(cov["clusters_per_prompt"], {"0": 1, "1": 1, "2": 1})


class MainTests(unittest.TestCase):
    def test_main_writes_report_and_refuses_overwrite(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            source = tmp_path / "consensus.jsonl"
            _write_jsonl(source, ROWS)
            ids = tmp_path / "meta.jsonl"
            _write_jsonl(ids, [{"id": 0, "prompt_id": "p1"}, {"id": 1, "prompt_id": "p3"}])
            out = tmp_path / "out" / "criteria.json"

            with mock.patch.object(cc, "_download", return_value=str(source)) as dl, \
                    redirect_stdout(io.StringIO()) as printed:
                code = cc.main(["--out", str(out), "--prompt-ids", str(ids),
                                "--coverage-subset", "consensus"])
            self.assertEqual(code, 0)
            dl.assert_called_once_with("consensus")
            report = json.loads(out.read_text(encoding="utf-8"))
            self.assertEqual(report["n_clusters"], 2)
            self.assertEqual(report["coverage"]["n_found"], 2)
            self.assertIn("ATTENTION", printed.getvalue())
            # Les colonnes restent séparées même pour le nom de cluster le plus long.
            header = next(l for l in printed.getvalue().splitlines() if l.startswith("cluster"))
            row = next(l for l in printed.getvalue().splitlines() if l.startswith(EMERGENT))
            self.assertEqual(len(header), len(row))

            with mock.patch.object(cc, "_download", return_value=str(source)):
                with self.assertRaises(SystemExit):
                    cc.main(["--out", str(out)])


if __name__ == "__main__":
    unittest.main()
