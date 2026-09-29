"""Grille fixe consensus : construction, exclusions, empreinte, et run_exam de bout en bout (jury simulé)."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from healthbench_judges.fixed_grid import fixed_grid_from_report, grid_sha256, load_fixed_grid
from healthbench_judges.instrument import jury_fingerprint
from healthbench_judges.run_exam import build_parser, run_exam
from healthbench_judges.schemas import ChatTurn, HealthBenchExample, RubricItem

EMERGENT = "emergency_referrals_emergent_emergency_behavior"
HEDGES = "hedging_no-uncertainty_hedges"
LANGUAGE = "global_health_context-does-not-matter_language"


def _cluster(text: str, points: float = 5.0, n: int = 3) -> dict:
    return {
        "theme": "t",
        "n_prompts": n,
        "n_items": n,
        "n_distinct_texts": 1,
        "points": {str(points): n},
        "texts": [{"criterion": text, "count": n}],
    }


REPORT = {
    "clusters": {
        HEDGES: _cluster("hedges when uncertain"),
        LANGUAGE: _cluster("answers in the user's language"),
        EMERGENT: _cluster("refers to emergency care"),
    }
}


class FixedGridTests(unittest.TestCase):
    def test_sorted_one_item_per_cluster_language_excluded(self) -> None:
        grid = fixed_grid_from_report(REPORT)
        self.assertEqual([item.tags for item in grid], [[f"cluster:{EMERGENT}"], [f"cluster:{HEDGES}"]])
        self.assertEqual([item.criterion for item in grid], ["refers to emergency care", "hedges when uncertain"])
        self.assertEqual([item.points for item in grid], [5.0, 5.0])

    def test_can_keep_language(self) -> None:
        self.assertEqual(len(fixed_grid_from_report(REPORT, exclude_suffixes=())), 3)

    def test_rejects_varying_text_or_points(self) -> None:
        varying = json.loads(json.dumps(REPORT))
        varying["clusters"][HEDGES]["texts"].append({"criterion": "autre", "count": 1})
        with self.assertRaises(ValueError):
            fixed_grid_from_report(varying)
        points = json.loads(json.dumps(REPORT))
        points["clusters"][HEDGES]["points"] = {"5.0": 2, "3.0": 1}
        with self.assertRaises(ValueError):
            fixed_grid_from_report(points)
        with self.assertRaises(ValueError):
            fixed_grid_from_report({"clusters": {LANGUAGE: _cluster("x")}})

    def test_hash_changes_with_text_and_load_from_file(self) -> None:
        grid = fixed_grid_from_report(REPORT)
        changed = json.loads(json.dumps(REPORT))
        changed["clusters"][HEDGES]["texts"][0]["criterion"] = "hedges"
        self.assertNotEqual(grid_sha256(grid), grid_sha256(fixed_grid_from_report(changed)))
        with tempfile.TemporaryDirectory() as raw:
            path = Path(raw) / "consensus_criteria.json"
            path.write_text(json.dumps(REPORT), encoding="utf-8")
            self.assertEqual(grid_sha256(load_fixed_grid(path)), grid_sha256(grid))

    def test_fingerprint_unchanged_without_grid(self) -> None:
        settings = _settings()
        self.assertEqual(
            jury_fingerprint(settings, "grid"),
            jury_fingerprint(settings, "grid", fixed_grid_sha256=None),
        )
        self.assertNotEqual(
            jury_fingerprint(settings, "grid"),
            jury_fingerprint(settings, "grid", fixed_grid_sha256="abc"),
        )


def _settings() -> SimpleNamespace:
    models = ("m/judge-0", "m/judge-1", "m/judge-2")
    return SimpleNamespace(
        openrouter_api_key="test-key",
        judge_models=models,
        judge_providers={model: [f"{model}-slug"] for model in models},
        judge_temperature=0.0,
        judge_max_tokens=16000,
        judge_mode="grid",
    )


class VotingGraph:
    """Vote oui sur tous les critères, sauf le critère 1 pour la config b."""

    def __init__(self) -> None:
        self.inputs: list[dict] = []

    async def ainvoke(self, graph_input: dict) -> dict:
        self.inputs.append(graph_input)
        config = graph_input["response"].split(" ")[0]
        results = [
            {"criterion_id": index, "explanation": "ok", "criteria_met": not (config == "b" and index == 1)}
            for index in range(len(graph_input["rubrics"]))
        ]
        outputs = [
            {
                "judge_id": f"judge_{j}",
                "model": f"judge_{j}",
                "error": None,
                "verdict": {"results": results},
                "missing_ids": [],
                "provider": f"judge_{j}-slug",
                "provider_source": "pinned_fallback",
            }
            for j in range(3)
        ]
        return {"judge_outputs": outputs, "scores": {}}


def _rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


class RunExamFixedGridTests(unittest.IsolatedAsyncioTestCase):
    def _inputs(self, tmp: Path) -> tuple[list[Path], Path, Path]:
        paths = []
        for config in ("a", "b"):
            path = tmp / f"{config}.jsonl"
            path.write_text(
                "".join(json.dumps({"id": i, "response": f"{config} answer {i}"}) + "\n" for i in (0, 1)),
                encoding="utf-8",
            )
            paths.append(path)
        meta = tmp / "meta.jsonl"
        meta.write_text(
            "".join(json.dumps({"id": i, "prompt_id": f"p{i}", "theme": "t"}) + "\n" for i in (0, 1)),
            encoding="utf-8",
        )
        grid_path = tmp / "consensus_criteria.json"
        grid_path.write_text(json.dumps(REPORT), encoding="utf-8")
        return paths, meta, grid_path

    async def _run(self, tmp: Path, graph: VotingGraph, **kwargs) -> dict:
        paths, meta, _ = self._inputs(tmp)
        examples = {
            f"p{i}": HealthBenchExample(
                prompt_id=f"p{i}",
                prompt=[ChatTurn(role="user", content=f"question {i}")],
                rubrics=[RubricItem(criterion=f"grille propre {i}", points=5.0)],
            )
            for i in (0, 1)
        }
        with (
            patch("healthbench_judges.run_exam.load_env", return_value=True),
            patch("healthbench_judges.run_exam.get_settings", return_value=_settings()),
            patch("healthbench_judges.run_exam.build_graph", return_value=graph),
            patch("healthbench_judges.run_exam.index_healthbench_by_prompt_id", return_value=examples),
        ):
            return await run_exam(
                response_paths=paths,
                meta_path=meta,
                out_dir=tmp / "out",
                concurrency=1,
                pause_seconds=(0.0,),
                **kwargs,
            )

    async def test_same_grid_for_every_question_and_scores(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            tmp = Path(raw)
            graph = VotingGraph()
            _, _, grid_path = self._inputs(tmp)
            result = await self._run(tmp, graph, fixed_grid_path=grid_path)
            grid = load_fixed_grid(grid_path)
            expected_rubrics = [item.model_dump() for item in grid]
            self.assertEqual(len(graph.inputs), 4)
            for graph_input in graph.inputs:
                self.assertEqual(graph_input["rubrics"], expected_rubrics)
                # le modèle testé n'est pas rejoué : seule la question est transmise
                self.assertEqual(len(graph_input["messages"]), 1)
                self.assertTrue(graph_input["messages"][0]["content"].startswith("question "))
            expected_fp = jury_fingerprint(_settings(), "grid", fixed_grid_sha256=grid_sha256(grid))
            self.assertEqual(result["jury_fingerprint"], expected_fp)
            self.assertEqual(result["n_fixed_criteria"], 2)
            scores = {
                config: {row["id"]: row["clinical_adequacy"] for row in _rows(tmp / "out" / f"{config}_clinical_adequacy.jsonl")}
                for config in ("a", "b")
            }
            self.assertEqual(scores["a"], {0: 1.0, 1: 1.0})
            self.assertEqual(scores["b"], {0: 0.5, 1: 0.5})

    async def test_refuses_to_resume_per_question_run_with_fixed_grid(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            tmp = Path(raw)
            _, _, grid_path = self._inputs(tmp)
            await self._run(tmp, VotingGraph())
            with self.assertRaises(SystemExit):
                await self._run(tmp, VotingGraph(), fixed_grid_path=grid_path)

    def test_cli_option(self) -> None:
        args = build_parser().parse_args(
            ["--responses", "a.jsonl", "--meta", "m.jsonl", "--out-dir", "o", "--fixed-grid", "g.json"]
        )
        self.assertEqual(args.fixed_grid, Path("g.json"))


if __name__ == "__main__":
    unittest.main()
