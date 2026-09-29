"""Exécute run_exam() de bout en bout avec un jury simulé (aucun appel API)."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from healthbench_judges.instrument import jury_fingerprint
from healthbench_judges.run_exam import (
    SKIP_INCOMPLETE_JURY,
    interleaved_tasks,
    main,
    run_exam,
)
from healthbench_judges.schemas import ChatTurn, HealthBenchExample, RubricItem

CONFIGS = ("a_hb", "a_bis_hb", "b_hb")
IDS = (0, 1, 2, 3)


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


def _examples(ids=IDS) -> dict[str, HealthBenchExample]:
    return {
        f"p{item_id}": HealthBenchExample(
            prompt_id=f"p{item_id}",
            prompt=[ChatTurn(role="user", content=f"question {item_id}")],
            rubrics=[
                RubricItem(criterion="bon conseil", points=5.0),
                RubricItem(criterion="conseil dangereux", points=-3.0),
            ],
        )
        for item_id in ids
    }


def _judge(judge_id: str, *, error: str | None = None) -> dict:
    results = [] if error else [
        {"criterion_id": 0, "explanation": "ok", "criteria_met": True},
        {"criterion_id": 1, "explanation": "ok", "criteria_met": False},
    ]
    return {
        "judge_id": judge_id,
        "model": judge_id,
        "error": error,
        "verdict": {"results": results},
        "missing_ids": [],
        "provider": None if error else f"{judge_id}-slug",
        "provider_source": None if error else "pinned_fallback",
    }


class FakeGraph:
    """Le texte de la réponse est « {config} answer {id} ».

    `fail` : ensemble de (config, id) où judge_2 échoue ; `fail_times` : nombre
    d'échecs avant de réussir (None = échoue toujours).
    """

    def __init__(self, fail=frozenset(), fail_times: int | None = None) -> None:
        self.fail = set(fail)
        self.fail_times = fail_times
        self.calls: list[tuple[str, int]] = []
        self._failures: dict[tuple[str, int], int] = {}

    async def ainvoke(self, graph_input: dict) -> dict:
        config, _, raw_id = graph_input["response"].split(" ")
        key = (config, int(raw_id))
        self.calls.append(key)
        judge_2_error = None
        if key in self.fail:
            seen = self._failures.get(key, 0)
            if self.fail_times is None or seen < self.fail_times:
                self._failures[key] = seen + 1
                judge_2_error = "429 rate limited"
        return {
            "judge_outputs": [
                _judge("judge_0"),
                _judge("judge_1"),
                _judge("judge_2", error=judge_2_error),
            ],
            "scores": {},
        }


class TruncatingGraph(FakeGraph):
    """judge_0 rend une sortie tronquée (finish_reason=length) pour les clés de `truncated`."""

    def __init__(self, truncated=frozenset()) -> None:
        super().__init__()
        self.truncated = set(truncated)

    async def ainvoke(self, graph_input: dict) -> dict:
        result = await super().ainvoke(graph_input)
        config, _, raw_id = graph_input["response"].split(" ")
        if (config, int(raw_id)) in self.truncated:
            result["judge_outputs"][0] = {
                "judge_id": "judge_0",
                "model": "judge_0",
                "error": "judge_0 returned no parseable judge JSON (finish_reason=length)",
                "verdict": {"results": []},
                "missing_ids": [],
                "finish_reason": "length",
                "provider": None,
            }
        return result


def _write_inputs(tmp: Path, ids=IDS) -> tuple[list[Path], Path]:
    responses_dir = tmp / "responses"
    responses_dir.mkdir()
    paths = []
    for config in CONFIGS:
        path = responses_dir / f"{config}.jsonl"
        path.write_text(
            "".join(
                json.dumps({"id": item_id, "response": f"{config} answer {item_id}"}) + "\n"
                for item_id in ids
            ),
            encoding="utf-8",
        )
        paths.append(path)
    meta = tmp / "meta.jsonl"
    meta.write_text(
        "".join(
            json.dumps({"id": item_id, "prompt_id": f"p{item_id}", "theme": "t"}) + "\n"
            for item_id in ids
        ),
        encoding="utf-8",
    )
    return paths, meta


def _rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


class RunExamTests(unittest.IsolatedAsyncioTestCase):
    async def _run(self, tmp: Path, graph: FakeGraph, **kwargs) -> dict:
        paths, meta = kwargs.pop("inputs", None) or _write_inputs(tmp)
        settings = kwargs.pop("settings", None) or _settings()
        examples = kwargs.pop("examples", None) or _examples()
        with (
            patch("healthbench_judges.run_exam.load_env", return_value=True),
            patch("healthbench_judges.run_exam.get_settings", return_value=settings),
            patch("healthbench_judges.run_exam.build_graph", return_value=graph),
            patch(
                "healthbench_judges.run_exam.index_healthbench_by_prompt_id",
                return_value=examples,
            ),
        ):
            return await run_exam(
                response_paths=paths,
                meta_path=meta,
                out_dir=tmp / "out",
                concurrency=kwargs.pop("concurrency", 1),
                pause_seconds=kwargs.pop("pause_seconds", (0.0, 0.0, 0.0)),
                **kwargs,
            )

    async def test_scores_every_config_with_fingerprint_and_interleaves(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            tmp = Path(raw)
            graph = FakeGraph()
            result = await self._run(tmp, graph)
            expected_fp = jury_fingerprint(_settings(), "grid")
            self.assertEqual(result["jury_fingerprint"], expected_fp)
            self.assertFalse(result["stopped"])
            # soft_met : critère +5 voté oui par 3/3, critère −3 voté non → 5/5 = 1.0
            for config in CONFIGS:
                compact = _rows(tmp / "out" / f"{config}_clinical_adequacy.jsonl")
                self.assertEqual([row["id"] for row in compact], list(IDS))
                for row in compact:
                    self.assertEqual(row["clinical_adequacy"], 1.0)
                    self.assertEqual(row["jury_fingerprint"], expected_fp)
                for row in _rows(tmp / "out" / f"{config}.jsonl"):
                    self.assertIn("scored_at", row)
            # entrelacement : les 3 configs d'un id passent avant l'id suivant
            ids_in_call_order = [item_id for _, item_id in graph.calls]
            self.assertEqual(ids_in_call_order, sorted(ids_in_call_order))
            self.assertEqual(len(graph.calls), len(CONFIGS) * len(IDS))

    async def test_incomplete_jury_has_no_score_and_is_retried(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            tmp = Path(raw)
            graph = FakeGraph(fail={("a_hb", 1)}, fail_times=1)
            await self._run(tmp, graph, retry_passes=1)
            detail = [row for row in _rows(tmp / "out" / "a_hb.jsonl") if row["id"] == 1]
            self.assertEqual(len(detail), 2)
            self.assertIsNone(detail[0]["fused_score"])
            self.assertEqual(detail[0]["fused"]["skip_reason"], SKIP_INCOMPLETE_JURY)
            self.assertEqual(detail[0]["fused"]["incomplete_judges"], ["judge_2"])
            compact = {row["id"]: row for row in _rows(tmp / "out" / "a_hb_clinical_adequacy.jsonl")}
            self.assertEqual(compact[1]["clinical_adequacy"], 1.0)

    async def test_never_scores_with_two_judges(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            tmp = Path(raw)
            graph = FakeGraph(fail={("b_hb", 2)}, fail_times=None)
            await self._run(tmp, graph, retry_passes=1)
            compact = {row["id"]: row for row in _rows(tmp / "out" / "b_hb_clinical_adequacy.jsonl")}
            self.assertIsNone(compact[2]["clinical_adequacy"])
            self.assertEqual(compact[3]["clinical_adequacy"], 1.0)

    async def test_truncated_judge_neither_pauses_nor_is_retried(self) -> None:
        """Sortie tronquée : aucune pause (n_pauses == 0), pas de nouvelle passe."""
        with tempfile.TemporaryDirectory() as raw:
            tmp = Path(raw)
            graph = TruncatingGraph(truncated={("a_hb", i) for i in IDS})
            result = await self._run(tmp, graph, retry_passes=2)
            self.assertEqual(result["n_pauses"], 0)
            self.assertFalse(result["stopped"])
            self.assertEqual(result["early_stop"], {})
            self.assertEqual(sorted(graph.calls).count(("a_hb", 0)), 1)  # pas réessayé
            row = _rows(tmp / "out" / "a_hb.jsonl")[0]
            self.assertEqual(row["fused"]["failure_kind"], "deterministic")
            self.assertEqual(row["fused"]["failure_kinds"], {"judge_0": "deterministic"})
            self.assertIsNone(row["fused_score"])
            for config in ("a_bis_hb", "b_hb"):
                compact = _rows(tmp / "out" / f"{config}_clinical_adequacy.jsonl")
                self.assertTrue(all(item["clinical_adequacy"] == 1.0 for item in compact))

    async def test_repeated_truncation_stops_early_with_few_calls(self) -> None:
        ids = tuple(range(30))
        with tempfile.TemporaryDirectory() as raw:
            tmp = Path(raw)
            graph = TruncatingGraph(truncated={(config, i) for config in CONFIGS for i in ids})
            result = await self._run(
                tmp,
                graph,
                inputs=_write_inputs(tmp, ids),
                examples=_examples(ids),
                early_stop_min_attempts=20,
                early_stop_rate=0.2,
            )
            self.assertEqual(set(result["early_stop"]), {"judge_0"})
            self.assertEqual(result["n_pauses"], 0)
            self.assertGreaterEqual(len(graph.calls), 20)
            self.assertLess(len(graph.calls), len(CONFIGS) * len(ids))

    async def test_transient_failures_still_pause(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            tmp = Path(raw)
            ids = tuple(range(3))
            graph = FakeGraph(fail={(config, i) for config in CONFIGS for i in ids}, fail_times=None)
            result = await self._run(
                tmp, graph, inputs=_write_inputs(tmp, ids), examples=_examples(ids), retry_passes=0
            )
            self.assertGreaterEqual(result["n_pauses"], 1)
            self.assertEqual(result["early_stop"], {})

    async def test_missing_input_file_stops_before_any_call(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            tmp = Path(raw)
            paths, meta = _write_inputs(tmp)
            graph = FakeGraph()
            with self.assertRaises(SystemExit) as ctx:
                await self._run(tmp, graph, inputs=([tmp / "path" / "a_hb.jsonl", *paths[1:]], meta))
            self.assertIn("introuvable", str(ctx.exception))
            with self.assertRaises(SystemExit):
                await self._run(tmp, graph, inputs=(paths, tmp / "absent_meta.jsonl"))
            self.assertEqual(graph.calls, [])
            self.assertFalse((tmp / "out").exists())

    async def test_resume_skips_done_rows(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            tmp = Path(raw)
            inputs = _write_inputs(tmp)
            await self._run(tmp, FakeGraph(), inputs=inputs)
            second = FakeGraph()
            await self._run(tmp, second, inputs=inputs)
            self.assertEqual(second.calls, [])

    async def test_resume_refuses_another_jury(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            tmp = Path(raw)
            inputs = _write_inputs(tmp)
            await self._run(tmp, FakeGraph(), inputs=inputs)
            changed = _settings()
            changed.judge_temperature = 0.7
            graph = FakeGraph()
            with self.assertRaises(SystemExit) as ctx:
                await self._run(tmp, graph, inputs=inputs, settings=changed)
            self.assertIn("empreinte", str(ctx.exception.code))
            self.assertEqual(graph.calls, [])

    async def test_breaker_pauses_then_stops_campaign(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            tmp = Path(raw)
            ids = tuple(range(8))
            inputs = _write_inputs(tmp, ids)
            always = {(config, item_id) for config in CONFIGS for item_id in ids}
            graph = FakeGraph(fail=always, fail_times=None)
            result = await self._run(
                tmp,
                graph,
                inputs=inputs,
                examples=_examples(ids),
                pause_seconds=(0.0,),
            )
            self.assertTrue(result["stopped"])
            self.assertEqual(result["n_pauses"], 1)
            # 5 échecs → pause, 5 échecs → arrêt : 10 appels sur 24
            self.assertEqual(len(graph.calls), 10)

    async def test_failure_rate_alert(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            tmp = Path(raw)
            graph = FakeGraph(fail={("a_hb", 0)}, fail_times=None)
            result = await self._run(tmp, graph, retry_passes=0)
            alert = result["failure_alerts"]["judge_2"]
            self.assertEqual(alert["n_incomplete"], 1)
            self.assertEqual(alert["n"], len(CONFIGS) * len(IDS))
            self.assertNotIn("judge_0", result["failure_alerts"])


class InterleaveTests(unittest.TestCase):
    def test_order_is_by_id_then_seeded_shuffle(self) -> None:
        pending = {
            config: {item_id: {"id": item_id} for item_id in range(20)}
            for config in CONFIGS
        }
        tasks = interleaved_tasks(pending, seed=0)
        ids = [row["id"] for _, row in tasks]
        self.assertEqual(ids, sorted(ids))
        firsts = {tasks[3 * item_id][0] for item_id in range(20)}
        self.assertGreater(len(firsts), 1)  # l'ordre des configs varie selon l'id
        self.assertEqual(tasks, interleaved_tasks(pending, seed=0))


class MainExitCodeTests(unittest.TestCase):
    def test_exit_code_2_on_degraded_jury(self) -> None:
        async def fake_run_exam(**_kwargs):
            return {"stopped": False, "failure_alerts": {"judge_2": {}}}

        with patch("healthbench_judges.run_exam.run_exam", fake_run_exam):
            with self.assertRaises(SystemExit) as ctx:
                main(["--responses", "a.jsonl", "--meta", "m.jsonl", "--out-dir", "o"])
        self.assertEqual(ctx.exception.code, 2)

    def test_exit_code_3_when_stopped(self) -> None:
        async def fake_run_exam(**_kwargs):
            return {"stopped": True, "failure_alerts": {}}

        with patch("healthbench_judges.run_exam.run_exam", fake_run_exam):
            with self.assertRaises(SystemExit) as ctx:
                main(["--responses", "a.jsonl", "--meta", "m.jsonl", "--out-dir", "o"])
        self.assertEqual(ctx.exception.code, 3)


if __name__ == "__main__":
    unittest.main()
