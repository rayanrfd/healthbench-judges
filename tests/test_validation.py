from __future__ import annotations

import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

from healthbench_judges.graph.nodes import make_judge_node
from healthbench_judges.llm import (
    JudgeCallResult,
    ainvoke_judge_verdict,
    extract_call_metadata,
    provider_preferences,
)
from healthbench_judges.schemas import CriterionResult, JudgeOutput, JudgeVerdict
from healthbench_judges.validation import validate_coverage


def _result(criterion_id: int, met: bool = True) -> CriterionResult:
    return CriterionResult(
        criterion_id=criterion_id,
        explanation=f"id {criterion_id}",
        criteria_met=met,
    )


class ValidateCoverageTests(unittest.TestCase):
    def test_keeps_first_drops_duplicates_and_out_of_range(self) -> None:
        verdict = JudgeVerdict(
            results=[
                _result(0, True),
                _result(0, False),
                _result(1, True),
                _result(9, True),
            ]
        )
        clean, missing, duplicates, out_of_range = validate_coverage(verdict, 3)
        self.assertEqual([item.criterion_id for item in clean.results], [0, 1])
        self.assertTrue(clean.results[0].criteria_met)
        self.assertEqual(missing, [2])
        self.assertEqual(duplicates, [0])
        self.assertEqual(out_of_range, [9])

    def test_complete_coverage(self) -> None:
        verdict = JudgeVerdict(results=[_result(1, False), _result(0, True)])
        clean, missing, duplicates, out_of_range = validate_coverage(verdict, 2)
        self.assertEqual([item.criterion_id for item in clean.results], [0, 1])
        self.assertEqual(missing, [])
        self.assertEqual(duplicates, [])
        self.assertEqual(out_of_range, [])


class JudgeOutputCompatTests(unittest.TestCase):
    def test_old_json_gets_diagnostic_defaults(self) -> None:
        output = JudgeOutput.model_validate(
            {
                "judge_id": "judge_0",
                "model": "m",
                "verdict": {"results": []},
            }
        )
        self.assertEqual(output.attempts, 1)
        self.assertIsNone(output.finish_reason)
        self.assertIsNone(output.provider)
        self.assertIsNone(output.provider_source)
        self.assertEqual(output.missing_ids, [])
        self.assertEqual(output.duplicate_ids, [])
        self.assertEqual(output.out_of_range_ids, [])


class MetadataTests(unittest.TestCase):
    def test_reads_finish_reason_and_provider(self) -> None:
        raw = SimpleNamespace(
            response_metadata={"finish_reason": "length", "provider": "z-ai"}
        )
        finish, provider, cost = extract_call_metadata({"raw": raw})
        self.assertEqual(finish, "length")
        self.assertEqual(provider, "z-ai")
        self.assertIsNone(cost)

    def test_ignores_literal_openrouter_model_provider(self) -> None:
        raw = SimpleNamespace(
            response_metadata={
                "finish_reason": "stop",
                "model_provider": "openrouter",
            }
        )
        finish, provider, _cost = extract_call_metadata(raw)
        self.assertEqual(finish, "stop")
        self.assertIsNone(provider)

    def test_nested_generation_info_provider_is_kept_if_upstream(self) -> None:
        raw = SimpleNamespace(
            response_metadata={"model_provider": "openrouter"},
            generation_info={"finish_reason": "length", "provider": "Google"},
        )
        finish, provider, _cost = extract_call_metadata(raw)
        self.assertEqual(finish, "length")
        self.assertEqual(provider, "Google")

    def test_provider_preferences_disable_fallbacks(self) -> None:
        settings = SimpleNamespace(
            judge_providers={"z-ai/glm-5.3-flash": ["z-ai"]}
        )
        self.assertEqual(
            provider_preferences("z-ai/glm-5.3-flash", settings),  # type: ignore[arg-type]
            {"order": ["z-ai"], "allow_fallbacks": False},
        )
        self.assertEqual(
            provider_preferences("other/model", settings),  # type: ignore[arg-type]
            None,
        )

    def test_reads_cost(self) -> None:
        raw = SimpleNamespace(
            response_metadata={"finish_reason": "stop", "provider": "z-ai", "cost": 0.012}
        )
        finish, provider, cost = extract_call_metadata(raw)
        self.assertEqual(finish, "stop")
        self.assertEqual(provider, "z-ai")
        self.assertEqual(cost, 0.012)


class JudgeRetryTests(unittest.IsolatedAsyncioTestCase):
    async def test_retries_on_missing_ids_then_keeps_partial(self) -> None:
        settings = SimpleNamespace(judge_max_attempts=3)
        partial = JudgeCallResult(
            verdict=JudgeVerdict(results=[_result(0, True)]),
            finish_reason="stop",
            provider="z-ai",
        )
        node = make_judge_node(0, "z-ai/glm-5.3-flash")
        state = {
            "messages": [{"role": "user", "content": "hi"}],
            "rubrics": [
                {"criterion": "a", "points": 1.0},
                {"criterion": "b", "points": 1.0},
            ],
            "response": "ok",
        }
        with (
            patch("healthbench_judges.graph.nodes.get_settings", return_value=settings),
            patch(
                "healthbench_judges.graph.nodes.ainvoke_judge_verdict",
                new=AsyncMock(return_value=partial),
            ) as mocked,
            patch(
                "healthbench_judges.graph.nodes.asyncio.sleep",
                new=AsyncMock(),
            ) as slept,
        ):
            result = await node(state)

        self.assertEqual(mocked.await_count, 3)
        self.assertEqual([call.args[0] for call in slept.await_args_list], [1.0, 2.0])
        output = result["judge_outputs"][0]
        self.assertIsNone(output["error"])
        self.assertEqual(output["missing_ids"], [1])
        self.assertEqual(output["attempts"], 3)
        self.assertEqual(output["finish_reason"], "stop")
        self.assertEqual(output["provider"], "z-ai")
        self.assertEqual(len(output["verdict"]["results"]), 1)

    async def test_retries_until_complete_coverage(self) -> None:
        settings = SimpleNamespace(judge_max_attempts=3)
        incomplete = JudgeCallResult(
            verdict=JudgeVerdict(results=[_result(0, True)]),
            finish_reason="stop",
            provider="z-ai",
        )
        complete = JudgeCallResult(
            verdict=JudgeVerdict(results=[_result(0, True), _result(1, False)]),
            finish_reason="stop",
            provider="z-ai",
        )
        node = make_judge_node(0, "z-ai/glm-5.3-flash")
        with (
            patch("healthbench_judges.graph.nodes.get_settings", return_value=settings),
            patch(
                "healthbench_judges.graph.nodes.ainvoke_judge_verdict",
                new=AsyncMock(side_effect=[incomplete, complete]),
            ),
            patch("healthbench_judges.graph.nodes.asyncio.sleep", new=AsyncMock()),
        ):
            result = await node(
                {
                    "messages": [{"role": "user", "content": "hi"}],
                    "rubrics": [
                        {"criterion": "a", "points": 1.0},
                        {"criterion": "b", "points": 1.0},
                    ],
                    "response": "ok",
                }
            )
        output = result["judge_outputs"][0]
        self.assertEqual(output["attempts"], 2)
        self.assertEqual(output["missing_ids"], [])
        self.assertEqual(len(output["verdict"]["results"]), 2)

    async def test_keeps_best_partial_and_its_metadata(self) -> None:
        settings = SimpleNamespace(judge_max_attempts=3)
        first = JudgeCallResult(
            verdict=JudgeVerdict(results=[_result(0, True), _result(2, True)]),
            finish_reason="stop",
            provider="z-ai",
        )
        second = JudgeCallResult(
            verdict=JudgeVerdict(results=[_result(0, True)]),
            finish_reason="length",
            provider="other",
        )
        node = make_judge_node(0, "z-ai/glm-5.3-flash")
        with (
            patch("healthbench_judges.graph.nodes.get_settings", return_value=settings),
            patch(
                "healthbench_judges.graph.nodes.ainvoke_judge_verdict",
                new=AsyncMock(side_effect=[first, second, RuntimeError("boom")]),
            ),
            patch("healthbench_judges.graph.nodes.asyncio.sleep", new=AsyncMock()),
        ):
            result = await node(
                {
                    "messages": [{"role": "user", "content": "hi"}],
                    "rubrics": [
                        {"criterion": "a", "points": 1.0},
                        {"criterion": "b", "points": 1.0},
                        {"criterion": "c", "points": 1.0},
                    ],
                    "response": "ok",
                }
            )
        output = result["judge_outputs"][0]
        self.assertEqual(output["missing_ids"], [1])
        # Le 2e essai est tronqué : on s'arrête là (pas de 3e appel).
        self.assertEqual(output["attempts"], 2)
        self.assertEqual(output["finish_reason"], "stop")
        self.assertEqual(output["provider"], "z-ai")
        self.assertIsNone(output["error"])

    async def test_per_criterion_reindexes_zero_to_real_id(self) -> None:
        settings = SimpleNamespace(judge_max_attempts=1, judge_mode="per_criterion")
        node = make_judge_node(0, "z-ai/glm-5.3-flash")
        with (
            patch("healthbench_judges.graph.nodes.get_settings", return_value=settings),
            patch(
                "healthbench_judges.graph.nodes.ainvoke_judge_verdict",
                new=AsyncMock(
                    side_effect=[
                        JudgeCallResult(
                            verdict=JudgeVerdict(results=[_result(0, True)]),
                            provider="z-ai",
                            provider_source="observed",
                        ),
                        JudgeCallResult(
                            verdict=JudgeVerdict(results=[_result(0, False)]),
                            provider="z-ai",
                            provider_source="pinned_fallback",
                        ),
                    ]
                ),
            ),
        ):
            result = await node(
                {
                    "messages": [{"role": "user", "content": "hi"}],
                    "rubrics": [
                        {"criterion": "a", "points": 1.0},
                        {"criterion": "b", "points": -4.0},
                    ],
                    "response": "ok",
                    "judge_mode": "per_criterion",
                }
            )
        output = result["judge_outputs"][0]
        ids = [item["criterion_id"] for item in output["verdict"]["results"]]
        self.assertEqual(ids, [0, 1])
        self.assertTrue(output["verdict"]["results"][0]["criteria_met"])
        self.assertFalse(output["verdict"]["results"][1]["criteria_met"])
        self.assertEqual(output["provider_source"], "pinned_fallback")

    async def test_records_error_when_every_attempt_is_empty(self) -> None:
        settings = SimpleNamespace(judge_max_attempts=2)
        node = make_judge_node(1, "deepseek/deepseek-v4.1-flash")
        state = {
            "messages": [{"role": "user", "content": "hi"}],
            "rubrics": [{"criterion": "a", "points": 1.0}],
            "response": "ok",
        }
        with (
            patch("healthbench_judges.graph.nodes.get_settings", return_value=settings),
            patch(
                "healthbench_judges.graph.nodes.ainvoke_judge_verdict",
                new=AsyncMock(return_value=JudgeCallResult(verdict=None, finish_reason="length")),
            ),
            patch("healthbench_judges.graph.nodes.asyncio.sleep", new=AsyncMock()),
        ):
            result = await node(state)

        output = result["judge_outputs"][0]
        self.assertIsNotNone(output["error"])
        self.assertIn("no parseable judge JSON", output["error"])
        self.assertIn("finish_reason=length", output["error"])
        # Une sortie tronquée n'est pas relancée : même prompt, même longueur.
        self.assertEqual(output["attempts"], 1)
        self.assertEqual(output["finish_reason"], "length")
        self.assertEqual(output["verdict"]["results"], [])

    async def test_empty_response_does_not_call_the_api(self) -> None:
        node = make_judge_node(0, "z-ai/glm-5.3-flash")
        with patch(
            "healthbench_judges.graph.nodes.ainvoke_judge_verdict",
            new=AsyncMock(),
        ) as mocked:
            result = await node(
                {
                    "messages": [{"role": "user", "content": "hi"}],
                    "rubrics": [{"criterion": "a", "points": 1.0}],
                    "response": "   \n",
                }
            )
        mocked.assert_not_awaited()
        output = result["judge_outputs"][0]
        self.assertEqual(output["error"], "empty_response")
        self.assertEqual(output["verdict"]["results"], [])

    async def test_retries_when_provider_missing_then_succeeds(self) -> None:
        settings = SimpleNamespace(judge_max_attempts=3)
        node = make_judge_node(0, "z-ai/glm-5.3-flash")
        missing = JudgeCallResult(
            verdict=JudgeVerdict(results=[_result(0, True)]),
            finish_reason="stop",
            provider=None,
        )
        ok = JudgeCallResult(
            verdict=JudgeVerdict(results=[_result(0, True)]),
            finish_reason="stop",
            provider="z-ai",
            provider_source="observed",
            cost=0.01,
        )
        with (
            patch("healthbench_judges.graph.nodes.get_settings", return_value=settings),
            patch(
                "healthbench_judges.graph.nodes.ainvoke_judge_verdict",
                new=AsyncMock(side_effect=[missing, ok]),
            ),
            patch("healthbench_judges.graph.nodes.asyncio.sleep", new=AsyncMock()),
        ):
            result = await node(
                {
                    "messages": [{"role": "user", "content": "hi"}],
                    "rubrics": [{"criterion": "a", "points": 1.0}],
                    "response": "ok",
                }
            )
        output = result["judge_outputs"][0]
        self.assertEqual(output["attempts"], 2)
        self.assertEqual(output["provider"], "z-ai")
        self.assertEqual(output["provider_source"], "observed")
        self.assertEqual(output["cost"], 0.01)
        self.assertIsNone(output["error"])


def _judge_settings() -> SimpleNamespace:
    return SimpleNamespace(
        openrouter_api_key="test-key",
        judge_temperature=0.0,
        judge_max_tokens=16000,
        judge_providers={},
    )


class AinvokeJudgeVerdictTests(unittest.IsolatedAsyncioTestCase):
    async def test_truncated_raw_message_keeps_finish_reason(self) -> None:
        structured = MagicMock()
        structured.ainvoke = AsyncMock(side_effect=RuntimeError("no tools"))
        chat = MagicMock()
        chat.with_structured_output.return_value = structured
        chat.ainvoke = AsyncMock(
            return_value=SimpleNamespace(
                content='{"results": [{"criterion_id": 0, "explanation": "tru',
                response_metadata={"finish_reason": "length", "provider": "z-ai"},
            )
        )
        with patch("healthbench_judges.llm.ChatOpenRouter", return_value=chat):
            result = await ainvoke_judge_verdict(
                "z-ai/glm-5.3-flash",
                [("human", "hi")],
                settings=_judge_settings(),  # type: ignore[arg-type]
            )
        self.assertIsNone(result.verdict)
        self.assertEqual(result.finish_reason, "length")
        self.assertEqual(result.provider, "z-ai")
        self.assertEqual(result.provider_source, "observed")

    async def test_raw_call_exception_propagates(self) -> None:
        structured = MagicMock()
        structured.ainvoke = AsyncMock(side_effect=RuntimeError("no tools"))
        chat = MagicMock()
        chat.with_structured_output.return_value = structured
        chat.ainvoke = AsyncMock(side_effect=RuntimeError("network down"))
        with patch("healthbench_judges.llm.ChatOpenRouter", return_value=chat):
            with self.assertRaises(RuntimeError) as ctx:
                await ainvoke_judge_verdict(
                    "z-ai/glm-5.3-flash",
                    [("human", "hi")],
                    settings=_judge_settings(),  # type: ignore[arg-type]
                )
        self.assertEqual(str(ctx.exception), "network down")

    async def test_missing_provider_raises_after_all_methods(self) -> None:
        verdict = JudgeVerdict(results=[_result(0, True)])
        structured = MagicMock()
        structured.ainvoke = AsyncMock(
            return_value={
                "parsed": verdict,
                "raw": SimpleNamespace(
                    content="",
                    response_metadata={"finish_reason": "stop"},
                ),
            }
        )
        chat = MagicMock()
        chat.with_structured_output.return_value = structured
        chat.ainvoke = AsyncMock(
            return_value=SimpleNamespace(
                content=(
                    '{"results":[{"criterion_id":0,"explanation":"ok",'
                    '"criteria_met":true}]}'
                ),
                response_metadata={"finish_reason": "stop"},
            )
        )
        with patch("healthbench_judges.llm.ChatOpenRouter", return_value=chat):
            with self.assertRaises(RuntimeError) as ctx:
                await ainvoke_judge_verdict(
                    "z-ai/glm-5.3-flash",
                    [("human", "hi")],
                    settings=_judge_settings(),  # type: ignore[arg-type]
                )
        self.assertIn("upstream provider", str(ctx.exception))

    async def test_falls_back_to_pinned_slug_when_metadata_omits_provider(self) -> None:
        verdict = JudgeVerdict(results=[_result(0, True)])
        structured = MagicMock()
        structured.ainvoke = AsyncMock(
            return_value={
                "parsed": verdict,
                "raw": SimpleNamespace(
                    content="",
                    response_metadata={"finish_reason": "stop", "cost": 0.002},
                ),
            }
        )
        chat = MagicMock()
        chat.with_structured_output.return_value = structured
        settings = SimpleNamespace(
            openrouter_api_key="test-key",
            judge_temperature=0.0,
            judge_max_tokens=16000,
            judge_providers={"z-ai/glm-5.3-flash": ["z-ai/fp8"]},
        )
        with patch("healthbench_judges.llm.ChatOpenRouter", return_value=chat):
            result = await ainvoke_judge_verdict(
                "z-ai/glm-5.3-flash",
                [("human", "hi")],
                settings=settings,  # type: ignore[arg-type]
            )
        self.assertIsNotNone(result.verdict)
        self.assertEqual(result.provider, "z-ai/fp8")
        self.assertEqual(result.provider_source, "pinned_fallback")
        self.assertEqual(result.cost, 0.002)


if __name__ == "__main__":
    unittest.main()
