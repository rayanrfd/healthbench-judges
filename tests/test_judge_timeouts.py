"""Délai par appel, arrêt sur troncature et totaux (coût, appels, durée, tokens)."""
from __future__ import annotations

import asyncio
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

from healthbench_judges.graph.nodes import make_judge_node
from healthbench_judges.llm import JudgeCallResult, JudgeCallTimeout, ainvoke_judge_verdict
from healthbench_judges.run_exam import judge_usage
from healthbench_judges.schemas import CriterionResult, JudgeVerdict

STATE = {
    "messages": [{"role": "user", "content": "hi"}],
    "rubrics": [{"criterion": "a", "points": 1.0}],
    "response": "ok",
}


def _verdict() -> JudgeVerdict:
    return JudgeVerdict(
        results=[CriterionResult(criterion_id=0, explanation="ok", criteria_met=True)]
    )


def _llm_settings(timeout: float | None = 300.0) -> SimpleNamespace:
    return SimpleNamespace(
        openrouter_api_key="test-key",
        judge_temperature=0.0,
        judge_max_tokens=32000,
        judge_providers={},
        judge_call_timeout_s=timeout,
    )


def _raw(content: str, *, finish: str = "stop", provider: str | None = "alibaba",
         cost: float | None = None, tokens: int | None = None) -> SimpleNamespace:
    meta: dict = {"finish_reason": finish}
    if provider:
        meta["provider"] = provider
    if cost is not None:
        meta["cost"] = cost
    usage = None if tokens is None else {"output_tokens": tokens}
    return SimpleNamespace(content=content, response_metadata=meta, usage_metadata=usage)


class LlmCallTests(unittest.IsolatedAsyncioTestCase):
    async def test_timeout_raises_and_skips_other_methods(self) -> None:
        async def slow(_messages):
            await asyncio.sleep(1.0)

        structured = MagicMock()
        structured.ainvoke = slow
        chat = MagicMock()
        chat.with_structured_output.return_value = structured
        chat.ainvoke = AsyncMock()
        with patch("healthbench_judges.llm.ChatOpenRouter", return_value=chat):
            with self.assertRaises(JudgeCallTimeout) as ctx:
                await ainvoke_judge_verdict(
                    "qwen/qwen3.5-plus-02-15", [("human", "hi")],
                    settings=_llm_settings(timeout=0.05),  # type: ignore[arg-type]
                )
        self.assertIn("timed out", str(ctx.exception))
        self.assertEqual(chat.with_structured_output.call_count, 1)
        chat.ainvoke.assert_not_awaited()

    async def test_truncated_structured_call_stops_immediately(self) -> None:
        structured = MagicMock()
        structured.ainvoke = AsyncMock(
            return_value={"parsed": None,
                          "raw": _raw('{"results": [', finish="length", cost=0.01)}
        )
        chat = MagicMock()
        chat.with_structured_output.return_value = structured
        chat.ainvoke = AsyncMock()
        with patch("healthbench_judges.llm.ChatOpenRouter", return_value=chat):
            result = await ainvoke_judge_verdict(
                "qwen/qwen3.5-plus-02-15", [("human", "hi")],
                settings=_llm_settings(),  # type: ignore[arg-type]
            )
        self.assertIsNone(result.verdict)
        self.assertEqual(result.finish_reason, "length")
        self.assertEqual(result.n_calls, 1)
        self.assertEqual(result.cost, 0.01)
        self.assertEqual(chat.with_structured_output.call_count, 1)
        chat.ainvoke.assert_not_awaited()

    async def test_cost_and_tokens_summed_over_methods(self) -> None:
        bad = {"parsed": None, "raw": _raw("not json", cost=0.01, tokens=100)}
        good = {"parsed": _verdict(), "raw": _raw("", cost=0.02, tokens=50)}
        structured = MagicMock()
        structured.ainvoke = AsyncMock(side_effect=[bad, good])
        chat = MagicMock()
        chat.with_structured_output.return_value = structured
        with patch("healthbench_judges.llm.ChatOpenRouter", return_value=chat):
            result = await ainvoke_judge_verdict(
                "qwen/qwen3.5-plus-02-15", [("human", "hi")],
                settings=_llm_settings(),  # type: ignore[arg-type]
            )
        self.assertIsNotNone(result.verdict)
        self.assertEqual(result.n_calls, 2)
        self.assertAlmostEqual(result.cost, 0.03)
        self.assertEqual(result.output_tokens, 150)


class NodeRetryTests(unittest.IsolatedAsyncioTestCase):
    async def _run(self, side_effect, attempts: int = 3):
        settings = SimpleNamespace(judge_max_attempts=attempts)
        node = make_judge_node(0, "qwen/qwen3.5-plus-02-15")
        mocked = AsyncMock(side_effect=side_effect)
        with (
            patch("healthbench_judges.graph.nodes.get_settings", return_value=settings),
            patch("healthbench_judges.graph.nodes.ainvoke_judge_verdict", new=mocked),
            patch("healthbench_judges.graph.nodes.asyncio.sleep", new=AsyncMock()),
        ):
            result = await node(dict(STATE))
        return result["judge_outputs"][0], mocked

    async def test_unparseable_but_not_truncated_is_retried(self) -> None:
        empty = JudgeCallResult(verdict=None, finish_reason="stop", provider="alibaba")
        output, mocked = await self._run([empty, empty], attempts=2)
        self.assertEqual(mocked.await_count, 2)
        self.assertEqual(output["attempts"], 2)

    async def test_truncated_is_not_retried(self) -> None:
        cut = JudgeCallResult(verdict=None, finish_reason="length", provider="alibaba",
                              cost=0.05, n_calls=1, output_tokens=32000)
        output, mocked = await self._run([cut, cut, cut])
        self.assertEqual(mocked.await_count, 1)
        self.assertEqual(output["cost"], 0.05)
        self.assertEqual(output["output_tokens"], 32000)
        self.assertEqual(output["finish_reason"], "length")

    async def test_timeout_is_retried_and_counted(self) -> None:
        ok = JudgeCallResult(verdict=_verdict(), finish_reason="stop", provider="alibaba",
                             provider_source="observed", cost=0.01, n_calls=1,
                             output_tokens=40)
        output, mocked = await self._run(
            [JudgeCallTimeout("qwen: judge call timed out after 300s"), ok]
        )
        self.assertEqual(mocked.await_count, 2)
        self.assertIsNone(output["error"])
        self.assertEqual(output["attempts"], 2)
        self.assertEqual(output["n_calls"], 2)
        self.assertEqual(output["cost"], 0.01)
        self.assertIsNotNone(output["duration_s"])

    async def test_cost_summed_over_attempts(self) -> None:
        missing_provider = JudgeCallResult(verdict=_verdict(), finish_reason="stop",
                                           provider=None, cost=0.02, n_calls=3)
        ok = JudgeCallResult(verdict=_verdict(), finish_reason="stop", provider="alibaba",
                             provider_source="observed", cost=0.01, n_calls=1)
        output, _ = await self._run([missing_provider, ok])
        self.assertAlmostEqual(output["cost"], 0.03)
        self.assertEqual(output["n_calls"], 4)

    async def test_all_timeouts_keep_error_and_calls(self) -> None:
        output, mocked = await self._run(
            [JudgeCallTimeout("timed out after 300s")] * 2, attempts=2
        )
        self.assertEqual(mocked.await_count, 2)
        self.assertIn("timed out", output["error"])
        self.assertEqual(output["n_calls"], 2)
        self.assertIsNone(output["cost"])


class JudgeUsageTests(unittest.TestCase):
    def test_sums_all_rows_including_retried_ones(self) -> None:
        def out(judge_id, cost, calls, dur, tokens):
            return {"judge_id": judge_id, "cost": cost, "n_calls": calls,
                    "duration_s": dur, "output_tokens": tokens}

        rows = [
            {"id": 1, "judge_outputs": [out("judge_0", 0.01, 1, 10.0, 100),
                                        out("judge_1", 0.02, 2, 30.0, 200)]},
            {"id": 1, "judge_outputs": [out("judge_0", 0.01, 1, 20.0, 100)]},
            {"id": 2, "judge_outputs": [{"judge_id": "judge_0"}]},  # ancien format
        ]
        usage = judge_usage(rows)
        self.assertEqual(usage["judge_0"]["n_outputs"], 3)
        self.assertEqual(usage["judge_0"]["n_calls"], 2)
        self.assertAlmostEqual(usage["judge_0"]["cost"], 0.02)
        self.assertEqual(usage["judge_0"]["output_tokens"], 200)
        self.assertEqual(usage["judge_0"]["duration_s_mean"], 15.0)
        self.assertEqual(usage["judge_0"]["duration_s_max"], 20.0)
        self.assertEqual(usage["judge_1"]["duration_s_max"], 30.0)


if __name__ == "__main__":
    unittest.main()
