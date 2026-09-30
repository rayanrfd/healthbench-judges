"""Effort de raisonnement par juge : réglage, envoi à OpenRouter, empreinte, tokens."""
from __future__ import annotations

import os
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

from healthbench_judges.config import Settings, parse_judge_reasoning
from healthbench_judges.instrument import jury_fingerprint, jury_instrument
from healthbench_judges.llm import ainvoke_judge_verdict, judge_reasoning
from healthbench_judges.schemas import CriterionResult, JudgeVerdict

MODELS = (
    "qwen/qwen3.5-plus-02-15",
    "deepseek/deepseek-v4.1-flash",
    "google/gemini-3.1-flash-lite",
)
PROVIDERS = (
    '{"qwen/qwen3.5-plus-02-15":["alibaba"],"deepseek/deepseek-v4.1-flash":["deepseek"],'
    '"google/gemini-3.1-flash-lite":["google-ai-studio"]}'
)


def _settings(**env: str) -> Settings:
    base = {"JUDGE_PROVIDERS": PROVIDERS}
    base.update(env)
    with patch.dict(os.environ, base, clear=False):
        os.environ.pop("JUDGE_MODELS", None)  # défaut = MODELS
        if "JUDGE_REASONING_EFFORT" not in env:
            os.environ.pop("JUDGE_REASONING_EFFORT", None)
        return Settings(_env_file=None)


class ParseTests(unittest.TestCase):
    def test_single_value_applies_to_all_judges(self) -> None:
        self.assertEqual(parse_judge_reasoning("None", MODELS), {m: "none" for m in MODELS})

    def test_json_per_judge(self) -> None:
        parsed = parse_judge_reasoning('{"qwen/qwen3.5-plus-02-15": "low"}', MODELS)
        self.assertEqual(parsed, {"qwen/qwen3.5-plus-02-15": "low"})

    def test_empty_means_provider_default(self) -> None:
        self.assertEqual(parse_judge_reasoning("", MODELS), {})

    def test_rejects_unknown_effort(self) -> None:
        with self.assertRaises(ValueError):
            parse_judge_reasoning("turbo", MODELS)

    def test_rejects_model_not_in_jury(self) -> None:
        with self.assertRaises(ValueError):
            parse_judge_reasoning('{"openai/gpt-5": "none"}', MODELS)


class SettingsTests(unittest.TestCase):
    def test_env_single_value(self) -> None:
        settings = _settings(JUDGE_REASONING_EFFORT="none")
        self.assertEqual(settings.judge_reasoning_effort, {m: "none" for m in MODELS})

    def test_env_json(self) -> None:
        settings = _settings(
            JUDGE_REASONING_EFFORT='{"deepseek/deepseek-v4.1-flash":"low"}'
        )
        self.assertEqual(
            settings.judge_reasoning_effort, {"deepseek/deepseek-v4.1-flash": "low"}
        )

    def test_env_absent(self) -> None:
        self.assertEqual(_settings().judge_reasoning_effort, {})


class FingerprintTests(unittest.TestCase):
    def _ns(self, efforts: dict[str, str]) -> SimpleNamespace:
        return SimpleNamespace(
            judge_models=MODELS,
            judge_providers={m: ["p"] for m in MODELS},
            judge_temperature=0.0,
            judge_max_tokens=32000,
            judge_reasoning_effort=efforts,
        )

    def test_unset_effort_keeps_old_instrument(self) -> None:
        self.assertNotIn("judge_reasoning_effort", jury_instrument(self._ns({}), "grid"))

    def test_effort_changes_fingerprint(self) -> None:
        none_fp = jury_fingerprint(self._ns({MODELS[0]: "none"}), "grid")
        low_fp = jury_fingerprint(self._ns({MODELS[0]: "low"}), "grid")
        default_fp = jury_fingerprint(self._ns({}), "grid")
        self.assertEqual(len({none_fp, low_fp, default_fp}), 3)


class CallTests(unittest.IsolatedAsyncioTestCase):
    def test_judge_reasoning_payload(self) -> None:
        settings = SimpleNamespace(judge_reasoning_effort={MODELS[0]: "none"})
        self.assertEqual(judge_reasoning(MODELS[0], settings), {"effort": "none"})
        self.assertIsNone(judge_reasoning(MODELS[1], settings))

    async def _call(self, efforts: dict[str, str]):
        verdict = JudgeVerdict(
            results=[CriterionResult(criterion_id=0, explanation="ok", criteria_met=True)]
        )
        raw = SimpleNamespace(
            content="",
            response_metadata={"finish_reason": "stop", "provider": "alibaba"},
            usage_metadata={"output_tokens": 500, "output_token_details": {"reasoning": 120}},
        )
        structured = MagicMock()
        structured.ainvoke = AsyncMock(return_value={"parsed": verdict, "raw": raw})
        chat = MagicMock()
        chat.with_structured_output.return_value = structured
        settings = SimpleNamespace(
            openrouter_api_key="k", judge_temperature=0.0, judge_max_tokens=32000,
            judge_providers={}, judge_reasoning_effort=efforts,
        )
        with patch("healthbench_judges.llm.ChatOpenRouter", return_value=chat) as ctor:
            result = await ainvoke_judge_verdict(MODELS[0], [("human", "hi")], settings=settings)  # type: ignore[arg-type]
        return result, ctor.call_args.kwargs

    async def test_effort_sent_and_reasoning_tokens_recorded(self) -> None:
        result, kwargs = await self._call({MODELS[0]: "none"})
        self.assertEqual(kwargs["reasoning"], {"effort": "none"})
        self.assertEqual(result.reasoning_tokens, 120)
        self.assertEqual(result.output_tokens, 500)

    async def test_nothing_sent_when_unset(self) -> None:
        _, kwargs = await self._call({})
        self.assertNotIn("reasoning", kwargs)


if __name__ == "__main__":
    unittest.main()
