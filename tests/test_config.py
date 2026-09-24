from __future__ import annotations

import unittest

from healthbench_judges.config import get_settings, pinned_judge_providers

MODELS = (
    "z-ai/glm-5.3-flash",
    "deepseek/deepseek-v4.1-flash",
    "google/gemini-3.1-flash-lite",
)
PINNED = {
    "z-ai/glm-5.3-flash": ["z-ai/fp8"],
    "deepseek/deepseek-v4.1-flash": ["deepseek"],
    "google/gemini-3.1-flash-lite": ["google-ai-studio"],
}


class PinnedProviderTests(unittest.TestCase):
    def test_accepts_one_slug_per_judge(self) -> None:
        cleaned = pinned_judge_providers(MODELS, PINNED)
        self.assertEqual(cleaned["z-ai/glm-5.3-flash"], ["z-ai/fp8"])

    def test_rejects_missing_judge(self) -> None:
        incomplete = {
            "z-ai/glm-5.3-flash": ["z-ai/fp8"],
            "deepseek/deepseek-v4.1-flash": ["deepseek"],
        }
        with self.assertRaises(ValueError) as ctx:
            pinned_judge_providers(MODELS, incomplete)
        self.assertIn("JUDGE_PROVIDERS", str(ctx.exception))
        self.assertIn("google/gemini-3.1-flash-lite", str(ctx.exception))

    def test_rejects_two_slugs_for_one_judge(self) -> None:
        too_many = {
            **PINNED,
            "z-ai/glm-5.3-flash": ["z-ai/fp8", "together"],
        }
        with self.assertRaises(ValueError) as ctx:
            pinned_judge_providers(MODELS, too_many)
        self.assertIn("exactement un slug", str(ctx.exception))

    def test_get_settings_loads_pinned_providers(self) -> None:
        settings = get_settings()
        for model in settings.judge_models:
            self.assertEqual(len(settings.judge_providers[model]), 1)


if __name__ == "__main__":
    unittest.main()
