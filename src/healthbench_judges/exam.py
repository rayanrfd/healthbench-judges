from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from healthbench_judges.schemas import HealthBenchExample

SKIP_MISSING_META = "missing_meta"
SKIP_MISSING_HEALTHBENCH = "missing_healthbench_example"


@dataclass(frozen=True)
class ExamLookup:
    item_id: int
    prompt_id: str | None
    theme: str | None
    example: HealthBenchExample | None
    skip_reason: str | None


def load_meta_by_id(rows: list[dict[str, Any]]) -> dict[int, dict[str, Any]]:
    mapping: dict[int, dict[str, Any]] = {}
    for row in rows:
        mapping[int(row["id"])] = row
    return mapping


def lookup_exam_item(
    item_id: int,
    meta_by_id: dict[int, dict[str, Any]],
    examples_by_prompt: dict[str, HealthBenchExample],
) -> ExamLookup:
    meta = meta_by_id.get(item_id)
    if meta is None:
        return ExamLookup(
            item_id=item_id,
            prompt_id=None,
            theme=None,
            example=None,
            skip_reason=SKIP_MISSING_META,
        )
    prompt_id = meta.get("prompt_id")
    prompt_id_str = None if prompt_id in (None, "") else str(prompt_id)
    theme = meta.get("theme")
    theme_str = None if theme in (None, "") else str(theme)
    if prompt_id_str is None:
        return ExamLookup(
            item_id=item_id,
            prompt_id=None,
            theme=theme_str,
            example=None,
            skip_reason=SKIP_MISSING_HEALTHBENCH,
        )
    example = examples_by_prompt.get(prompt_id_str)
    if example is None:
        return ExamLookup(
            item_id=item_id,
            prompt_id=prompt_id_str,
            theme=theme_str,
            example=None,
            skip_reason=SKIP_MISSING_HEALTHBENCH,
        )
    return ExamLookup(
        item_id=item_id,
        prompt_id=prompt_id_str,
        theme=theme_str,
        example=example,
        skip_reason=None,
    )
