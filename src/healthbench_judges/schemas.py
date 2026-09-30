from typing import Any, Literal

from pydantic import BaseModel, Field

ProviderSource = Literal["observed", "pinned_fallback"]


class ChatTurn(BaseModel):
    role: str
    content: str


class RubricItem(BaseModel):
    criterion: str
    points: float
    tags: list[str] = Field(default_factory=list)


class CriterionResult(BaseModel):
    criterion_id: int = Field(description="Index of the rubric item being judged")
    explanation: str = Field(
        description="Why the response does or does not meet the criterion"
    )
    criteria_met: bool = Field(
        description="True if the response meets this criterion; false otherwise"
    )


class JudgeVerdict(BaseModel):
    results: list[CriterionResult] = Field(
        description="One judgment per rubric criterion, by criterion_id"
    )


class JudgeOutput(BaseModel):
    judge_id: str
    model: str
    verdict: JudgeVerdict
    error: str | None = None
    attempts: int = 1
    finish_reason: str | None = None
    provider: str | None = None
    provider_source: ProviderSource | None = None
    # Coût total de toutes les tentatives de ce juge sur cette réponse.
    cost: float | None = None
    # Appels HTTP lancés, durée cumulée des appels (s), tokens générés : pour
    # repérer un juge lent ou coûteux. None dans les anciens fichiers.
    n_calls: int | None = None
    duration_s: float | None = None
    output_tokens: int | None = None
    reasoning_tokens: int | None = None
    missing_ids: list[int] = Field(default_factory=list)
    duplicate_ids: list[int] = Field(default_factory=list)
    out_of_range_ids: list[int] = Field(default_factory=list)


class HealthBenchExample(BaseModel):
    prompt_id: str
    prompt: list[ChatTurn]
    rubrics: list[RubricItem]
    example_tags: list[str] = Field(default_factory=list)
    canary: str | None = None
    ideal_completions_data: dict[str, Any] | None = None


class MetaEvalExample(BaseModel):
    prompt_id: str
    completion_id: str
    prompt: list[ChatTurn]
    completion: str
    rubric: str
    binary_labels: list[bool]
    category: str
    anonymized_physician_ids: list[str] = Field(default_factory=list)
    canary: str | None = None
