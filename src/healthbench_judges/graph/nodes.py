import asyncio
import time
from collections.abc import Awaitable, Callable

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from healthbench_judges.config import Settings, get_settings
from healthbench_judges.graph.state import GraphState
from healthbench_judges.llm import (
    JudgeCallResult,
    ainvoke_judge_verdict,
    build_generator_model,
    message_text,
)
from healthbench_judges.prompts import build_judge_messages
from healthbench_judges.schemas import (
    CriterionResult,
    JudgeOutput,
    JudgeVerdict,
    ProviderSource,
    RubricItem,
)
from healthbench_judges.scoring import calculate_score, fuse_judge_votes, fused_as_dict
from healthbench_judges.validation import validate_coverage

ROLE_TO_MESSAGE = {
    "user": HumanMessage,
    "human": HumanMessage,
    "assistant": AIMessage,
    "ai": AIMessage,
    "system": SystemMessage,
}

JUDGE_BACKOFF_SECONDS = (1.0, 2.0)


def _to_langchain_messages(
    turns: list[dict[str, str]],
    *,
    system_prompt: str | None,
):
    messages = []
    has_system = any(turn.get("role") == "system" for turn in turns)
    if system_prompt and not has_system:
        messages.append(SystemMessage(content=system_prompt))
    for turn in turns:
        factory = ROLE_TO_MESSAGE.get(turn.get("role", "user"), HumanMessage)
        messages.append(factory(content=turn.get("content", "")))
    return messages


async def generate_node(state: GraphState) -> dict:
    if state.get("skip_generation") or state.get("response"):
        return {"response": state.get("response", "")}

    settings = get_settings()
    model = build_generator_model(settings)
    result = await model.ainvoke(
        _to_langchain_messages(
            state["messages"],
            system_prompt=settings.generator_system_prompt,
        )
    )
    return {"response": message_text(result.content)}


def _backoff_seconds(attempt: int) -> float:
    if attempt <= 0:
        return JUDGE_BACKOFF_SECONDS[0]
    index = min(attempt - 1, len(JUDGE_BACKOFF_SECONDS) - 1)
    return JUDGE_BACKOFF_SECONDS[index]


def _resolve_judge_mode(state: GraphState, settings: Settings) -> str:
    mode = state.get("judge_mode") or getattr(settings, "judge_mode", "grid")
    return mode if mode in {"grid", "per_criterion"} else "grid"


def _combine_provider_sources(sources: list[ProviderSource | None]) -> ProviderSource | None:
    cleaned = [source for source in sources if source]
    if "pinned_fallback" in cleaned:
        return "pinned_fallback"
    if "observed" in cleaned:
        return "observed"
    return None


def _as_single_result(verdict: JudgeVerdict) -> CriterionResult | None:
    if not verdict.results:
        return None
    in_range = [item for item in verdict.results if item.criterion_id == 0]
    if in_range:
        return in_range[0]
    return verdict.results[0]


async def _judge_with_retries(
    *,
    judge_id: str,
    model_name: str,
    messages: list[dict[str, str]],
    response: str,
    rubrics: list,
    n_criteria: int,
    settings: Settings,
) -> JudgeOutput:
    max_attempts = max(1, settings.judge_max_attempts)
    last_error: str | None = None
    finish_reason: str | None = None
    provider: str | None = None
    provider_source: ProviderSource | None = None
    best: JudgeOutput | None = None
    attempts_made = 0
    # Totaux sur toutes les tentatives : chaque appel est payé.
    total_cost: float | None = None
    total_calls = 0
    total_duration = 0.0
    total_tokens: int | None = None
    total_reasoning: int | None = None

    def _usage() -> dict:
        return {
            "attempts": attempts_made,
            "cost": total_cost,
            "n_calls": total_calls,
            "duration_s": round(total_duration, 3),
            "output_tokens": total_tokens,
            "reasoning_tokens": total_reasoning,
        }

    for attempt in range(1, max_attempts + 1):
        attempts_made = attempt
        call: JudgeCallResult | None = None
        truncated = False
        started = time.monotonic()
        try:
            try:
                call = await ainvoke_judge_verdict(
                    model_name,
                    build_judge_messages(messages, response, rubrics),
                    settings=settings,
                )
            finally:
                total_duration += time.monotonic() - started
            total_calls += max(1, int(getattr(call, "n_calls", 1) or 1))
            if call.cost is not None:
                total_cost = (total_cost or 0.0) + call.cost
            call_tokens = getattr(call, "output_tokens", None)
            if call_tokens is not None:
                total_tokens = (total_tokens or 0) + call_tokens
            call_reasoning = getattr(call, "reasoning_tokens", None)
            if call_reasoning is not None:
                total_reasoning = (total_reasoning or 0) + call_reasoning
            finish_reason = call.finish_reason
            provider = call.provider
            provider_source = call.provider_source
            # Une sortie tronquée le sera encore au prochain essai (même
            # prompt, même max_tokens) : on ne la relance pas.
            truncated = call.finish_reason == "length"
            verdict = call.verdict
            if verdict is None:
                last_error = (
                    f"{model_name} returned no parseable judge JSON "
                    f"(finish_reason={call.finish_reason})"
                )
            elif not call.provider:
                last_error = f"{model_name} returned no upstream provider"
            elif not verdict.results:
                last_error = f"{model_name} returned empty judge JSON"
            elif n_criteria == 1:
                item = _as_single_result(verdict)
                if item is None:
                    last_error = f"{model_name} returned empty judge JSON"
                else:
                    remapped = item.model_copy(update={"criterion_id": 0})
                    best = JudgeOutput(
                        judge_id=judge_id,
                        model=model_name,
                        verdict=JudgeVerdict(results=[remapped]),
                        error=None,
                        attempts=attempt,
                        finish_reason=call.finish_reason,
                        provider=call.provider,
                        provider_source=call.provider_source,
                        cost=call.cost,
                        missing_ids=[],
                        duplicate_ids=[],
                        out_of_range_ids=(
                            [item.criterion_id] if item.criterion_id != 0 else []
                        ),
                    )
                    return best.model_copy(update=_usage())
            else:
                clean, missing, duplicates, out_of_range = validate_coverage(
                    verdict, n_criteria
                )
                candidate = JudgeOutput(
                    judge_id=judge_id,
                    model=model_name,
                    verdict=clean,
                    error=None,
                    attempts=attempt,
                    finish_reason=call.finish_reason,
                    provider=call.provider,
                    provider_source=call.provider_source,
                    cost=call.cost,
                    missing_ids=missing,
                    duplicate_ids=duplicates,
                    out_of_range_ids=out_of_range,
                )
                if best is None or len(missing) < len(best.missing_ids):
                    best = candidate
                if not missing:
                    return candidate.model_copy(update=_usage())
                last_error = f"{model_name} missing criterion ids {missing}"
        except Exception as exc:
            last_error = str(exc)
            if call is None:
                total_calls += 1
            else:
                finish_reason = call.finish_reason
                provider = call.provider
                provider_source = call.provider_source

        if truncated:
            break
        if attempt < max_attempts:
            await asyncio.sleep(_backoff_seconds(attempt))

    if best is not None:
        return best.model_copy(update=_usage())
    return JudgeOutput(
        judge_id=judge_id,
        model=model_name,
        verdict=JudgeVerdict(results=[]),
        error=last_error,
        finish_reason=finish_reason,
        provider=provider,
        provider_source=provider_source,
        **_usage(),
    )


async def _judge_per_criterion(
    *,
    judge_id: str,
    model_name: str,
    messages: list[dict[str, str]],
    response: str,
    rubrics: list,
    settings: Settings,
) -> JudgeOutput:
    if not rubrics:
        return await _judge_with_retries(
            judge_id=judge_id,
            model_name=model_name,
            messages=messages,
            response=response,
            rubrics=rubrics,
            n_criteria=0,
            settings=settings,
        )

    limit = max(1, int(getattr(settings, "judge_per_criterion_concurrency", 4) or 4))
    semaphore = asyncio.Semaphore(max(1, min(limit, len(rubrics))))

    async def score_one(index: int, rubric: object) -> tuple[int, JudgeOutput]:
        async with semaphore:
            output = await _judge_with_retries(
                judge_id=judge_id,
                model_name=model_name,
                messages=messages,
                response=response,
                rubrics=[rubric],
                n_criteria=1,
                settings=settings,
            )
            return index, output

    scored = await asyncio.gather(
        *(score_one(index, rubric) for index, rubric in enumerate(rubrics))
    )

    assembled: list[CriterionResult] = []
    missing_ids: list[int] = []
    duplicate_ids: list[int] = []
    out_of_range_ids: list[int] = []
    last_error: str | None = None
    finish_reason: str | None = None
    provider: str | None = None
    provider_sources: list[ProviderSource | None] = []
    attempts = 1
    cost_sum = 0.0
    n_costs = 0
    n_calls = 0
    duration = 0.0
    tokens: int | None = None
    reasoning: int | None = None
    for index, output in scored:
        attempts = max(attempts, output.attempts)
        n_calls += output.n_calls or 0
        duration += output.duration_s or 0.0
        if output.output_tokens is not None:
            tokens = (tokens or 0) + output.output_tokens
        if output.reasoning_tokens is not None:
            reasoning = (reasoning or 0) + output.reasoning_tokens
        finish_reason = output.finish_reason
        provider = output.provider
        provider_sources.append(output.provider_source)
        if output.cost is not None:
            cost_sum += output.cost
            n_costs += 1
        duplicate_ids.extend(output.duplicate_ids)
        out_of_range_ids.extend(output.out_of_range_ids)
        if output.error or not output.verdict.results:
            missing_ids.append(index)
            last_error = output.error or last_error
            continue
        item = output.verdict.results[0].model_copy(update={"criterion_id": index})
        assembled.append(item)

    total_cost = cost_sum if n_costs else None
    provider_source = _combine_provider_sources(provider_sources)
    missing_ids = sorted(set(missing_ids))
    if not assembled:
        return JudgeOutput(
            judge_id=judge_id,
            model=model_name,
            verdict=JudgeVerdict(results=[]),
            error=last_error,
            attempts=attempts,
            finish_reason=finish_reason,
            provider=provider,
            provider_source=provider_source,
            cost=total_cost,
            n_calls=n_calls,
            duration_s=round(duration, 3),
            output_tokens=tokens,
            reasoning_tokens=reasoning,
            missing_ids=missing_ids,
        )
    return JudgeOutput(
        judge_id=judge_id,
        model=model_name,
        verdict=JudgeVerdict(results=sorted(assembled, key=lambda item: item.criterion_id)),
        error=None,
        attempts=attempts,
        finish_reason=finish_reason,
        provider=provider,
        provider_source=provider_source,
        cost=total_cost,
        n_calls=n_calls,
        duration_s=round(duration, 3),
        output_tokens=tokens,
        reasoning_tokens=reasoning,
        missing_ids=missing_ids,
        duplicate_ids=sorted(set(duplicate_ids)),
        out_of_range_ids=sorted(set(out_of_range_ids)),
    )


def make_judge_node(
    judge_index: int,
    model_name: str,
) -> Callable[[GraphState], Awaitable[dict]]:
    judge_id = f"judge_{judge_index}"

    async def judge_node(state: GraphState) -> dict:
        response = state.get("response")
        if not (response or "").strip():
            output = JudgeOutput(
                judge_id=judge_id,
                model=model_name,
                verdict=JudgeVerdict(results=[]),
                error="empty_response",
            )
            return {"judge_outputs": [output.model_dump()]}

        settings = get_settings()
        rubrics = state.get("rubrics") or []
        if _resolve_judge_mode(state, settings) == "per_criterion":
            output = await _judge_per_criterion(
                judge_id=judge_id,
                model_name=model_name,
                messages=state["messages"],
                response=response,
                rubrics=rubrics,
                settings=settings,
            )
        else:
            output = await _judge_with_retries(
                judge_id=judge_id,
                model_name=model_name,
                messages=state["messages"],
                response=response,
                rubrics=rubrics,
                n_criteria=len(rubrics),
                settings=settings,
            )
        return {"judge_outputs": [output.model_dump()]}

    judge_node.__name__ = judge_id
    return judge_node


def aggregate_node(state: GraphState) -> dict:
    rubrics = [
        item if isinstance(item, RubricItem) else RubricItem.model_validate(item)
        for item in state.get("rubrics", [])
    ]
    scores: dict[str, float | None] = {}
    for raw in state.get("judge_outputs", []):
        output = JudgeOutput.model_validate(raw)
        if output.error:
            scores[output.judge_id] = None
        else:
            scores[output.judge_id] = calculate_score(rubrics, output.verdict.results)
    return {"scores": scores}


def fuse_node(state: GraphState) -> dict:
    fused = fuse_judge_votes(state.get("rubrics", []), state.get("judge_outputs", []))
    return {
        "fused_score": fused.score,
        "fused": fused_as_dict(fused),
    }


def attach_judge_nodes(settings: Settings | None = None) -> list[tuple[str, Callable]]:
    settings = settings or get_settings()
    return [
        (f"judge_{index}", make_judge_node(index, model_name))
        for index, model_name in enumerate(settings.judge_models)
    ]
