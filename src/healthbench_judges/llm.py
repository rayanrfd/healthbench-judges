import asyncio
from dataclasses import dataclass
from typing import Any

from langchain_openrouter import ChatOpenRouter

from healthbench_judges.config import Settings, get_settings
from healthbench_judges.json_parse import parse_json_object
from healthbench_judges.schemas import JudgeVerdict, ProviderSource

STRUCTURED_OUTPUT_METHODS = ("function_calling", "json_schema")
DEFAULT_JUDGE_CALL_TIMEOUT_S = 300.0


class JudgeCallTimeout(TimeoutError):
    """Un appel au juge a dépassé `judge_call_timeout_s` (panne passagère)."""


@dataclass(frozen=True)
class JudgeCallResult:
    verdict: JudgeVerdict | None
    finish_reason: str | None = None
    provider: str | None = None
    provider_source: ProviderSource | None = None
    cost: float | None = None
    # Appels HTTP lancés par cette invocation (méthodes structurées + appel brut).
    # `cost` est la somme de leurs coûts, pas seulement celui du dernier.
    n_calls: int = 1
    output_tokens: int | None = None
    reasoning_tokens: int | None = None


def judge_call_timeout(settings: object) -> float | None:
    value = getattr(settings, "judge_call_timeout_s", DEFAULT_JUDGE_CALL_TIMEOUT_S)
    if value is None:
        return None
    value = float(value)
    return value if value > 0 else None


async def _with_timeout(awaitable: Any, timeout: float | None, model_name: str) -> Any:
    if timeout is None:
        return await awaitable
    try:
        return await asyncio.wait_for(awaitable, timeout)
    except asyncio.TimeoutError as exc:
        raise JudgeCallTimeout(
            f"{model_name}: judge call timed out after {timeout:.0f}s"
        ) from exc


def _usage_metadata(payload: object) -> dict[str, Any]:
    raw: object = payload
    if isinstance(payload, dict):
        raw = payload.get("raw", payload)
    usage = getattr(raw, "usage_metadata", None)
    if usage is None and isinstance(raw, dict):
        usage = raw.get("usage_metadata")
    return usage if isinstance(usage, dict) else {}


def _as_int(value: object) -> int | None:
    try:
        return None if value is None else int(value)
    except (TypeError, ValueError):
        return None


def extract_output_tokens(payload: object) -> int | None:
    return _as_int(_usage_metadata(payload).get("output_tokens"))


def extract_reasoning_tokens(payload: object) -> int | None:
    details = _usage_metadata(payload).get("output_token_details") or {}
    if not isinstance(details, dict):
        return None
    return _as_int(details.get("reasoning"))


MISSING_PROVIDER_ERROR = "OpenRouter did not return an upstream provider"


def provider_preferences(
    model: str,
    settings: Settings,
) -> dict[str, Any] | None:
    order = settings.judge_providers.get(model) or []
    if not order:
        return None
    return {"order": list(order), "allow_fallbacks": False}


def pinned_slug(model: str, settings: Settings) -> str | None:
    prefs = provider_preferences(model, settings)
    if not prefs:
        return None
    order = prefs.get("order") or []
    if not order:
        return None
    return str(order[0])


def build_chat_model(
    model: str,
    *,
    temperature: float,
    max_tokens: int,
    settings: Settings | None = None,
    openrouter_provider: dict[str, Any] | None = None,
    reasoning: dict[str, Any] | None = None,
) -> ChatOpenRouter:
    settings = settings or get_settings()
    if not settings.openrouter_api_key:
        raise ValueError(
            "OPENROUTER_API_KEY is not set. Copy .env.example to .env and add your key."
        )
    kwargs: dict[str, Any] = {
        "model": model,
        "api_key": settings.openrouter_api_key,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "max_retries": 2,
        "app_title": "healthbench-judges",
    }
    if openrouter_provider:
        kwargs["openrouter_provider"] = openrouter_provider
    if reasoning:
        kwargs["reasoning"] = reasoning
    return ChatOpenRouter(**kwargs)


def judge_reasoning(model: str, settings: object) -> dict[str, Any] | None:
    efforts = getattr(settings, "judge_reasoning_effort", None) or {}
    effort = efforts.get(model)
    return {"effort": effort} if effort else None


def build_generator_model(settings: Settings | None = None) -> ChatOpenRouter:
    settings = settings or get_settings()
    return build_chat_model(
        settings.generator_model,
        temperature=settings.generator_temperature,
        max_tokens=settings.max_tokens,
        settings=settings,
    )


def message_text(content: object) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict) and block.get("type") == "text":
                parts.append(str(block.get("text", "")))
            elif hasattr(block, "text"):
                parts.append(str(block.text))
        return "".join(parts)
    return str(content)


def _as_meta_dict(value: object) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _upstream_provider(value: object) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    if not text or text.lower() == "openrouter":
        return None
    return text


def _as_cost(value: object) -> float | None:
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def extract_call_metadata(payload: object) -> tuple[str | None, str | None, float | None]:
    # ChatOpenRouter (langchain_openrouter 0.2.x) writes:
    # - response_metadata["provider"] from the OpenRouter API top-level `provider`
    #   (the upstream vendor, e.g. "z-ai")
    # - response_metadata["model_provider"] = "openrouter" (LangChain routing id)
    # - response_metadata["cost"] from usage.cost when present
    # - generation_info["finish_reason"] / ["provider"] (non-stream + stream)
    # LangChain then merges generation_info into response_metadata.
    raw: object = payload
    if isinstance(payload, dict):
        raw = payload.get("raw", payload)
    elif hasattr(payload, "raw"):
        raw = getattr(payload, "raw")

    buckets: list[dict[str, Any]] = []
    buckets.append(_as_meta_dict(getattr(raw, "response_metadata", None)))
    buckets.append(_as_meta_dict(getattr(raw, "generation_info", None)))
    if isinstance(raw, dict):
        buckets.append(_as_meta_dict(raw.get("response_metadata")))
        buckets.append(_as_meta_dict(raw.get("generation_info")))
        buckets.append(raw)

    finish: str | None = None
    provider: str | None = None
    cost: float | None = None
    for meta in buckets:
        if finish is None:
            value = meta.get("finish_reason") or meta.get("native_finish_reason")
            if value is not None:
                finish = str(value)
        if provider is None:
            provider = _upstream_provider(meta.get("provider"))
        if provider is None:
            # TODO: only keep this if ChatOpenRouter ever stores the upstream
            # vendor here; today it is the literal "openrouter".
            provider = _upstream_provider(meta.get("model_provider"))
        if cost is None:
            cost = _as_cost(meta.get("cost"))
    return finish, provider, cost


def verdict_from_payload(payload: object) -> JudgeVerdict | None:
    if isinstance(payload, JudgeVerdict):
        return payload
    if isinstance(payload, dict):
        parsed = payload.get("parsed")
        if isinstance(parsed, JudgeVerdict):
            return parsed
        if parsed is not None:
            try:
                return JudgeVerdict.model_validate(parsed)
            except Exception:
                pass
        raw = payload.get("raw")
        text = message_text(getattr(raw, "content", "") if raw is not None else "")
        return verdict_from_text(text)
    return None


def verdict_from_text(text: str) -> JudgeVerdict | None:
    data = parse_json_object(text)
    if data is None:
        return None
    try:
        return JudgeVerdict.model_validate(data)
    except Exception:
        return None


async def ainvoke_judge_verdict(
    model_name: str,
    messages: list[tuple[str, str]],
    *,
    settings: Settings | None = None,
) -> JudgeCallResult:
    settings = settings or get_settings()
    chat_model = build_chat_model(
        model_name,
        temperature=settings.judge_temperature,
        max_tokens=settings.judge_max_tokens,
        settings=settings,
        openrouter_provider=provider_preferences(model_name, settings),
        reasoning=judge_reasoning(model_name, settings),
    )
    last_error: Exception | None = None
    finish_reason: str | None = None
    provider: str | None = None
    provider_source: ProviderSource | None = None
    cost: float | None = None
    output_tokens: int | None = None
    reasoning_tokens: int | None = None
    n_calls = 0
    timeout = judge_call_timeout(settings)

    def _record_metadata(
        extracted_finish: str | None,
        extracted_provider: str | None,
        extracted_cost: float | None,
        extracted_tokens: int | None = None,
        extracted_reasoning: int | None = None,
    ) -> None:
        nonlocal finish_reason, provider, provider_source, cost, output_tokens
        nonlocal reasoning_tokens
        if extracted_reasoning is not None:
            reasoning_tokens = (reasoning_tokens or 0) + extracted_reasoning
        finish_reason = extracted_finish
        if extracted_cost is not None:
            cost = (cost or 0.0) + extracted_cost
        if extracted_tokens is not None:
            output_tokens = (output_tokens or 0) + extracted_tokens
        if extracted_provider:
            provider = extracted_provider
            provider_source = "observed"
            return
        fallback = pinned_slug(model_name, settings)
        if fallback:
            provider = fallback
            provider_source = "pinned_fallback"
        else:
            provider = None
            provider_source = None

    def _result(verdict: JudgeVerdict | None) -> JudgeCallResult:
        return JudgeCallResult(
            verdict=verdict,
            finish_reason=finish_reason,
            provider=provider,
            provider_source=provider_source,
            cost=cost,
            n_calls=max(1, n_calls),
            output_tokens=output_tokens,
            reasoning_tokens=reasoning_tokens,
        )

    def _accept(verdict: JudgeVerdict | None) -> JudgeCallResult | None:
        if verdict is None or not provider:
            return None
        return _result(verdict)

    for method in STRUCTURED_OUTPUT_METHODS:
        try:
            structured = chat_model.with_structured_output(
                JudgeVerdict,
                method=method,
                include_raw=True,
            )
            n_calls += 1
            payload = await _with_timeout(
                structured.ainvoke(messages), timeout, model_name
            )
            _record_metadata(
                *extract_call_metadata(payload),
                extract_output_tokens(payload),
                extract_reasoning_tokens(payload),
            )
            accepted = _accept(verdict_from_payload(payload))
            if accepted is not None:
                return accepted
            if finish_reason == "length":
                # Sortie tronquée : une autre méthode produirait la même longueur.
                return _result(None)
            if provider is None:
                last_error = RuntimeError(f"{model_name}: {MISSING_PROVIDER_ERROR}")
        except JudgeCallTimeout:
            # Ne pas enchaîner d'autres appels longs : la tentative suivante
            # (nodes, avec backoff) décidera.
            raise
        except Exception as exc:
            last_error = exc

    raw_error: Exception | None = None
    try:
        n_calls += 1
        raw_message = await _with_timeout(chat_model.ainvoke(messages), timeout, model_name)
    except JudgeCallTimeout:
        raise
    except Exception as exc:
        raw_error = exc
        raw_message = None

    if raw_message is not None:
        _record_metadata(
            *extract_call_metadata(raw_message),
            extract_output_tokens(raw_message),
            extract_reasoning_tokens(raw_message),
        )
        accepted = _accept(verdict_from_text(message_text(raw_message.content)))
        if accepted is not None:
            return accepted
        if provider is None:
            last_error = RuntimeError(f"{model_name}: {MISSING_PROVIDER_ERROR}")
        else:
            return _result(None)

    if raw_error is not None:
        raise raw_error
    if last_error is not None:
        raise last_error
    return _result(None)
