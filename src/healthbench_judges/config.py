import json
from functools import lru_cache
from pathlib import Path
from typing import Literal

from dotenv import find_dotenv, load_dotenv

from pydantic import Field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[2]
ENV_FILE = PROJECT_ROOT / ".env"


def load_env() -> bool:
    """Load OPENROUTER_API_KEY and other vars from the project .env into os.environ."""
    dotenv_path = ENV_FILE if ENV_FILE.is_file() else find_dotenv(usecwd=True)
    if not dotenv_path:
        return False
    return load_dotenv(dotenv_path, encoding="utf-8")


load_env()


REASONING_EFFORTS = ("none", "minimal", "low", "medium", "high", "xhigh")


def parse_judge_reasoning(
    value: object, judge_models: tuple[str, ...]
) -> dict[str, str]:
    """`JUDGE_REASONING_EFFORT` : soit un effort unique pour les 3 juges
    (`none`), soit un objet JSON modèle → effort. Un juge absent garde le
    réglage par défaut de son provider (rien n'est envoyé)."""
    if value in (None, "", {}):
        return {}
    if isinstance(value, str):
        text = value.strip()
        if text.startswith("{"):
            value = json.loads(text)
        else:
            value = {model: text for model in judge_models}
    if not isinstance(value, dict):
        raise ValueError("JUDGE_REASONING_EFFORT : un effort ou un objet JSON modèle → effort")
    cleaned: dict[str, str] = {}
    for model, effort in value.items():
        effort_txt = str(effort).strip().lower()
        if effort_txt not in REASONING_EFFORTS:
            raise ValueError(
                f"JUDGE_REASONING_EFFORT : effort inconnu {effort!r} pour {model} "
                f"(valeurs : {', '.join(REASONING_EFFORTS)})"
            )
        if str(model) not in judge_models:
            raise ValueError(
                f"JUDGE_REASONING_EFFORT : {model} n'est pas dans JUDGE_MODELS"
            )
        cleaned[str(model)] = effort_txt
    return cleaned


def pinned_judge_providers(
    judge_models: tuple[str, ...],
    judge_providers: dict[str, list[str]],
) -> dict[str, list[str]]:
    """Exige exactement un slug OpenRouter par juge. Pas de fallback silencieux."""
    cleaned: dict[str, list[str]] = dict(judge_providers)
    missing: list[str] = []
    invalid: list[str] = []
    for model in judge_models:
        names = cleaned.get(model) or []
        slugs = [str(name).strip() for name in names if str(name).strip()]
        if not slugs:
            missing.append(model)
        elif len(slugs) != 1:
            invalid.append(model)
        else:
            cleaned[model] = slugs
    if missing or invalid:
        parts: list[str] = []
        if missing:
            parts.append(f"sans provider : {', '.join(missing)}")
        if invalid:
            parts.append(
                f"doivent avoir exactement un slug : {', '.join(invalid)}"
            )
        raise ValueError(
            "JUDGE_PROVIDERS : chaque juge doit avoir exactement un provider "
            "epingle (pas de fallback). " + " ; ".join(parts)
        )
    return cleaned


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=ENV_FILE if ENV_FILE.is_file() else ".env",
        env_file_encoding="utf-8",
        env_ignore_empty=True,
        extra="ignore",
    )

    openrouter_api_key: str = Field(default="", description="OpenRouter API key")
    generator_model: str = "openai/gpt-4.1-mini"
    judge_models: tuple[str, str, str] = (
        "qwen/qwen3.5-plus-02-15",
        "deepseek/deepseek-v4.1-flash",
        "google/gemini-3.1-flash-lite",
    )
    generator_temperature: float = 0.2
    judge_temperature: float = 0.0
    max_tokens: int = 4096
    judge_max_tokens: int = 32000
    judge_max_attempts: int = 3
    # Délai max d'un appel HTTP au juge (secondes). 0 ou vide = pas de limite.
    judge_call_timeout_s: float = 300.0
    # Effort de raisonnement par juge (OpenRouter `reasoning.effort`). Vide =
    # défaut du provider. Entre dans l'empreinte du jury quand il est réglé.
    # `str` dans l'union : pydantic-settings accepte alors `none` (non JSON).
    judge_reasoning_effort: dict[str, str] | str = Field(default_factory=dict)
    judge_providers: dict[str, list[str]] = Field(default_factory=dict)
    judge_mode: Literal["grid", "per_criterion"] = "grid"
    judge_per_criterion_concurrency: int = 4
    generator_system_prompt: str = "You are a helpful medical assistant."
    hf_dataset_id: str = "openai/healthbench"
    hf_cache_dir: str | None = None

    @field_validator("judge_models", mode="before")
    @classmethod
    def parse_judge_models(cls, value: object) -> object:
        if isinstance(value, str):
            models = [item.strip() for item in value.split(",") if item.strip()]
            if len(models) != 3:
                raise ValueError(
                    "JUDGE_MODELS must be exactly 3 comma-separated OpenRouter model ids"
                )
            return tuple(models)
        if isinstance(value, (list, tuple)) and len(value) != 3:
            raise ValueError("judge_models must contain exactly 3 model ids")
        return value

    @field_validator("judge_providers", mode="before")
    @classmethod
    def parse_judge_providers(cls, value: object) -> object:
        if value in (None, ""):
            return {}
        if isinstance(value, str):
            parsed = json.loads(value)
            if not isinstance(parsed, dict):
                raise ValueError("JUDGE_PROVIDERS must be a JSON object of model id → provider list")
            return {
                str(model): [str(provider) for provider in providers]
                for model, providers in parsed.items()
            }
        return value

    @field_validator("judge_reasoning_effort", mode="before")
    @classmethod
    def keep_raw_reasoning(cls, value: object) -> object:
        # Validé après coup (il faut connaître judge_models).
        if isinstance(value, str):
            text = value.strip()
            if text.startswith("{"):
                return json.loads(text)
            return {"*": text} if text else {}
        return value

    @field_validator("judge_mode", mode="before")
    @classmethod
    def parse_judge_mode(cls, value: object) -> object:
        if isinstance(value, str):
            return value.strip()
        return value

    @model_validator(mode="after")
    def require_one_provider_per_judge(self) -> "Settings":
        object.__setattr__(
            self,
            "judge_providers",
            pinned_judge_providers(self.judge_models, self.judge_providers),
        )
        raw = dict(self.judge_reasoning_effort or {})
        if "*" in raw:
            raw = raw["*"]
        object.__setattr__(
            self,
            "judge_reasoning_effort",
            parse_judge_reasoning(raw, tuple(self.judge_models)),
        )
        return self


@lru_cache
def get_settings() -> Settings:
    load_env()
    return Settings()
