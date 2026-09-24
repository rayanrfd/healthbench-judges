import json
from functools import lru_cache
from pathlib import Path
from typing import Literal

from dotenv import find_dotenv, load_dotenv

from pydantic import Field, field_validator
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
        "z-ai/glm-5.3-flash",
        "deepseek/deepseek-v4.1-flash",
        "google/gemini-3.1-flash-lite",
    )
    generator_temperature: float = 0.2
    judge_temperature: float = 0.0
    max_tokens: int = 4096
    judge_max_tokens: int = 16000
    judge_max_attempts: int = 3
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

    @field_validator("judge_mode", mode="before")
    @classmethod
    def parse_judge_mode(cls, value: object) -> object:
        if isinstance(value, str):
            return value.strip()
        return value


@lru_cache
def get_settings() -> Settings:
    load_env()
    return Settings()
