from collections.abc import Iterator
from typing import Any, Literal

from datasets import Dataset, load_dataset
from huggingface_hub import hf_hub_download

from healthbench_judges.config import get_settings
from healthbench_judges.graph.builder import make_graph_input
from healthbench_judges.schemas import ChatTurn, HealthBenchExample, MetaEvalExample, RubricItem

HealthBenchSubset = Literal["full", "hard", "consensus"]

HF_DATASET_ID = "openai/healthbench"
META_EVAL_FILE = "2025-05-07-06-14-12_oss_meta_eval.jsonl"

# Load one JSONL at a time. The Hub repo also contains a meta-eval file with a
# different schema; mixing files raises a CastError.
SUBSET_FILES: dict[HealthBenchSubset, str] = {
    "full": "2025-05-07-06-14-12_oss_eval.jsonl",
    "hard": "hard_2025-05-08-21-00-10.jsonl",
    "consensus": "consensus_2025-05-09-20-00-46.jsonl",
}


def download_subset(
    subset: HealthBenchSubset = "full",
    *,
    cache_dir: str | None = None,
) -> str:
    settings = get_settings()
    return hf_hub_download(
        repo_id=settings.hf_dataset_id or HF_DATASET_ID,
        filename=SUBSET_FILES[subset],
        repo_type="dataset",
        cache_dir=cache_dir or settings.hf_cache_dir,
    )


def load_healthbench(
    subset: HealthBenchSubset = "full",
    *,
    cache_dir: str | None = None,
) -> Dataset:
    path = download_subset(subset, cache_dir=cache_dir)
    return load_dataset("json", data_files=path, split="train")


def parse_example(row: dict[str, Any]) -> HealthBenchExample:
    return HealthBenchExample(
        prompt_id=row["prompt_id"],
        prompt=[ChatTurn.model_validate(turn) for turn in row["prompt"]],
        rubrics=[RubricItem.model_validate(item) for item in row["rubrics"]],
        example_tags=list(row.get("example_tags") or []),
        canary=row.get("canary"),
        ideal_completions_data=row.get("ideal_completions_data"),
    )


def get_example(
    prompt_id: str,
    *,
    subset: HealthBenchSubset = "full",
    cache_dir: str | None = None,
) -> HealthBenchExample:
    dataset = load_healthbench(subset, cache_dir=cache_dir)
    matches = dataset.filter(lambda row: row["prompt_id"] == prompt_id)
    if len(matches) == 0:
        raise KeyError(f"No HealthBench example with prompt_id={prompt_id!r}")
    return parse_example(matches[0])


def iter_examples(
    subset: HealthBenchSubset = "full",
    *,
    cache_dir: str | None = None,
) -> Iterator[HealthBenchExample]:
    dataset = load_healthbench(subset, cache_dir=cache_dir)
    for row in dataset:
        yield parse_example(row)


def index_healthbench_by_prompt_id(
    subset: HealthBenchSubset = "full",
    *,
    cache_dir: str | None = None,
) -> dict[str, HealthBenchExample]:
    dataset = load_healthbench(subset, cache_dir=cache_dir)
    by_prompt: dict[str, HealthBenchExample] = {}
    for row in dataset:
        example = parse_example(row)
        by_prompt[example.prompt_id] = example
    return by_prompt


def example_to_graph_input(
    example: HealthBenchExample,
    *,
    response: str | None = None,
    judge_mode: str | None = None,
) -> dict[str, Any]:
    return make_graph_input(
        [turn.model_dump() for turn in example.prompt],
        [item.model_dump() for item in example.rubrics],
        response=response,
        judge_mode=judge_mode,
    )


def download_meta_eval(*, cache_dir: str | None = None) -> str:
    settings = get_settings()
    return hf_hub_download(
        repo_id=settings.hf_dataset_id or HF_DATASET_ID,
        filename=META_EVAL_FILE,
        repo_type="dataset",
        cache_dir=cache_dir or settings.hf_cache_dir,
    )


def load_meta_eval(*, cache_dir: str | None = None) -> Dataset:
    path = download_meta_eval(cache_dir=cache_dir)
    return load_dataset("json", data_files=path, split="train")


def parse_meta_example(row: dict[str, Any]) -> MetaEvalExample:
    return MetaEvalExample(
        prompt_id=row["prompt_id"],
        completion_id=row["completion_id"],
        prompt=[ChatTurn.model_validate(turn) for turn in row["prompt"]],
        completion=row["completion"],
        rubric=row["rubric"],
        binary_labels=[bool(label) for label in row["binary_labels"]],
        category=row["category"],
        anonymized_physician_ids=list(row.get("anonymized_physician_ids") or []),
        canary=row.get("canary"),
    )
