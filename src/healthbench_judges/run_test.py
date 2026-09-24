from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path
from typing import Any

from healthbench_judges.config import get_settings, load_env
from healthbench_judges.dataset import (
    HealthBenchSubset,
    example_to_graph_input,
    load_healthbench,
    parse_example,
)
from healthbench_judges.graph import build_graph
from healthbench_judges.schemas import HealthBenchExample, JudgeOutput
from healthbench_judges.scoring import (
    breakdown_as_dict,
    format_fused_score,
    format_score_report,
    fuse_judge_votes,
    score_breakdown,
)

DEFAULT_LIMIT = 3
DEFAULT_OUTPUT = Path("data/test_three_results.json")


def _preview(text: str, limit: int = 280) -> str:
    collapsed = " ".join(text.split())
    if len(collapsed) <= limit:
        return collapsed
    return collapsed[:limit] + "..."


def summarize_run(example: HealthBenchExample, result: dict[str, Any]) -> dict[str, Any]:
    judges: list[dict[str, Any]] = []
    for raw in result.get("judge_outputs") or []:
        output = JudgeOutput.model_validate(raw)
        breakdown = score_breakdown(example.rubrics, output.verdict.results)
        judges.append(
            {
                "judge_id": output.judge_id,
                "model": output.model,
                "provider": output.provider,
                "cost": output.cost,
                "error": output.error,
                "breakdown": breakdown_as_dict(breakdown),
                "verdict": output.verdict.model_dump(),
            }
        )
    return {
        "prompt_id": example.prompt_id,
        "example_tags": example.example_tags,
        "n_rubrics": len(example.rubrics),
        "response": result.get("response", ""),
        "scores": result.get("scores"),
        "fused_score": result.get("fused_score"),
        "fused": result.get("fused"),
        "judges": judges,
    }


async def run_test_examples(
    *,
    limit: int = DEFAULT_LIMIT,
    subset: HealthBenchSubset = "full",
) -> list[dict[str, Any]]:
    load_env()
    settings = get_settings()
    if not settings.openrouter_api_key:
        raise SystemExit(
            "OPENROUTER_API_KEY is not set. Copy .env.example to .env and add your key."
        )

    dataset = load_healthbench(subset)
    count = min(limit, len(dataset))
    graph = build_graph(settings)
    summaries: list[dict[str, Any]] = []

    print(f"subset={subset} running={count} examples")
    for index in range(count):
        example = parse_example(dataset[index])
        print(
            f"\n[{index + 1}/{count}] {example.prompt_id} "
            f"rubrics={len(example.rubrics)}"
        )
        result = await graph.ainvoke(example_to_graph_input(example))
        summary = summarize_run(example, result)
        summaries.append(summary)

        print(f"  response: {_preview(summary['response'])}")
        for judge in summary["judges"]:
            print(f"  {judge['judge_id']} ({judge['model']}) provider={judge.get('provider')} cost={judge.get('cost')}")
            if judge["error"]:
                print(f"    ERROR {judge['error']}")
                continue
            print(
                format_score_report(
                    score_breakdown(example.rubrics, judge["verdict"]["results"])
                )
            )
        fused = fuse_judge_votes(example.rubrics, result.get("judge_outputs") or [])
        print(format_fused_score(fused))

    return summaries


def write_results(summaries: list[dict[str, Any]], output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(summaries, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nwrote {output}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Smoke-test the generator + 3 parallel judges on HealthBench examples"
    )
    parser.add_argument("--limit", type=int, default=DEFAULT_LIMIT)
    parser.add_argument(
        "--subset",
        choices=("full", "hard", "consensus"),
        default="full",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help="JSON file for full verdicts (default: data/test_three_results.json)",
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    summaries = asyncio.run(run_test_examples(limit=args.limit, subset=args.subset))
    write_results(summaries, args.output)
