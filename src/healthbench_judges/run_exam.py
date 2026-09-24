from __future__ import annotations

import argparse
import asyncio
from collections import Counter
from pathlib import Path
from typing import Any

from healthbench_judges.config import get_settings, load_env
from healthbench_judges.dataset import index_healthbench_by_prompt_id
from healthbench_judges.exam import ExamLookup, load_meta_by_id, lookup_exam_item
from healthbench_judges.graph import build_graph, make_graph_input
from healthbench_judges.jsonl_io import append_jsonl, read_jsonl, write_jsonl
from healthbench_judges.metrics import json_failure_rates, mean
from healthbench_judges.scoring import fused_as_dict, fuse_judge_votes

DEFAULT_CONCURRENCY = 8


def _done_ids(path: Path) -> set[int]:
    done: set[int] = set()
    for row in read_jsonl(path):
        if "id" in row:
            done.add(int(row["id"]))
    return done


def _skipped_row(
    lookup: ExamLookup,
    *,
    config: str,
    skip_reason: str,
) -> dict[str, Any]:
    return {
        "id": lookup.item_id,
        "prompt_id": lookup.prompt_id,
        "theme": lookup.theme,
        "config": config,
        "fused_score": None,
        "fused": {
            "score": None,
            "skipped": True,
            "skip_reason": skip_reason,
            "achieved": 0.0,
            "positive_possible": 0.0,
            "n_judges": 0,
            "soft_met": {},
            "n_votes": {},
        },
        "scores": {},
        "judge_outputs": [],
    }


def _scored_row(
    lookup: ExamLookup,
    *,
    config: str,
    result: dict[str, Any],
    rubrics: list[dict],
) -> dict[str, Any]:
    fused = fuse_judge_votes(rubrics, result.get("judge_outputs") or [])
    return {
        "id": lookup.item_id,
        "prompt_id": lookup.prompt_id,
        "theme": lookup.theme,
        "config": config,
        "fused_score": fused.score,
        "fused": fused_as_dict(fused),
        "scores": result.get("scores") or {},
        "judge_outputs": result.get("judge_outputs") or [],
    }


def _skip_reason_of(row: dict[str, Any]) -> str | None:
    fused = row.get("fused") or {}
    return fused.get("skip_reason")


def summarize_exam_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    scored = [row for row in rows if row.get("fused_score") is not None]
    skipped_reasons = Counter(
        reason for reason in (_skip_reason_of(row) for row in rows) if reason
    )
    return {
        "n": len(rows),
        "n_scored": len(scored),
        "n_skipped": len(rows) - len(scored),
        "skipped_by_reason": dict(skipped_reasons),
        "mean_fused_score": mean([float(row["fused_score"]) for row in scored]),
        "json_failures": json_failure_rates(rows),
    }


def _print_summary(config: str, summary: dict[str, Any]) -> None:
    mean_score = summary["mean_fused_score"]
    mean_txt = "n/a" if mean_score is None else f"{mean_score:.4f}"
    print(
        f"{config}: scored={summary['n_scored']} skipped={summary['n_skipped']} "
        f"mean_fused_score={mean_txt}"
    )
    if summary["skipped_by_reason"]:
        print(f"  skip_reason: {summary['skipped_by_reason']}")
    failures = summary.get("json_failures") or {}
    if not failures:
        print("  judges: none")
        return
    for judge_id, stats in failures.items():
        print(
            f"  {judge_id} ({stats.get('model')}): "
            f"failed={stats['n_failed']}/{stats['n']} "
            f"partial={stats.get('n_partial', 0)} "
            f"length={stats.get('n_length_truncated', 0)}"
        )


def write_clinical_adequacy(rows: list[dict[str, Any]], path: Path) -> None:
    compact = [
        {"id": int(row["id"]), "clinical_adequacy": row.get("fused_score")}
        for row in sorted(rows, key=lambda item: int(item["id"]))
    ]
    write_jsonl(path, compact)


async def run_exam(
    *,
    response_paths: list[Path],
    meta_path: Path,
    out_dir: Path,
    concurrency: int = DEFAULT_CONCURRENCY,
    judge_mode: str | None = None,
) -> dict[str, dict[str, Any]]:
    load_env()
    settings = get_settings()

    meta_by_id = load_meta_by_id(read_jsonl(meta_path))
    examples_by_prompt = index_healthbench_by_prompt_id("full")
    graph = None
    mode = judge_mode or settings.judge_mode
    out_dir.mkdir(parents=True, exist_ok=True)
    summaries: dict[str, dict[str, Any]] = {}

    for response_path in response_paths:
        config = response_path.stem
        output_path = out_dir / f"{config}.jsonl"
        compact_path = out_dir / f"{config}_clinical_adequacy.jsonl"
        source_rows = read_jsonl(response_path)
        done = _done_ids(output_path)
        pending = [
            row for row in source_rows if int(row["id"]) not in done
        ]
        print(
            f"{config}: source={len(source_rows)} already_done={len(done)} "
            f"remaining={len(pending)} mode={mode} concurrency={concurrency}"
        )

        if pending:
            if not settings.openrouter_api_key:
                raise SystemExit(
                    "OPENROUTER_API_KEY is not set. Copy .env.example to .env and add your key."
                )
            if graph is None:
                graph = build_graph(settings)
            semaphore = asyncio.Semaphore(max(1, concurrency))
            lock = asyncio.Lock()

            async def process(
                row: dict[str, Any],
                config_name: str = config,
                dest: Path = output_path,
            ) -> None:
                async with semaphore:
                    item_id = int(row["id"])
                    lookup = lookup_exam_item(item_id, meta_by_id, examples_by_prompt)
                    if lookup.skip_reason or lookup.example is None:
                        out_row = _skipped_row(
                            lookup,
                            config=config_name,
                            skip_reason=lookup.skip_reason or "missing_healthbench_example",
                        )
                    else:
                        graph_input = make_graph_input(
                            [turn.model_dump() for turn in lookup.example.prompt],
                            [item.model_dump() for item in lookup.example.rubrics],
                            response=str(row.get("response") or ""),
                            judge_mode=mode,
                        )
                        result = await graph.ainvoke(graph_input)
                        out_row = _scored_row(
                            lookup,
                            config=config_name,
                            result=result,
                            rubrics=graph_input["rubrics"],
                        )
                    async with lock:
                        append_jsonl(dest, out_row)
                        reason = _skip_reason_of(out_row)
                        score = out_row.get("fused_score")
                        score_txt = "n/a" if score is None else f"{score:.3f}"
                        print(
                            f"  [{config_name} id={out_row['id']}] "
                            f"score={score_txt} skip={reason}"
                        )

            await asyncio.gather(*(process(row) for row in pending))

        rows = read_jsonl(output_path)
        write_clinical_adequacy(rows, compact_path)
        summary = summarize_exam_rows(rows)
        summaries[config] = summary
        _print_summary(config, summary)
        print(f"  wrote {output_path}")
        print(f"  wrote {compact_path}")

    return summaries


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Grade existing HealthBench responses with the 3-judge jury"
    )
    parser.add_argument(
        "--responses",
        type=Path,
        nargs="+",
        required=True,
        help="JSONL files with {id, response}; config name is the file stem",
    )
    parser.add_argument(
        "--meta",
        type=Path,
        required=True,
        help="JSONL mapping {id, prompt_id, theme}",
    )
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--concurrency", type=int, default=DEFAULT_CONCURRENCY)
    parser.add_argument(
        "--judge-mode",
        choices=("grid", "per_criterion"),
        default=None,
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    asyncio.run(
        run_exam(
            response_paths=list(args.responses),
            meta_path=args.meta,
            out_dir=args.out_dir,
            concurrency=args.concurrency,
            judge_mode=args.judge_mode,
        )
    )
