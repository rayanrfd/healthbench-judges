from __future__ import annotations

import argparse
import asyncio
import json
import random
from pathlib import Path
from typing import Any

from healthbench_judges.config import get_settings, load_env
from healthbench_judges.dataset import index_healthbench_by_prompt_id
from healthbench_judges.exam import load_meta_by_id, lookup_exam_item
from healthbench_judges.graph import build_graph, make_graph_input
from healthbench_judges.judge_modes import (
    compare_judge_outputs,
    empty_inter_judge,
    inter_judge_stats,
    summarize_mode_comparisons,
)
from healthbench_judges.jsonl_io import append_jsonl, read_jsonl
from healthbench_judges.scoring import fused_as_dict, fuse_judge_votes

DEFAULT_N = 30
DEFAULT_SEED = 0
DEFAULT_CONCURRENCY = 2
DEFAULT_OUTPUT = Path("data/judge_mode_compare.jsonl")
DEFAULT_REPORT = Path("data/judge_mode_compare_report.json")


def _done_ids(path: Path) -> set[int]:
    return {int(row["id"]) for row in read_jsonl(path) if "id" in row}


def _result_payload(result: dict[str, Any], rubrics: list[dict]) -> dict[str, Any]:
    fused = fuse_judge_votes(rubrics, result.get("judge_outputs") or [])
    return {
        "fused_score": fused.score,
        "fused": fused_as_dict(fused),
        "scores": result.get("scores") or {},
        "judge_outputs": result.get("judge_outputs") or [],
    }


def total_judge_cost(rows: list[dict[str, Any]]) -> dict[str, Any]:
    cost = 0.0
    n_priced = 0
    n_outputs = 0
    sources = {"observed": 0, "pinned_fallback": 0, "missing": 0}
    providers: dict[str, dict[str, int]] = {}
    for row in rows:
        for mode in ("grid", "per_criterion"):
            for output in (row.get(mode) or {}).get("judge_outputs") or []:
                n_outputs += 1
                if output.get("cost") is not None:
                    cost += float(output["cost"])
                    n_priced += 1
                source = output.get("provider_source")
                if source in ("observed", "pinned_fallback"):
                    sources[source] += 1
                else:
                    sources["missing"] += 1
                judge_id = str(output.get("judge_id"))
                provider = str(output.get("provider") or "missing")
                by_judge = providers.setdefault(judge_id, {})
                by_judge[provider] = by_judge.get(provider, 0) + 1
    return {
        "n_judge_outputs": n_outputs,
        "n_priced": n_priced,
        "cost_usd": cost if n_priced else None,
        "provider_source": sources,
        "providers": providers,
    }


async def compare_judge_modes(
    *,
    responses_path: Path,
    meta_path: Path,
    n: int = DEFAULT_N,
    seed: int = DEFAULT_SEED,
    output: Path = DEFAULT_OUTPUT,
    report_path: Path = DEFAULT_REPORT,
    concurrency: int = DEFAULT_CONCURRENCY,
) -> dict[str, Any]:
    load_env()
    settings = get_settings()
    if not settings.openrouter_api_key:
        raise SystemExit(
            "OPENROUTER_API_KEY is not set. Copy .env.example to .env and add your key."
        )

    source_rows = read_jsonl(responses_path)
    rng = random.Random(seed)
    shuffled = list(source_rows)
    rng.shuffle(shuffled)
    sample = shuffled[:n]
    meta_by_id = load_meta_by_id(read_jsonl(meta_path))
    examples_by_prompt = index_healthbench_by_prompt_id("full")
    graph = build_graph(settings)
    done = _done_ids(output)
    pending = [row for row in sample if int(row["id"]) not in done]
    print(
        f"compare-judge-modes n={len(sample)} seed={seed} "
        f"already_done={len(done)} remaining={len(pending)} "
        f"concurrency={concurrency}"
    )

    if pending:
        semaphore = asyncio.Semaphore(max(1, concurrency))
        lock = asyncio.Lock()

        async def grade_mode(graph_input: dict[str, Any], mode: str) -> dict[str, Any]:
            payload = {
                **graph_input,
                "judge_outputs": [],
                "judge_mode": mode,
            }
            result = await graph.ainvoke(payload)
            return _result_payload(result, payload["rubrics"])

        async def process(row: dict[str, Any]) -> None:
            async with semaphore:
                item_id = int(row["id"])
                lookup = lookup_exam_item(item_id, meta_by_id, examples_by_prompt)
                if lookup.skip_reason or lookup.example is None:
                    out_row = {
                        "id": item_id,
                        "prompt_id": lookup.prompt_id,
                        "theme": lookup.theme,
                        "skip_reason": lookup.skip_reason,
                        "grid": None,
                        "per_criterion": None,
                        "comparison": {
                            "n": 0,
                            "n_agree": 0,
                            "agreement": None,
                            "n_missing_grid": 0,
                            "n_missing_per_criterion": 0,
                            "disagreements": [],
                            "by_judge": {},
                        },
                        "inter_judge": {
                            "grid": empty_inter_judge(),
                            "per_criterion": empty_inter_judge(),
                        },
                    }
                else:
                    graph_input = make_graph_input(
                        [turn.model_dump() for turn in lookup.example.prompt],
                        [item.model_dump() for item in lookup.example.rubrics],
                        response=str(row.get("response") or ""),
                    )
                    grid_payload = await grade_mode(graph_input, "grid")
                    per_payload = await grade_mode(graph_input, "per_criterion")
                    comparison = compare_judge_outputs(
                        grid_payload["judge_outputs"],
                        per_payload["judge_outputs"],
                        item_id=item_id,
                        rubrics=graph_input["rubrics"],
                    )
                    out_row = {
                        "id": item_id,
                        "prompt_id": lookup.prompt_id,
                        "theme": lookup.theme,
                        "skip_reason": None,
                        "grid": grid_payload,
                        "per_criterion": per_payload,
                        "comparison": comparison,
                        "inter_judge": {
                            "grid": inter_judge_stats(
                                grid_payload["judge_outputs"],
                                graph_input["rubrics"],
                            ),
                            "per_criterion": inter_judge_stats(
                                per_payload["judge_outputs"],
                                graph_input["rubrics"],
                            ),
                        },
                    }
                async with lock:
                    append_jsonl(output, out_row)
                    agree = (out_row.get("comparison") or {}).get("agreement")
                    agree_txt = "n/a" if agree is None else f"{100 * agree:.1f}%"
                    print(
                        f"  id={item_id} skip={out_row.get('skip_reason')} "
                        f"criterion_agreement={agree_txt}"
                    )

        await asyncio.gather(*(process(row) for row in pending))

    sample_ids = {int(row["id"]) for row in sample}
    rows = [row for row in read_jsonl(output) if int(row["id"]) in sample_ids]
    report = summarize_mode_comparisons(rows)
    report["seed"] = seed
    report["requested_n"] = n
    report["responses"] = str(responses_path)
    report["cost"] = total_judge_cost(rows)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    cost = report["cost"].get("cost_usd")
    cost_txt = "n/a" if cost is None else f"${cost:.6f}"
    print(
        f"criterion_agreement={report['criterion_agreement']} "
        f"spearman_fused={report.get('spearman_fused')} "
        f"mean_abs_fused_diff={report['mean_abs_fused_diff']} "
        f"n_disagreements={report['n_disagreements']} "
        f"n_missing_grid={report.get('n_missing_grid', 0)} "
        f"n_missing_per_criterion={report.get('n_missing_per_criterion', 0)} "
        f"cost_usd={cost_txt}"
    )
    print(f"wrote {output}")
    print(f"wrote {report_path}")
    return report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Compare grid vs per-criterion judge operating modes"
    )
    parser.add_argument("--responses", type=Path, required=True)
    parser.add_argument("--meta", type=Path, required=True)
    parser.add_argument("--n", type=int, default=DEFAULT_N)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--concurrency", type=int, default=DEFAULT_CONCURRENCY)
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    asyncio.run(
        compare_judge_modes(
            responses_path=args.responses,
            meta_path=args.meta,
            n=args.n,
            seed=args.seed,
            output=args.output,
            report_path=args.report,
            concurrency=args.concurrency,
        )
    )
