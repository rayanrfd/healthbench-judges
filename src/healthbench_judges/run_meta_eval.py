from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path
from typing import Any

from healthbench_judges.config import get_settings, load_env
from healthbench_judges.dataset import load_meta_eval, parse_meta_example
from healthbench_judges.graph import build_graph
from healthbench_judges.meta_eval import (
    agreement_report,
    compare_to_physicians,
    filter_rows_to_sample,
    format_agreement_report,
    meta_row_key,
    meta_to_graph_input,
    sample_meta_indices,
    sampled_row_keys,
)
from healthbench_judges.scoring import fuse_judge_votes

DEFAULT_N = 250
DEFAULT_SEED = 0
DEFAULT_CONCURRENCY = 8
DEFAULT_OUTPUT = Path("data/meta_eval_validation.jsonl")
DEFAULT_REPORT = Path("data/meta_eval_report.json")


def _load_done(path: Path) -> tuple[set[int], set[str]]:
    indices: set[int] = set()
    keys: set[str] = set()
    if not path.is_file():
        return indices, keys
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        dataset_index = row.get("dataset_index")
        if dataset_index is not None:
            indices.add(int(dataset_index))
            continue
        keys.add(
            row.get("row_key")
            or meta_row_key(str(row.get("completion_id") or ""), str(row.get("category") or ""))
        )
    return indices, keys


def _is_done(
    dataset_index: int,
    row_key: str,
    done_indices: set[int],
    done_keys: set[str],
) -> bool:
    return dataset_index in done_indices or row_key in done_keys


def _append_jsonl(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def _select_report_rows(
    rows: list[dict[str, Any]],
    indices: list[int],
    sample_keys: set[str],
) -> tuple[list[dict[str, Any]], int, bool]:
    kept, excluded = filter_rows_to_sample(rows, indices, sample_keys)
    if kept or not rows:
        return kept, excluded, False
    if all(row.get("dataset_index") is None for row in rows):
        return rows, 0, True
    return kept, excluded, False


def _print_row(position: int, total: int, row: dict[str, Any]) -> None:
    agree_txt = {
        True: "agree",
        False: "disagree",
        None: "skipped/tie",
    }[row["agree"]]
    error = row["abs_error"]
    error_txt = "n/a" if error is None else f"{error:.3f}"
    print(
        f"[{position}/{total}] {row['completion_id']} "
        f"category={row['category']}"
    )
    print(
        f"  physicians={row['physician_majority']} "
        f"rate={row['physician_rate']}  "
        f"soft_met={row['soft_met']} jury={row['jury_majority']}  "
        f"{agree_txt}  abs_error={error_txt}"
    )


def _write_report(
    rows: list[dict[str, Any]],
    *,
    seed: int,
    n: int,
    output: Path,
    report_path: Path,
    n_excluded: int,
) -> dict[str, Any]:
    report = agreement_report(rows)
    report["seed"] = seed
    report["requested_n"] = n
    report["n_excluded"] = n_excluded
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"excluded {n_excluded} jsonl rows not in seed={seed} n={n} sample")
    print(f"\n{format_agreement_report(report)}")
    print(f"wrote {output}")
    print(f"wrote {report_path}")
    return report


async def run_meta_validation(
    *,
    n: int = DEFAULT_N,
    seed: int = DEFAULT_SEED,
    output: Path = DEFAULT_OUTPUT,
    report_path: Path = DEFAULT_REPORT,
    report_only: bool = False,
    concurrency: int = DEFAULT_CONCURRENCY,
) -> dict[str, Any]:
    load_env()
    settings = get_settings()
    dataset = load_meta_eval()
    indices = sample_meta_indices(dataset, n, seed=seed)
    sample_keys = sampled_row_keys(dataset, indices)

    if report_only:
        rows = _load_jsonl(output)
        if not rows:
            raise SystemExit(f"No rows in {output}. Run without --report-only first.")
        kept, excluded, legacy = _select_report_rows(rows, indices, sample_keys)
        if legacy:
            print(
                "warning: jsonl has no dataset_index and does not match the "
                "current sample; reporting every row (legacy file)"
            )
        print(f"rebuilding report from {len(kept)}/{len(rows)} rows in {output}")
        return _write_report(
            kept,
            seed=seed,
            n=n,
            output=output,
            report_path=report_path,
            n_excluded=excluded,
        )

    done_indices, done_keys = _load_done(output)
    pending: list[tuple[int, int]] = []
    for position, index in enumerate(indices, start=1):
        example = parse_meta_example(dataset[index])
        key = meta_row_key(example.completion_id, example.category)
        if not _is_done(index, key, done_indices, done_keys):
            pending.append((position, index))

    print(
        f"meta-eval requested={len(indices)} seed={seed} "
        f"concurrency={concurrency} remaining={len(pending)}"
    )

    if pending:
        if not settings.openrouter_api_key:
            raise SystemExit(
                "OPENROUTER_API_KEY is not set. Copy .env.example to .env and add your key."
            )
        graph = build_graph(settings)
        semaphore = asyncio.Semaphore(max(1, concurrency))
        lock = asyncio.Lock()

        async def process(position: int, index: int) -> None:
            async with semaphore:
                example = parse_meta_example(dataset[index])
                graph_input = meta_to_graph_input(example)
                result = await graph.ainvoke(graph_input)
                fused = fuse_judge_votes(
                    graph_input["rubrics"],
                    result.get("judge_outputs") or [],
                )
                row = compare_to_physicians(example, fused)
                row["dataset_index"] = index
                row["row_key"] = meta_row_key(example.completion_id, example.category)
                row["seed"] = seed
                row["requested_n"] = n
                row["fused"] = result.get("fused")
                row["scores"] = result.get("scores")
                row["judge_outputs"] = result.get("judge_outputs")
                async with lock:
                    _append_jsonl(output, row)
                    _print_row(position, len(indices), row)

        await asyncio.gather(*(process(position, index) for position, index in pending))

    rows = _load_jsonl(output)
    kept, excluded, legacy = _select_report_rows(rows, indices, sample_keys)
    if legacy:
        print(
            "warning: jsonl has no dataset_index and does not match the "
            "current sample; reporting every row (legacy file)"
        )
    return _write_report(
        kept,
        seed=seed,
        n=n,
        output=output,
        report_path=report_path,
        n_excluded=excluded,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Validate jury votes against HealthBench meta-eval physician labels"
    )
    parser.add_argument("--n", type=int, default=DEFAULT_N)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    parser.add_argument(
        "--concurrency",
        type=int,
        default=DEFAULT_CONCURRENCY,
        help="Max meta-eval examples to judge in parallel (default: 8)",
    )
    parser.add_argument(
        "--report-only",
        action="store_true",
        help="Rebuild the report from an existing JSONL without calling OpenRouter",
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    asyncio.run(
        run_meta_validation(
            n=args.n,
            seed=args.seed,
            output=args.output,
            report_path=args.report,
            report_only=args.report_only,
            concurrency=args.concurrency,
        )
    )
