from __future__ import annotations

import argparse
import json

from healthbench_judges.compare_judge_modes import DEFAULT_CONCURRENCY as COMPARE_CONCURRENCY
from healthbench_judges.compare_judge_modes import DEFAULT_N as COMPARE_N
from healthbench_judges.compare_judge_modes import DEFAULT_REPORT as COMPARE_REPORT
from healthbench_judges.compare_judge_modes import DEFAULT_OUTPUT as COMPARE_OUTPUT
from healthbench_judges.compare_judge_modes import DEFAULT_SEED as COMPARE_SEED
from healthbench_judges.compare_judge_modes import main as compare_modes_main
from healthbench_judges.dataset import (
    HealthBenchSubset,
    SUBSET_FILES,
    download_subset,
    load_healthbench,
    parse_example,
)
from healthbench_judges.run_exam import DEFAULT_CONCURRENCY as EXAM_CONCURRENCY
from healthbench_judges.run_exam import main as run_exam_main
from healthbench_judges.run_meta_eval import (
    DEFAULT_CONCURRENCY,
    DEFAULT_N,
    DEFAULT_REPORT,
    DEFAULT_SEED,
    main as run_meta_main,
)
from healthbench_judges.run_test import DEFAULT_LIMIT, DEFAULT_OUTPUT, main as run_test_main


def _add_subset_arg(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--subset",
        choices=tuple(SUBSET_FILES),
        default="full",
        help="HealthBench split to load (default: full, the classic eval)",
    )


def cmd_fetch(subset: HealthBenchSubset) -> None:
    path = download_subset(subset)
    dataset = load_healthbench(subset)
    print(f"subset={subset}")
    print(f"file={SUBSET_FILES[subset]}")
    print(f"cached_path={path}")
    print(f"examples={len(dataset)}")


def cmd_inspect(subset: HealthBenchSubset, limit: int) -> None:
    dataset = load_healthbench(subset)
    count = min(limit, len(dataset))
    print(f"subset={subset} showing={count}/{len(dataset)}")
    for index in range(count):
        example = parse_example(dataset[index])
        preview = {
            "prompt_id": example.prompt_id,
            "example_tags": example.example_tags,
            "n_turns": len(example.prompt),
            "n_rubrics": len(example.rubrics),
            "first_user_message": next(
                (turn.content for turn in example.prompt if turn.role == "user"),
                "",
            )[:240],
            "rubrics": [
                {"criterion": item.criterion, "points": item.points}
                for item in example.rubrics[:5]
            ],
        }
        print(json.dumps(preview, ensure_ascii=False, indent=2))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="healthbench-judges",
        description="Fetch HealthBench and run OpenRouter LangGraph judges",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    fetch_parser = subparsers.add_parser("fetch", help="Download a HealthBench subset")
    _add_subset_arg(fetch_parser)

    inspect_parser = subparsers.add_parser(
        "inspect", help="Print a few parsed HealthBench examples"
    )
    _add_subset_arg(inspect_parser)
    inspect_parser.add_argument("--limit", type=int, default=1)

    run_test_parser = subparsers.add_parser(
        "run-test",
        help="Generate and judge the first N HealthBench examples (default: 3)",
    )
    _add_subset_arg(run_test_parser)
    run_test_parser.add_argument("--limit", type=int, default=DEFAULT_LIMIT)
    run_test_parser.add_argument("--output", default=str(DEFAULT_OUTPUT))

    meta_parser = subparsers.add_parser(
        "validate-meta",
        help="Validate jury votes against 250 meta-eval physician labels",
    )
    meta_parser.add_argument("--n", type=int, default=DEFAULT_N)
    meta_parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    meta_parser.add_argument("--output", default="data/meta_eval_validation.jsonl")
    meta_parser.add_argument("--report", default=str(DEFAULT_REPORT))
    meta_parser.add_argument("--concurrency", type=int, default=DEFAULT_CONCURRENCY)
    meta_parser.add_argument(
        "--report-only",
        action="store_true",
        help="Rebuild the report from an existing JSONL without calling OpenRouter",
    )

    exam_parser = subparsers.add_parser(
        "run-exam",
        help="Grade existing response JSONL files without generating",
    )
    exam_parser.add_argument(
        "--responses",
        nargs="+",
        required=True,
        help="JSONL files with {id, response}; config name is the file stem",
    )
    exam_parser.add_argument(
        "--meta",
        required=True,
        help="JSONL mapping {id, prompt_id, theme}",
    )
    exam_parser.add_argument("--out-dir", required=True)
    exam_parser.add_argument("--concurrency", type=int, default=EXAM_CONCURRENCY)
    exam_parser.add_argument(
        "--judge-mode",
        choices=("grid", "per_criterion"),
        default=None,
    )
    exam_parser.add_argument(
        "--fixed-grid",
        default=None,
        help="data/consensus_criteria.json : même grille consensus pour toutes les questions",
    )

    compare_parser = subparsers.add_parser(
        "compare-judge-modes",
        help="Grade the same exam rows in grid and per_criterion modes",
    )
    compare_parser.add_argument("--responses", required=True)
    compare_parser.add_argument("--meta", required=True)
    compare_parser.add_argument("--n", type=int, default=COMPARE_N)
    compare_parser.add_argument("--seed", type=int, default=COMPARE_SEED)
    compare_parser.add_argument("--output", default=str(COMPARE_OUTPUT))
    compare_parser.add_argument("--report", default=str(COMPARE_REPORT))
    compare_parser.add_argument("--concurrency", type=int, default=COMPARE_CONCURRENCY)

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    if args.command == "fetch":
        cmd_fetch(args.subset)
    elif args.command == "inspect":
        cmd_inspect(args.subset, args.limit)
    elif args.command == "run-test":
        run_test_main(
            [
                "--subset",
                args.subset,
                "--limit",
                str(args.limit),
                "--output",
                args.output,
            ]
        )
    elif args.command == "validate-meta":
        argv = [
            "--n",
            str(args.n),
            "--seed",
            str(args.seed),
            "--output",
            args.output,
            "--report",
            args.report,
            "--concurrency",
            str(args.concurrency),
        ]
        if args.report_only:
            argv.append("--report-only")
        run_meta_main(argv)
    elif args.command == "run-exam":
        argv = [
            "--responses",
            *args.responses,
            "--meta",
            args.meta,
            "--out-dir",
            args.out_dir,
            "--concurrency",
            str(args.concurrency),
        ]
        if args.judge_mode:
            argv.extend(["--judge-mode", args.judge_mode])
        if args.fixed_grid:
            argv.extend(["--fixed-grid", args.fixed_grid])
        run_exam_main(argv)
    elif args.command == "compare-judge-modes":
        compare_modes_main(
            [
                "--responses",
                args.responses,
                "--meta",
                args.meta,
                "--n",
                str(args.n),
                "--seed",
                str(args.seed),
                "--output",
                args.output,
                "--report",
                args.report,
                "--concurrency",
                str(args.concurrency),
            ]
        )
    else:
        parser.error(f"Unknown command: {args.command}")
