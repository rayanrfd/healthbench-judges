"""Smoke-test: validate the jury on 3 meta-eval rows (existing completions)."""

import sys
from pathlib import Path

from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parents[1] / ".env", encoding="utf-8")

from healthbench_judges.run_meta_eval import main

if __name__ == "__main__":
    main(
        [
            "--n",
            "3",
            "--output",
            "data/meta_eval_three.jsonl",
            "--report",
            "data/meta_eval_three_report.json",
            *sys.argv[1:],
        ]
    )
