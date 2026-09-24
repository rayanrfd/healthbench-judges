"""Compare grid vs per-criterion judge modes on existing exam responses."""

import sys
from pathlib import Path

from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parents[1] / ".env", encoding="utf-8")

from healthbench_judges.compare_judge_modes import main

if __name__ == "__main__":
    main(sys.argv[1:])
