"""Grade existing HealthBench responses (no generation)."""

import sys
from pathlib import Path

from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parents[1] / ".env", encoding="utf-8")

from healthbench_judges.run_exam import main

if __name__ == "__main__":
    main(sys.argv[1:])
