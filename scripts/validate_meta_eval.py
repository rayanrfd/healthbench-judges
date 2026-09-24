"""Validate the 3-judge jury against HealthBench meta-eval physician labels."""

from pathlib import Path

from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parents[1] / ".env", encoding="utf-8")

from healthbench_judges.run_meta_eval import main

if __name__ == "__main__":
    main()
