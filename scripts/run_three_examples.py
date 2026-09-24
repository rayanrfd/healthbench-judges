"""Smoke-test: generate + judge the first 3 classic HealthBench examples."""

from pathlib import Path

from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parents[1] / ".env", encoding="utf-8")

from healthbench_judges.run_test import main

if __name__ == "__main__":
    main()
