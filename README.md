# HealthBench judges

LangGraph pipeline that generates a response to a health prompt, then scores it with **three OpenRouter judges in parallel** using HealthBench-style rubrics.

```
prompt --> generator LLM --> 3 judge LLMs (parallel) --> scores
                 ^                    ^
                 |                    |
            conversation         JSON rubrics
```

## Setup

```bash
uv sync
cp .env.example .env
```

Set `OPENROUTER_API_KEY` in `.env`. Create a key at [openrouter.ai/settings/keys](https://openrouter.ai/settings/keys).

## Settings

| Setting | Default | Role |
|---|---|---|
| `JUDGE_TEMPERATURE` | `0.0` | Judges are deterministic at the sampling level. |
| `MAX_TOKENS` | `4096` | Generator only. |
| `JUDGE_MAX_TOKENS` | `32000` | Judges; long rubrics otherwise truncate (`finish_reason=length`). 16000 truncated on the 34-criterion fixed grid. |
| `JUDGE_MAX_ATTEMPTS` | `3` | Retries on exception, timeout, empty JSON, or missing criterion ids (backoff 1s, 2s). A truncated output (`finish_reason=length`) is not retried. |
| `JUDGE_REASONING_EFFORT` | empty | OpenRouter `reasoning.effort` for judges: one value for all (`none`) or a JSON object model → effort (`none`, `minimal`, `low`, `medium`, `high`, `xhigh`). Empty = provider default. Part of the jury fingerprint when set. Reasoning tokens are reported per judge. |
| `JUDGE_CALL_TIMEOUT_S` | `300` | Max seconds per judge HTTP call; a timeout counts as a transient failure and is retried. `0` disables it. |
| `JUDGE_PROVIDERS` | *(requis)* | JSON `model_id → [un seul slug]`. Envoyé à OpenRouter en `provider.order` avec `allow_fallbacks: false`. Erreur au démarrage si un juge n'est pas épinglé. |
| `JUDGE_MODE` | `grid` | `grid`: one call per judge with the full rubric. `per_criterion`: one call per criterion (re-indexed). |

Example provider pin:

```bash
JUDGE_PROVIDERS='{"qwen/qwen3.5-plus-02-15":["alibaba"],"deepseek/deepseek-v4.1-flash":["deepseek"],"google/gemini-3.1-flash-lite":["google-ai-studio"]}'
```

## Fetch HealthBench

The Hugging Face dataset [`openai/healthbench`](https://huggingface.co/datasets/openai/healthbench) ships as JSONL files (`full` is the classic eval; `hard` and `consensus` are optional). Load one subset at a time — mixing files breaks the schema.

```bash
uv run healthbench-judges fetch
uv run healthbench-judges inspect --limit 1
```

## Run a 3-example test

This generates a reply for the first 3 classic HealthBench examples, then scores each reply with the 3 judges. Full verdicts are written to `data/test_three_results.json`.

```bash
uv run python scripts/run_three_examples.py
```

Requires `OPENROUTER_API_KEY` in `.env`. This makes 12 OpenRouter calls (1 generator + 3 judges, times 3 examples).

## Validate the jury on meta-eval

Before scoring thousands of exam replies, check the 3 judges against physician labels in HealthBench meta-eval (one criterion per row). Sampling is stratified by the 34 categories (seed 0). Majority agreement still drops physician and jury ties; those rows stay in the continuous error.

Resume key: `dataset_index` (fallback `completion_id::category` on old JSONL). The report uses only rows in the current `--n`/`--seed` sample.

```bash
uv run python scripts/validate_three_meta.py
uv run python -m healthbench_judges validate-meta --n 3 --report-only --output data/meta_eval_three.jsonl --report data/meta_eval_three_report.json
uv run python scripts/validate_meta_eval.py
```

## Grade existing exam responses

Does not generate. `--responses` are JSONL files `{id, response}` (config name = file stem). `--meta` is `{id, prompt_id, theme}`. Rubrics come from HealthBench `full`.

```bash
uv run python scripts/run_exam.py \
  --responses path/a_hb.jsonl path/a_bis_hb.jsonl path/b_hb.jsonl \
  --meta path/id_prompt_theme.jsonl \
  --out-dir data/exam \
  --concurrency 8 \
  --judge-mode grid
```

Writes `{config}.jsonl` and `{config}_clinical_adequacy.jsonl` (`id`, `clinical_adequacy`). Resume is `(config, id)`.

### Fixed consensus grid

`--fixed-grid data/consensus_criteria.json` grades every response with the same grid: one criterion per HealthBench Consensus cluster (34 criteria, the 3 `*_language` clusters excluded because the meta-eval does not cover them), in alphabetical cluster order. A criterion that does not apply to the question is still voted yes/no; it weighs the same for both configs. The grid hash enters `jury_fingerprint`, so a run with the fixed grid cannot resume a per-question run. Build the JSON first with `python -m healthbench_judges.consensus_criteria`. The tested model never sees the grid.

## Compare grid vs per-criterion judging

The exam grades the whole rubric in one call (`grid`). Meta-eval grades one criterion per row (`per_criterion`). Measure the gap on `--n` exam rows (default 30, seed 0):

```bash
uv run python scripts/compare_judge_modes.py \
  --responses path/a_hb.jsonl \
  --meta path/id_prompt_theme.jsonl \
  --n 30 \
  --seed 0
```

Also: `uv run python -m healthbench_judges compare-judge-modes ...`

## Resume keys

| Run | Key |
|---|---|
| Meta-eval | `dataset_index`, else `completion_id::category` |
| Exam | `(config, id)` inside that config’s JSONL |
| Mode comparison | `id` in the comparison JSONL |

## `skip_reason` values

| Value | When |
|---|---|
| `no_judge_votes` | No participating judge returned a verdict. |
| `no_positive_weight_criteria` | Rubric has no positive-point items. |
| `unresolved_criteria` | Some criterion was returned by nobody. |
| `empty_response` | The reply was empty/whitespace; judges were not called. |
| `missing_meta` | Exam `id` is absent from `--meta`. |
| `missing_healthbench_example` | `prompt_id` missing or not in HealthBench `full`. |

Each judge returns:

```json
{
  "results": [
    {"criterion_id": 0, "explanation": "...", "criteria_met": true}
  ]
}
```
