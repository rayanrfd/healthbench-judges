"""Note des réponses existantes avec le jury de 3 juges (grilles des médecins).

Garanties pour le test de Richter (même instrument des deux côtés) :

- **Empreinte du jury** : chaque ligne porte `jury_fingerprint` (voir
  `instrument.py`). Une reprise refuse de continuer dans un fichier noté avec
  une autre empreinte.
- **Jury complet** : une réponse n'est notée que si les 3 juges ont rendu un
  verdict complet (aucune erreur, aucun critère manquant, provider présent).
  Sinon la ligne est `incomplete_jury`, sans score, et sera retentée.
- **Configs entrelacées** : pour chaque id, les configs sont notées ensemble,
  dans un ordre tiré au hasard (graine fixe). Une dérive du provider dans le
  temps touche alors les deux côtés de la même façon. Chaque ligne est
  horodatée (`scored_at`).
- **Pauses** : après plusieurs jurys incomplets d'affilée *dus à une panne
  passagère* (429, 5xx, délai dépassé), toute la campagne se met en pause puis
  reprend. Après la dernière pause, elle s'arrête proprement (code 3) ;
  relancer la même commande reprend là où elle s'est arrêtée.
- **Échecs déterministes** : un juge dont la sortie est tronquée
  (`finish_reason=length`) ou sans JSON exploitable échouera de nouveau à
  l'identique. Ces échecs ne déclenchent ni pause ni nouvelle passe ; si un juge
  y échoue sur plus de 20 % des réponses (après au moins 20 réponses), la
  campagne s'arrête tout de suite (code 2) au lieu de brûler des appels.
- **Taux d'échec** : si un juge reste en échec sur plus de
  `--max-judge-failure-rate` des réponses, la commande se termine en code 2.

Grille fixe (`--fixed-grid data/consensus_criteria.json`) : toutes les
réponses sont notées avec les mêmes critères HealthBench Consensus (voir
`fixed_grid.py`) au lieu de la grille propre à chaque conversation. Le hash de
la grille entre dans l'empreinte du jury. Le modèle testé ne voit jamais la
grille : elle n'est donnée qu'aux juges.

Les réponses courtes sont notées comme les autres. Une réponse vide n'est pas
envoyée aux juges (`empty_response`, sans score).

Le provider : avec `allow_fallbacks=False` et un seul provider épinglé,
OpenRouter ne peut pas router ailleurs ; un provider indisponible donne une
erreur, donc un jury incomplet. Quand OpenRouter ne renvoie pas le nom du
provider, la ligne indique `pinned_fallback` (provider supposé, non observé) ;
le résumé compte ces cas par juge.
"""

from __future__ import annotations

import argparse
import asyncio
import random
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from healthbench_judges.config import get_settings, load_env
from healthbench_judges.dataset import index_healthbench_by_prompt_id
from healthbench_judges.exam import ExamLookup, load_meta_by_id, lookup_exam_item
from healthbench_judges.fixed_grid import grid_sha256, load_fixed_grid
from healthbench_judges.graph import build_graph, make_graph_input
from healthbench_judges.instrument import jury_fingerprint
from healthbench_judges.jsonl_io import append_jsonl, read_jsonl, write_jsonl
from healthbench_judges.metrics import json_failure_rates, mean
from healthbench_judges.scoring import fused_as_dict, fuse_judge_votes

DEFAULT_CONCURRENCY = 8
DEFAULT_SEED = 0
DEFAULT_RETRY_PASSES = 1
DEFAULT_MAX_JUDGE_FAILURE_RATE = 0.05
PAUSE_AFTER_CONSECUTIVE_FAILURES = 5
DEFAULT_PAUSE_SECONDS: tuple[float, ...] = (60.0, 300.0, 900.0)

SKIP_INCOMPLETE_JURY = "incomplete_jury"
SKIP_EMPTY_RESPONSE = "empty_response"
RETRYABLE_SKIP_REASONS = frozenset(
    {SKIP_INCOMPLETE_JURY, "no_judge_votes", "unresolved_criteria"}
)

EARLY_STOP_MIN_ATTEMPTS = 20
EARLY_STOP_RATE = 0.20
DETERMINISTIC_MARKERS = ("no parseable judge JSON",)
KIND_TRANSIENT = "transient"
KIND_DETERMINISTIC = "deterministic"

EXIT_JUDGE_FAILURE_RATE = 2
EXIT_CAMPAIGN_STOPPED = 3


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _skip_reason_of(row: dict[str, Any]) -> str | None:
    fused = row.get("fused") or {}
    return fused.get("skip_reason")


def is_done(row: dict[str, Any]) -> bool:
    """Une ligne est définitive sauf si son motif de saut est à retenter."""
    return _skip_reason_of(row) not in RETRYABLE_SKIP_REASONS


def latest_rows_by_id(rows: list[dict[str, Any]]) -> dict[int, dict[str, Any]]:
    """Le fichier est en ajout seul : pour un id, la dernière ligne fait foi."""
    latest: dict[int, dict[str, Any]] = {}
    for row in rows:
        if "id" in row:
            latest[int(row["id"])] = row
    return latest


def check_resume_fingerprint(path: Path, fingerprint: str) -> None:
    found = {row.get("jury_fingerprint") for row in read_jsonl(path)}
    if found and found != {fingerprint}:
        shown = ", ".join(sorted(str(item) for item in found))
        raise SystemExit(
            f"{path} : déjà noté avec une autre empreinte de jury ({shown}) ; "
            f"empreinte courante {fingerprint}. Le jury a changé (prompt, modèles, "
            "providers, mode, température ou fusion). Reprendre ici mélangerait "
            "deux instruments : utiliser un autre --out-dir."
        )


def expected_judge_ids(settings: Any) -> list[str]:
    return [f"judge_{index}" for index in range(len(settings.judge_models))]


def incomplete_judges(
    judge_outputs: list[dict[str, Any]], expected_ids: list[str]
) -> list[str]:
    """Juges absents, en erreur, partiels ou sans provider."""
    by_id = {str(output.get("judge_id")): output for output in judge_outputs}
    bad: list[str] = []
    for judge_id in expected_ids:
        output = by_id.get(judge_id)
        if (
            output is None
            or output.get("error")
            or not (output.get("verdict") or {}).get("results")
            or output.get("missing_ids")
            or not output.get("provider")
        ):
            bad.append(judge_id)
    return bad


def judge_failure_kinds(
    judge_outputs: list[dict[str, Any]], expected_ids: list[str]
) -> dict[str, str]:
    """Pour chaque juge incomplet : `deterministic` (sortie tronquée ou sans JSON
    exploitable, un nouvel essai échouera pareil) ou `transient` (panne, 429, délai)."""
    by_id = {str(output.get("judge_id")): output for output in judge_outputs}
    kinds: dict[str, str] = {}
    for judge_id in incomplete_judges(judge_outputs, expected_ids):
        output = by_id.get(judge_id) or {}
        error = str(output.get("error") or "")
        deterministic = (
            output.get("finish_reason") == "length"
            or bool(output.get("missing_ids"))
            or any(marker in error for marker in DETERMINISTIC_MARKERS)
        )
        kinds[judge_id] = KIND_DETERMINISTIC if deterministic else KIND_TRANSIENT
    return kinds


def overall_failure_kind(kinds: dict[str, str]) -> str | None:
    """`transient` dès qu'un juge a eu une panne passagère, sinon `deterministic`."""
    if not kinds:
        return None
    return KIND_TRANSIENT if KIND_TRANSIENT in kinds.values() else KIND_DETERMINISTIC


def _skipped_row(
    lookup: ExamLookup,
    *,
    config: str,
    skip_reason: str,
    fingerprint: str,
) -> dict[str, Any]:
    return {
        "id": lookup.item_id,
        "prompt_id": lookup.prompt_id,
        "theme": lookup.theme,
        "config": config,
        "jury_fingerprint": fingerprint,
        "scored_at": _now(),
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
    fingerprint: str,
    expected_ids: list[str],
    response: str,
) -> dict[str, Any]:
    outputs = result.get("judge_outputs") or []
    fused_dict = fused_as_dict(fuse_judge_votes(rubrics, outputs))
    score = fused_dict["score"]
    if response.strip():
        missing = incomplete_judges(outputs, expected_ids)
        if missing:
            kinds = judge_failure_kinds(outputs, expected_ids)
            fused_dict.update(
                {
                    "score": None,
                    "skipped": True,
                    "skip_reason": SKIP_INCOMPLETE_JURY,
                    "incomplete_judges": missing,
                    "failure_kinds": kinds,
                    "failure_kind": overall_failure_kind(kinds),
                }
            )
            score = None
    return {
        "id": lookup.item_id,
        "prompt_id": lookup.prompt_id,
        "theme": lookup.theme,
        "config": config,
        "jury_fingerprint": fingerprint,
        "scored_at": _now(),
        "fused_score": score,
        "fused": fused_dict,
        "scores": result.get("scores") or {},
        "judge_outputs": outputs,
    }


def _error_row(
    lookup: ExamLookup,
    *,
    config: str,
    fingerprint: str,
    expected_ids: list[str],
    error: str,
) -> dict[str, Any]:
    row = _skipped_row(
        lookup, config=config, skip_reason=SKIP_INCOMPLETE_JURY, fingerprint=fingerprint
    )
    row["fused"]["incomplete_judges"] = list(expected_ids)
    row["fused"]["failure_kinds"] = {judge_id: KIND_TRANSIENT for judge_id in expected_ids}
    row["fused"]["failure_kind"] = KIND_TRANSIENT
    row["graph_error"] = error
    return row


def provider_source_counts(rows: list[dict[str, Any]]) -> dict[str, dict[str, int]]:
    counts: dict[str, Counter] = defaultdict(Counter)
    for row in rows:
        for output in row.get("judge_outputs") or []:
            judge_id = str(output.get("judge_id") or "unknown")
            counts[judge_id][str(output.get("provider_source") or "none")] += 1
    return {judge_id: dict(counter) for judge_id, counter in sorted(counts.items())}


def judge_failure_rates(
    rows: list[dict[str, Any]], expected_ids: list[str]
) -> dict[str, dict[str, Any]]:
    """Part des réponses (jury sollicité) où chaque juge reste incomplet."""
    attempted = [
        row
        for row in rows
        if _skip_reason_of(row) not in (SKIP_EMPTY_RESPONSE, "missing_meta",
                                        "missing_healthbench_example")
    ]
    report: dict[str, dict[str, Any]] = {}
    for judge_id in expected_ids:
        n_bad = sum(
            1
            for row in attempted
            if judge_id in ((row.get("fused") or {}).get("incomplete_judges") or [])
        )
        n = len(attempted)
        report[judge_id] = {
            "n": n,
            "n_incomplete": n_bad,
            "rate": None if n == 0 else n_bad / n,
        }
    return report


def judge_usage(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Coût, appels, durée et tokens par juge sur TOUTES les lignes écrites
    (y compris les passes relancées : elles ont été payées)."""
    acc: dict[str, dict[str, Any]] = {}
    for row in rows:
        for output in row.get("judge_outputs") or []:
            judge_id = str(output.get("judge_id") or "unknown")
            stats = acc.setdefault(
                judge_id,
                {"n_outputs": 0, "n_calls": 0, "cost": 0.0, "output_tokens": 0,
                 "reasoning_tokens": 0, "durations": []},
            )
            stats["n_outputs"] += 1
            stats["n_calls"] += int(output.get("n_calls") or 0)
            stats["cost"] += float(output.get("cost") or 0.0)
            stats["output_tokens"] += int(output.get("output_tokens") or 0)
            stats["reasoning_tokens"] += int(output.get("reasoning_tokens") or 0)
            if output.get("duration_s") is not None:
                stats["durations"].append(float(output["duration_s"]))
    report: dict[str, dict[str, Any]] = {}
    for judge_id, stats in sorted(acc.items()):
        durations = stats.pop("durations")
        stats["cost"] = round(stats["cost"], 6)
        stats["duration_s_mean"] = mean(durations)
        stats["duration_s_max"] = max(durations) if durations else None
        report[judge_id] = stats
    return report


def summarize_exam_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    latest = list(latest_rows_by_id(rows).values())
    scored = [row for row in latest if row.get("fused_score") is not None]
    skipped_reasons = Counter(
        reason for reason in (_skip_reason_of(row) for row in latest) if reason
    )
    fingerprints = sorted(
        {str(row.get("jury_fingerprint")) for row in latest if row.get("jury_fingerprint")}
    )
    return {
        "n": len(latest),
        "n_scored": len(scored),
        "n_skipped": len(latest) - len(scored),
        "skipped_by_reason": dict(skipped_reasons),
        "mean_fused_score": mean([float(row["fused_score"]) for row in scored]),
        "json_failures": json_failure_rates(latest),
        "provider_source": provider_source_counts(latest),
        "jury_fingerprints": fingerprints,
        "judge_usage": judge_usage(rows),
    }


def _print_summary(config: str, summary: dict[str, Any]) -> None:
    mean_score = summary["mean_fused_score"]
    mean_txt = "n/a" if mean_score is None else f"{mean_score:.4f}"
    print(
        f"{config}: scored={summary['n_scored']} skipped={summary['n_skipped']} "
        f"mean_fused_score={mean_txt} jury={','.join(summary['jury_fingerprints'])}"
    )
    if summary["skipped_by_reason"]:
        print(f"  skip_reason: {summary['skipped_by_reason']}")
    failures = summary.get("json_failures") or {}
    sources = summary.get("provider_source") or {}
    if not failures:
        print("  judges: none")
        return
    for judge_id, stats in failures.items():
        print(
            f"  {judge_id} ({stats.get('model')}): "
            f"failed={stats['n_failed']}/{stats['n']} "
            f"partial={stats.get('n_partial', 0)} "
            f"length={stats.get('n_length_truncated', 0)} "
            f"provider_source={sources.get(judge_id, {})}"
        )
    for judge_id, usage in (summary.get("judge_usage") or {}).items():
        mean_d = usage.get("duration_s_mean")
        max_d = usage.get("duration_s_max")
        print(
            f"  {judge_id} usage: calls={usage['n_calls']} cost={usage['cost']:.4f} "
            f"tokens={usage['output_tokens']} "
            f"reasoning={usage.get('reasoning_tokens', 0)} "
            f"duration_mean={'n/a' if mean_d is None else f'{mean_d:.1f}s'} "
            f"duration_max={'n/a' if max_d is None else f'{max_d:.1f}s'}"
        )


def write_clinical_adequacy(rows: list[dict[str, Any]], path: Path) -> None:
    latest = latest_rows_by_id(rows)
    compact = [
        {
            "id": item_id,
            "clinical_adequacy": latest[item_id].get("fused_score"),
            "jury_fingerprint": latest[item_id].get("jury_fingerprint"),
        }
        for item_id in sorted(latest)
    ]
    write_jsonl(path, compact)


def interleaved_tasks(
    pending_by_config: dict[str, dict[int, dict[str, Any]]], seed: int
) -> list[tuple[str, dict[str, Any]]]:
    """Par id croissant ; pour chaque id, les configs dans un ordre tiré au hasard."""
    configs = list(pending_by_config)
    all_ids = sorted(set().union(*(set(rows) for rows in pending_by_config.values())))
    tasks: list[tuple[str, dict[str, Any]]] = []
    for item_id in all_ids:
        order = list(configs)
        random.Random(f"{seed}:{item_id}").shuffle(order)
        for config in order:
            row = pending_by_config[config].get(item_id)
            if row is not None:
                tasks.append((config, row))
    return tasks


@dataclass
class CircuitBreaker:
    """Pause globale après `threshold` jurys incomplets d'affilée ; arrêt après la dernière pause."""

    pause_seconds: tuple[float, ...]
    threshold: int = PAUSE_AFTER_CONSECUTIVE_FAILURES
    consecutive: int = 0
    n_pauses: int = 0
    stopped: bool = False
    pausing: bool = False
    gate: asyncio.Event = field(default_factory=asyncio.Event)

    def __post_init__(self) -> None:
        self.gate.set()

    def record(self, complete: bool, *, deterministic: bool = False) -> float | None:
        """Renvoie la durée de pause à observer, ou None.

        Un échec déterministe (sortie tronquée) ne compte pas : attendre ne
        change rien, et il ne doit pas non plus remettre le compteur à zéro.
        """
        if complete:
            self.consecutive = 0
            return None
        if deterministic:
            return None
        self.consecutive += 1
        if self.consecutive < self.threshold or self.pausing or self.stopped:
            return None
        if self.n_pauses >= len(self.pause_seconds):
            self.stopped = True
            self.gate.set()
            return None
        delay = self.pause_seconds[self.n_pauses]
        self.n_pauses += 1
        self.pausing = True
        self.gate.clear()
        return delay

    async def pause(self, delay: float) -> None:
        await asyncio.sleep(delay)
        self.consecutive = 0
        self.pausing = False
        self.gate.set()


async def run_exam(
    *,
    response_paths: list[Path],
    meta_path: Path,
    out_dir: Path,
    concurrency: int = DEFAULT_CONCURRENCY,
    judge_mode: str | None = None,
    seed: int = DEFAULT_SEED,
    retry_passes: int = DEFAULT_RETRY_PASSES,
    pause_seconds: tuple[float, ...] = DEFAULT_PAUSE_SECONDS,
    max_judge_failure_rate: float = DEFAULT_MAX_JUDGE_FAILURE_RATE,
    fixed_grid_path: Path | None = None,
    early_stop_min_attempts: int = EARLY_STOP_MIN_ATTEMPTS,
    early_stop_rate: float = EARLY_STOP_RATE,
) -> dict[str, Any]:
    missing = [str(path) for path in [*response_paths, meta_path] if not Path(path).is_file()]
    if missing:
        raise SystemExit(f"fichier(s) introuvable(s) : {', '.join(missing)}")
    load_env()
    settings = get_settings()
    mode = judge_mode or settings.judge_mode
    fixed_rubrics: list[dict] | None = None
    fixed_sha: str | None = None
    if fixed_grid_path is not None:
        grid = load_fixed_grid(fixed_grid_path)
        fixed_rubrics = [item.model_dump() for item in grid]
        fixed_sha = grid_sha256(grid)
        print(f"grille fixe : {len(grid)} critères, sha256={fixed_sha[:12]}")
    fingerprint = jury_fingerprint(settings, mode, fixed_grid_sha256=fixed_sha)
    expected_ids = expected_judge_ids(settings)
    out_dir.mkdir(parents=True, exist_ok=True)

    configs = [path.stem for path in response_paths]
    if len(set(configs)) != len(configs):
        raise SystemExit(f"noms de config en double : {configs}")
    output_paths = {name: out_dir / f"{name}.jsonl" for name in configs}
    for path in output_paths.values():
        check_resume_fingerprint(path, fingerprint)

    source_by_config: dict[str, dict[int, dict[str, Any]]] = {
        path.stem: latest_rows_by_id(read_jsonl(path)) for path in response_paths
    }
    print(f"jury_fingerprint={fingerprint} mode={mode} concurrency={concurrency}")

    meta_by_id = load_meta_by_id(read_jsonl(meta_path))
    examples_by_prompt = None
    graph = None
    breaker = CircuitBreaker(pause_seconds=tuple(pause_seconds))
    lock = asyncio.Lock()
    attempted_by_judge: Counter = Counter()
    deterministic_by_judge: Counter = Counter()
    early_stop: dict[str, float] = {}

    async def process(config: str, row: dict[str, Any]) -> None:
        async with semaphore:
            await breaker.gate.wait()
            if breaker.stopped or early_stop:
                return
            item_id = int(row["id"])
            response = str(row.get("response") or "")
            lookup = lookup_exam_item(item_id, meta_by_id, examples_by_prompt)
            if lookup.skip_reason or lookup.example is None:
                out_row = _skipped_row(
                    lookup,
                    config=config,
                    skip_reason=lookup.skip_reason or "missing_healthbench_example",
                    fingerprint=fingerprint,
                )
            else:
                graph_input = make_graph_input(
                    [turn.model_dump() for turn in lookup.example.prompt],
                    fixed_rubrics
                    if fixed_rubrics is not None
                    else [item.model_dump() for item in lookup.example.rubrics],
                    response=response,
                    judge_mode=mode,
                )
                try:
                    result = await graph.ainvoke(graph_input)
                    out_row = _scored_row(
                        lookup,
                        config=config,
                        result=result,
                        rubrics=graph_input["rubrics"],
                        fingerprint=fingerprint,
                        expected_ids=expected_ids,
                        response=response,
                    )
                except Exception as exc:  # le graphe ne doit pas tuer la campagne
                    out_row = _error_row(
                        lookup,
                        config=config,
                        fingerprint=fingerprint,
                        expected_ids=expected_ids,
                        error=f"{type(exc).__name__}: {exc}",
                    )
        async with lock:
            append_jsonl(output_paths[config], out_row)
            reason = _skip_reason_of(out_row)
            score = out_row.get("fused_score")
            score_txt = "n/a" if score is None else f"{score:.3f}"
            print(f"  [{config} id={out_row['id']}] score={score_txt} skip={reason}")
            fused_out = out_row.get("fused") or {}
            if reason in (None, SKIP_INCOMPLETE_JURY):
                kinds = fused_out.get("failure_kinds") or {}
                for judge_id in expected_ids:
                    attempted_by_judge[judge_id] += 1
                    if kinds.get(judge_id) == KIND_DETERMINISTIC:
                        deterministic_by_judge[judge_id] += 1
                for judge_id in expected_ids:
                    n_tried = attempted_by_judge[judge_id]
                    rate = deterministic_by_judge[judge_id] / n_tried
                    if (
                        n_tried >= early_stop_min_attempts
                        and rate > early_stop_rate
                        and judge_id not in early_stop
                    ):
                        early_stop[judge_id] = rate
                        print(
                            f"  ARRÊT ANTICIPÉ : {judge_id} échoue de façon répétée "
                            f"({rate:.0%} sur {n_tried} réponses, sortie tronquée ou sans JSON)."
                        )
            delay = breaker.record(
                reason != SKIP_INCOMPLETE_JURY,
                deterministic=fused_out.get("failure_kind") == KIND_DETERMINISTIC,
            )
            if breaker.stopped:
                print("  ARRÊT : jurys incomplets persistants après toutes les pauses.")
        if delay is not None:
            print(f"  PAUSE {delay:.0f}s : {breaker.threshold} jurys incomplets d'affilée.")
            await breaker.pause(delay)

    semaphore = asyncio.Semaphore(max(1, concurrency))
    for pass_index in range(1 + max(0, retry_passes)):
        pending_by_config: dict[str, dict[int, dict[str, Any]]] = {}
        n_pending = 0
        for config in configs:
            done = {
                item_id
                for item_id, row in latest_rows_by_id(read_jsonl(output_paths[config])).items()
                if is_done(row)
            }
            hopeless = set()
            if pass_index > 0:
                hopeless = {
                    item_id
                    for item_id, row in latest_rows_by_id(read_jsonl(output_paths[config])).items()
                    if (row.get("fused") or {}).get("failure_kind") == KIND_DETERMINISTIC
                }
            pending = {
                item_id: row
                for item_id, row in source_by_config[config].items()
                if item_id not in done and item_id not in hopeless
            }
            pending_by_config[config] = pending
            n_pending += len(pending)
            print(
                f"{config}: source={len(source_by_config[config])} "
                f"done={len(done)} pending={len(pending)} (passe {pass_index + 1})"
            )
        if n_pending == 0:
            break
        if not settings.openrouter_api_key:
            raise SystemExit(
                "OPENROUTER_API_KEY is not set. Copy .env.example to .env and add your key."
            )
        if graph is None:
            graph = build_graph(settings)
        if examples_by_prompt is None:
            examples_by_prompt = index_healthbench_by_prompt_id("full")
        tasks = interleaved_tasks(pending_by_config, seed)
        await asyncio.gather(*(process(config, row) for config, row in tasks))
        if breaker.stopped or early_stop:
            break

    summaries: dict[str, dict[str, Any]] = {}
    all_latest: list[dict[str, Any]] = []
    for config in configs:
        rows = read_jsonl(output_paths[config])
        compact_path = out_dir / f"{config}_clinical_adequacy.jsonl"
        write_clinical_adequacy(rows, compact_path)
        summary = summarize_exam_rows(rows)
        summaries[config] = summary
        all_latest.extend(latest_rows_by_id(rows).values())
        _print_summary(config, summary)
        print(f"  wrote {output_paths[config]}")
        print(f"  wrote {compact_path}")

    failure_rates = judge_failure_rates(all_latest, expected_ids)
    alerts = {
        judge_id: stats
        for judge_id, stats in failure_rates.items()
        if stats["rate"] is not None and stats["rate"] > max_judge_failure_rate
    }
    for judge_id, stats in failure_rates.items():
        rate_txt = "n/a" if stats["rate"] is None else f"{stats['rate']:.1%}"
        print(f"  {judge_id}: incomplet {stats['n_incomplete']}/{stats['n']} ({rate_txt})")
    return {
        "jury_fingerprint": fingerprint,
        "judge_mode": mode,
        "fixed_grid_sha256": fixed_sha,
        "n_fixed_criteria": None if fixed_rubrics is None else len(fixed_rubrics),
        "configs": summaries,
        "judge_failure_rates": failure_rates,
        "failure_alerts": alerts,
        "stopped": breaker.stopped,
        "n_pauses": breaker.n_pauses,
        "early_stop": early_stop,
    }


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
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help="Graine de l'ordre des configs pour chaque id",
    )
    parser.add_argument(
        "--retry-passes",
        type=int,
        default=DEFAULT_RETRY_PASSES,
        help="Passes supplémentaires sur les jurys incomplets",
    )
    parser.add_argument(
        "--max-judge-failure-rate",
        type=float,
        default=DEFAULT_MAX_JUDGE_FAILURE_RATE,
        help="Au-delà, code de sortie 2 (jury dégradé)",
    )
    parser.add_argument(
        "--fixed-grid",
        type=Path,
        default=None,
        help="data/consensus_criteria.json : même grille consensus pour toutes les questions",
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    result = asyncio.run(
        run_exam(
            response_paths=list(args.responses),
            meta_path=args.meta,
            out_dir=args.out_dir,
            concurrency=args.concurrency,
            judge_mode=args.judge_mode,
            seed=args.seed,
            retry_passes=args.retry_passes,
            max_judge_failure_rate=args.max_judge_failure_rate,
            fixed_grid_path=args.fixed_grid,
        )
    )
    if result["stopped"]:
        print(
            "Campagne arrêtée (jurys incomplets persistants). Les lignes écrites sont "
            "gardées : relancer la même commande plus tard pour reprendre."
        )
        raise SystemExit(EXIT_CAMPAIGN_STOPPED)
    if result.get("early_stop"):
        print(
            "Arrêt anticipé : sortie tronquée ou sans JSON exploitable sur trop de réponses "
            f"pour {sorted(result['early_stop'])}. Corriger ce juge (max_tokens, raisonnement, "
            "format de la grille) avant de relancer ; les lignes écrites sont gardées."
        )
        raise SystemExit(EXIT_JUDGE_FAILURE_RATE)
    if result["failure_alerts"]:
        print(
            "Jury dégradé : taux d'échec au-dessus du seuil pour "
            f"{sorted(result['failure_alerts'])}. Ne pas lancer Richter sans examen."
        )
        raise SystemExit(EXIT_JUDGE_FAILURE_RATE)
