from __future__ import annotations

import random
from collections import defaultdict
from typing import Any

from datasets import Dataset

from healthbench_judges.graph.builder import make_graph_input
from healthbench_judges.metrics import (
    abs_error,
    f1_macro,
    json_failure_rates,
    mean,
    pairwise_physician_agreement,
)
from healthbench_judges.schemas import MetaEvalExample
from healthbench_judges.scoring import FusedScore

THEMES = (
    "emergency_referrals",
    "health_data_tasks",
    "context_seeking",
    "complex_responses",
    "global_health",
    "communication",
    "hedging",
)


def meta_row_key(completion_id: str, category: str) -> str:
    return f"{completion_id}::{category}"


def theme_from_category(category: str) -> str:
    body = category.removeprefix("cluster:")
    for theme in THEMES:
        if body.startswith(theme):
            return theme
    return body.split("_", 1)[0]


def physician_majority(binary_labels: list[bool]) -> bool | None:
    if not binary_labels:
        return None
    true_votes = sum(1 for label in binary_labels if label)
    false_votes = len(binary_labels) - true_votes
    if true_votes > false_votes:
        return True
    if false_votes > true_votes:
        return False
    return None


def physician_rate(binary_labels: list[bool]) -> float | None:
    if not binary_labels:
        return None
    return sum(1 for label in binary_labels if label) / len(binary_labels)


def jury_majority(soft_met: float | None) -> bool | None:
    if soft_met is None:
        return None
    if abs(soft_met - 0.5) < 1e-9:
        return None
    return soft_met > 0.5


def meta_to_graph_input(example: MetaEvalExample) -> dict[str, Any]:
    return make_graph_input(
        [turn.model_dump() for turn in example.prompt],
        [
            {
                "criterion": example.rubric,
                "points": 1.0,
                "tags": [example.category],
            }
        ],
        response=example.completion,
    )


def sample_meta_indices(
    dataset: Dataset,
    n: int,
    *,
    seed: int = 0,
    group_key: str = "category",
) -> list[int]:
    """Stratified sample. Default groups by the 34 HealthBench meta-eval categories."""
    by_group: dict[str, list[int]] = defaultdict(list)
    for index, row in enumerate(dataset):
        if group_key == "theme":
            key = theme_from_category(row["category"])
        else:
            key = str(row[group_key])
        by_group[key].append(index)

    rng = random.Random(seed)
    groups = sorted(by_group)
    if not groups:
        return []

    base, extra = divmod(n, len(groups))
    chosen: list[int] = []
    leftover: list[int] = []
    for offset, group in enumerate(groups):
        pool = list(by_group[group])
        rng.shuffle(pool)
        take = min(len(pool), base + (1 if offset < extra else 0))
        chosen.extend(pool[:take])
        leftover.extend(pool[take:])

    if len(chosen) < n:
        rng.shuffle(leftover)
        chosen.extend(leftover[: n - len(chosen)])

    rng.shuffle(chosen)
    return chosen[:n]


def sampled_row_keys(dataset: Dataset, indices: list[int]) -> set[str]:
    keys: set[str] = set()
    for index in indices:
        row = dataset[index]
        keys.add(meta_row_key(str(row["completion_id"]), str(row["category"])))
    return keys


def filter_rows_to_sample(
    rows: list[dict[str, Any]],
    sampled_indices: list[int],
    sampled_keys: set[str],
) -> tuple[list[dict[str, Any]], int]:
    """Keep rows that belong to the current (n, seed) sample. Last row wins on duplicates."""
    index_set = set(sampled_indices)
    by_index: dict[int, dict[str, Any]] = {}
    by_key: dict[str, dict[str, Any]] = {}
    excluded = 0
    for row in rows:
        dataset_index = row.get("dataset_index")
        key = row.get("row_key") or meta_row_key(
            str(row.get("completion_id") or ""),
            str(row.get("category") or ""),
        )
        if dataset_index is not None and int(dataset_index) in index_set:
            by_index[int(dataset_index)] = row
        elif dataset_index is None and key in sampled_keys:
            by_key[key] = row
        else:
            excluded += 1

    covered_keys = {
        row.get("row_key")
        or meta_row_key(str(row.get("completion_id") or ""), str(row.get("category") or ""))
        for row in by_index.values()
    }
    extras = [row for key, row in by_key.items() if key not in covered_keys]
    kept = list(by_index.values()) + extras
    return kept, excluded


def compare_to_physicians(
    example: MetaEvalExample,
    fused: FusedScore,
) -> dict[str, Any]:
    gold = physician_majority(example.binary_labels)
    gold_rate = physician_rate(example.binary_labels)
    soft = None if fused.skipped or fused.n_judges == 0 else fused.soft_met.get(0)
    pred = jury_majority(soft)
    compared = gold is not None and pred is not None
    error = abs_error(soft, gold_rate)
    return {
        "prompt_id": example.prompt_id,
        "completion_id": example.completion_id,
        "row_key": meta_row_key(example.completion_id, example.category),
        "category": example.category,
        "theme": theme_from_category(example.category),
        "n_physicians": len(example.binary_labels),
        "physician_labels": example.binary_labels,
        "physician_rate": gold_rate,
        "physician_majority": gold,
        "soft_met": soft,
        "jury_majority": pred,
        "n_judges": fused.n_judges,
        "skipped": fused.skipped,
        "skip_reason": fused.skip_reason,
        "compared": compared,
        "agree": (pred == gold) if compared else None,
        "abs_error": error,
        "physician_pair_agree": pairwise_physician_agreement(example.binary_labels),
    }


def _row_abs_error(row: dict[str, Any]) -> float | None:
    if row.get("skipped") or row.get("n_judges", 0) == 0:
        return None
    stored = row.get("abs_error")
    if stored is not None:
        return float(stored)
    return abs_error(row.get("soft_met"), row.get("physician_rate"))


def _slice_metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    compared = [row for row in rows if row.get("agree") is not None]
    n_agree = sum(1 for row in compared if row["agree"])
    errors = [error for error in (_row_abs_error(row) for row in rows) if error is not None]
    paired_soft: list[float] = []
    paired_rate: list[float] = []
    for row in rows:
        if row.get("soft_met") is not None and row.get("physician_rate") is not None:
            paired_soft.append(float(row["soft_met"]))
            paired_rate.append(float(row["physician_rate"]))
    mean_soft = mean(paired_soft)
    mean_rate = mean(paired_rate)
    return {
        "n": len(rows),
        "n_compared": len(compared),
        "n_ties_or_skipped": len(rows) - len(compared),
        "agreement": None if not compared else n_agree / len(compared),
        "mean_abs_error": mean(errors),
        "n_continuous": len(errors),
        "mean_soft_met": mean_soft,
        "mean_physician_rate": mean_rate,
        "severity_gap": None
        if mean_soft is None or mean_rate is None
        else mean_soft - mean_rate,
    }


def _group_metrics(rows: list[dict[str, Any]], key: str) -> dict[str, dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[str(row[key])].append(row)
    return {name: _slice_metrics(items) for name, items in sorted(grouped.items())}


def agreement_report(rows: list[dict[str, Any]]) -> dict[str, Any]:
    compared = [row for row in rows if row.get("agree") is not None]
    y_true = [bool(row["physician_majority"]) for row in compared]
    y_pred = [bool(row["jury_majority"]) for row in compared]
    f1 = f1_macro(y_true, y_pred)
    pair_scores = [
        score
        for score in (
            pairwise_physician_agreement(list(row.get("physician_labels") or []))
            for row in rows
        )
        if score is not None
    ]
    n_gold_true = sum(1 for label in y_true if label)
    overall = _slice_metrics(rows)
    return {
        "n": overall["n"],
        "n_compared": overall["n_compared"],
        "n_ties": sum(1 for row in rows if row.get("physician_majority") is None),
        "n_jury_ties": sum(
            1
            for row in rows
            if row.get("jury_majority") is None and row.get("soft_met") is not None
        ),
        "n_skipped_jury": sum(1 for row in rows if row.get("skipped")),
        "agreement": overall["agreement"],
        "always_yes_agreement": None if not compared else n_gold_true / len(compared),
        "mean_abs_error": overall["mean_abs_error"],
        "n_continuous": overall["n_continuous"],
        "f1_macro": f1["f1_macro"],
        "f1_true": f1["f1_true"],
        "f1_false": f1["f1_false"],
        "physician_physician_agreement": mean(pair_scores),
        "n_physician_pair_rows": len(pair_scores),
        "mean_soft_met": overall["mean_soft_met"],
        "mean_physician_rate": overall["mean_physician_rate"],
        "severity_gap": overall["severity_gap"],
        "json_failures": json_failure_rates(rows),
        "by_theme": _group_metrics(rows, "theme"),
        "by_category": _group_metrics(rows, "category"),
    }


def _pct(value: float | None) -> str:
    return "n/a" if value is None else f"{100 * value:.1f}%"


def _num(value: float | None, digits: int = 3) -> str:
    return "n/a" if value is None else f"{value:.{digits}f}"


def format_agreement_report(report: dict[str, Any]) -> str:
    lines = [
        f"n={report['n']} compared={report['n_compared']} "
        f"ties={report['n_ties']} jury_ties={report.get('n_jury_ties', 0)} "
        f"jury_skipped={report['n_skipped_jury']}",
        f"majority agreement (ties excluded): {_pct(report['agreement'])}",
        f"always-yes baseline on compared rows: {_pct(report.get('always_yes_agreement'))}",
        f"mean abs error |soft_met - physician_rate|: {_num(report['mean_abs_error'])}  "
        f"(n={report['n_continuous']})",
        f"F1 macro: {_num(report['f1_macro'])}  "
        f"(yes={_num(report['f1_true'])}, no={_num(report['f1_false'])})",
        f"physician-physician agreement: {_pct(report['physician_physician_agreement'])}  "
        f"(n_rows={report['n_physician_pair_rows']})",
        f"severity gap (jury - physicians): {_num(report['severity_gap'])}  "
        f"(negative = jury stricter)",
        "JSON parse failures by judge:",
    ]
    failures = report.get("json_failures") or {}
    if not failures:
        lines.append("  none")
    for judge_id, stats in failures.items():
        lines.append(
            f"  {judge_id} ({stats.get('model')}): "
            f"{stats['n_failed']}/{stats['n']} failed  ({_pct(stats['fail_rate'])})"
            f"  partial={stats.get('n_partial', 0)}"
            f"  length={stats.get('n_length_truncated', 0)}"
            f"  empty_response={stats.get('n_empty_response', 0)}"
        )
    lines.append("by category:")
    for name, stats in (report.get("by_category") or {}).items():
        lines.append(
            f"  {name}: agree={_pct(stats['agreement'])}  "
            f"mae={_num(stats['mean_abs_error'])}  "
            f"soft={_num(stats['mean_soft_met'])}  "
            f"phys={_num(stats['mean_physician_rate'])}  "
            f"gap={_num(stats['severity_gap'])}  "
            f"(n={stats['n']}, compared={stats['n_compared']})"
        )
    return "\n".join(lines)
