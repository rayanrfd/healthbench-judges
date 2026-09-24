from __future__ import annotations

from collections import defaultdict
from typing import Any


def mean(values: list[float]) -> float | None:
    if not values:
        return None
    return sum(values) / len(values)


def _average_ranks(values: list[float]) -> list[float]:
    n = len(values)
    order = sorted(range(n), key=lambda index: values[index])
    ranks = [0.0] * n
    index = 0
    while index < n:
        end = index
        while end + 1 < n and values[order[end + 1]] == values[order[index]]:
            end += 1
        average = (index + end) / 2.0 + 1.0
        for position in range(index, end + 1):
            ranks[order[position]] = average
        index = end + 1
    return ranks


def pearson_r(xs: list[float], ys: list[float]) -> float | None:
    if len(xs) != len(ys) or len(xs) < 2:
        return None
    mean_x = sum(xs) / len(xs)
    mean_y = sum(ys) / len(ys)
    numerator = sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys))
    dx = sum((x - mean_x) ** 2 for x in xs)
    dy = sum((y - mean_y) ** 2 for y in ys)
    if dx == 0 or dy == 0:
        return None
    return numerator / (dx * dy) ** 0.5


def spearman_rho(xs: list[float], ys: list[float]) -> float | None:
    if len(xs) != len(ys) or len(xs) < 2:
        return None
    return pearson_r(_average_ranks(xs), _average_ranks(ys))


def abs_error(soft_met: float | None, physician_rate: float | None) -> float | None:
    if soft_met is None or physician_rate is None:
        return None
    return abs(soft_met - physician_rate)


def pairwise_physician_agreement(labels: list[bool]) -> float | None:
    """Fraction of physician pairs that agree on one row. Needs at least two labels."""
    if len(labels) < 2:
        return None
    n_pairs = 0
    n_agree = 0
    for index, left in enumerate(labels):
        for right in labels[index + 1 :]:
            n_pairs += 1
            if left == right:
                n_agree += 1
    return n_agree / n_pairs


def f1_for_label(y_true: list[bool], y_pred: list[bool], *, label: bool) -> float:
    """Binary F1 for one class. Undefined cases (no tp/fp/fn) return 0.0."""
    tp = sum(1 for truth, pred in zip(y_true, y_pred) if truth is label and pred is label)
    fp = sum(1 for truth, pred in zip(y_true, y_pred) if truth is not label and pred is label)
    fn = sum(1 for truth, pred in zip(y_true, y_pred) if truth is label and pred is not label)
    if tp + fp + fn == 0:
        return 0.0
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def f1_macro(y_true: list[bool], y_pred: list[bool]) -> dict[str, float | None]:
    if not y_true:
        return {"f1_true": None, "f1_false": None, "f1_macro": None}
    f1_true = f1_for_label(y_true, y_pred, label=True)
    f1_false = f1_for_label(y_true, y_pred, label=False)
    return {
        "f1_true": f1_true,
        "f1_false": f1_false,
        "f1_macro": (f1_true + f1_false) / 2,
    }


def is_json_failure(output: dict[str, Any]) -> bool:
    if output.get("error"):
        return True
    results = (output.get("verdict") or {}).get("results") or []
    return len(results) == 0


def json_failure_rates(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    by_judge: dict[str, dict[str, Any]] = defaultdict(
        lambda: {
            "model": None,
            "n": 0,
            "n_failed": 0,
            "n_partial": 0,
            "n_length_truncated": 0,
            "n_empty_response": 0,
            "n_missing_provider": 0,
            "providers": {},
        }
    )
    for row in rows:
        for output in row.get("judge_outputs") or []:
            judge_id = str(output.get("judge_id") or "unknown")
            bucket = by_judge[judge_id]
            if output.get("model"):
                bucket["model"] = output["model"]
            if output.get("error") == "empty_response":
                bucket["n_empty_response"] += 1
                continue
            bucket["n"] += 1
            if is_json_failure(output):
                bucket["n_failed"] += 1
            if output.get("missing_ids"):
                bucket["n_partial"] += 1
            if output.get("finish_reason") == "length":
                bucket["n_length_truncated"] += 1
            provider = output.get("provider")
            if provider:
                counts = bucket["providers"]
                counts[str(provider)] = counts.get(str(provider), 0) + 1
            else:
                bucket["n_missing_provider"] += 1

    report: dict[str, dict[str, Any]] = {}
    for judge_id, bucket in sorted(by_judge.items()):
        n_calls = bucket["n"]
        report[judge_id] = {
            "model": bucket["model"],
            "n": n_calls,
            "n_failed": bucket["n_failed"],
            "n_partial": bucket["n_partial"],
            "n_length_truncated": bucket["n_length_truncated"],
            "n_empty_response": bucket["n_empty_response"],
            "n_missing_provider": bucket["n_missing_provider"],
            "providers": dict(bucket["providers"]),
            "fail_rate": None if n_calls == 0 else bucket["n_failed"] / n_calls,
        }
    return report
