from __future__ import annotations

from typing import Any

from healthbench_judges.metrics import mean, spearman_rho

POLARITIES = ("positive", "negative")


def votes_by_criterion(output: dict[str, Any]) -> dict[int, bool]:
    votes: dict[int, bool] = {}
    for item in (output.get("verdict") or {}).get("results") or []:
        criterion_id = int(item["criterion_id"])
        if criterion_id not in votes:
            votes[criterion_id] = bool(item["criteria_met"])
    return votes


def polarity_of_points(points: float) -> str | None:
    if points > 0:
        return "positive"
    if points < 0:
        return "negative"
    return None


def rubric_polarities(rubrics: list[dict[str, Any]]) -> dict[int, str]:
    polarities: dict[int, str] = {}
    for index, item in enumerate(rubrics):
        polarity = polarity_of_points(float(item.get("points") or 0))
        if polarity is not None:
            polarities[index] = polarity
    return polarities


def _ratio(numerator: int, denominator: int) -> float | None:
    if denominator == 0:
        return None
    return numerator / denominator


def _empty_pairwise() -> dict[str, dict[str, Any]]:
    return {
        polarity: {"n": 0, "n_agree": 0, "agreement": None} for polarity in POLARITIES
    }


def empty_inter_judge() -> dict[str, Any]:
    return {"pairwise_agreement": _empty_pairwise(), "by_judge": {}}


def compare_judge_outputs(
    grid_outputs: list[dict[str, Any]],
    per_outputs: list[dict[str, Any]],
    *,
    item_id: int,
    rubrics: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    per_by_id = {output.get("judge_id"): output for output in per_outputs}
    polarities = rubric_polarities(rubrics or [])
    n_agree = 0
    n_total = 0
    n_missing_grid = 0
    n_missing_per_criterion = 0
    disagreements: list[dict[str, Any]] = []
    per_judge: dict[str, dict[str, Any]] = {}

    for grid_output in grid_outputs:
        judge_id = str(grid_output.get("judge_id"))
        per_output = per_by_id.get(judge_id)
        grid_votes = votes_by_criterion(grid_output)
        per_votes = votes_by_criterion(per_output or {})
        ids = sorted(set(grid_votes) | set(per_votes))
        judge_agree = 0
        judge_total = 0
        judge_missing_grid = 0
        judge_missing_per = 0
        for criterion_id in ids:
            grid_vote = grid_votes.get(criterion_id)
            per_vote = per_votes.get(criterion_id)
            if grid_vote is None:
                judge_missing_grid += 1
                n_missing_grid += 1
            if per_vote is None:
                judge_missing_per += 1
                n_missing_per_criterion += 1
            if grid_vote is None or per_vote is None:
                continue
            n_total += 1
            judge_total += 1
            if grid_vote is per_vote:
                n_agree += 1
                judge_agree += 1
            else:
                disagreement: dict[str, Any] = {
                    "id": item_id,
                    "judge_id": judge_id,
                    "criterion_id": criterion_id,
                    "grid": grid_vote,
                    "per_criterion": per_vote,
                }
                polarity = polarities.get(criterion_id)
                if polarity is not None:
                    disagreement["polarity"] = polarity
                disagreements.append(disagreement)
        per_judge[judge_id] = {
            "n": judge_total,
            "n_agree": judge_agree,
            "agreement": None if judge_total == 0 else judge_agree / judge_total,
            "n_missing_grid": judge_missing_grid,
            "n_missing_per_criterion": judge_missing_per,
        }

    return {
        "n": n_total,
        "n_agree": n_agree,
        "agreement": None if n_total == 0 else n_agree / n_total,
        "n_missing_grid": n_missing_grid,
        "n_missing_per_criterion": n_missing_per_criterion,
        "disagreements": disagreements,
        "by_judge": per_judge,
    }


def _finalize_judge_polarity(block: dict[str, Any]) -> dict[str, Any]:
    n_vs = 0
    n_dis = 0
    vs_out: dict[str, dict[str, Any]] = {}
    for other, stats in sorted((block.get("vs") or {}).items()):
        n = int(stats.get("n") or 0)
        n_disagree = int(stats.get("n_disagree") or 0)
        vs_out[other] = {
            "n": n,
            "n_disagree": n_disagree,
            "disagree_rate": _ratio(n_disagree, n),
        }
        n_vs += n
        n_dis += n_disagree
    unanimous = block.get("vs_unanimous_others") or {"n": 0, "n_disagree": 0}
    uni_n = int(unanimous.get("n") or 0)
    uni_dis = int(unanimous.get("n_disagree") or 0)
    return {
        "n_vs_others": n_vs,
        "n_disagree_vs_others": n_dis,
        "disagree_rate_vs_others": _ratio(n_dis, n_vs),
        "vs": vs_out,
        "vs_unanimous_others": {
            "n": uni_n,
            "n_disagree": uni_dis,
            "disagree_rate": _ratio(uni_dis, uni_n),
        },
    }


def inter_judge_stats(
    outputs: list[dict[str, Any]],
    rubrics: list[dict[str, Any]],
) -> dict[str, Any]:
    polarities = rubric_polarities(rubrics)
    judges = [output for output in outputs if output.get("judge_id")]
    votes = {str(output["judge_id"]): votes_by_criterion(output) for output in judges}
    models = {str(output["judge_id"]): output.get("model") for output in judges}
    judge_ids = sorted(votes)
    pairwise = {polarity: {"n": 0, "n_agree": 0} for polarity in POLARITIES}
    by_judge: dict[str, dict[str, Any]] = {
        judge_id: {
            "model": models.get(judge_id),
            **{
                polarity: {
                    "vs": {},
                    "vs_unanimous_others": {"n": 0, "n_disagree": 0},
                }
                for polarity in POLARITIES
            },
        }
        for judge_id in judge_ids
    }

    criterion_ids = sorted(polarities)
    for criterion_id in criterion_ids:
        polarity = polarities[criterion_id]
        present = {
            judge_id: votes[judge_id][criterion_id]
            for judge_id in judge_ids
            if criterion_id in votes[judge_id]
        }
        ids = sorted(present)
        for left_index, left in enumerate(ids):
            for right in ids[left_index + 1 :]:
                pairwise[polarity]["n"] += 1
                agree = present[left] is present[right]
                if agree:
                    pairwise[polarity]["n_agree"] += 1
                for first, second in ((left, right), (right, left)):
                    vs = by_judge[first][polarity]["vs"].setdefault(
                        second, {"n": 0, "n_disagree": 0}
                    )
                    vs["n"] += 1
                    if not agree:
                        vs["n_disagree"] += 1
        for judge_id in judge_ids:
            others = [
                present[other]
                for other in judge_ids
                if other != judge_id and other in present
            ]
            if len(others) < 2 or judge_id not in present:
                continue
            if others.count(others[0]) != len(others):
                continue
            bucket = by_judge[judge_id][polarity]["vs_unanimous_others"]
            bucket["n"] += 1
            if present[judge_id] is not others[0]:
                bucket["n_disagree"] += 1

    return {
        "pairwise_agreement": {
            polarity: {
                "n": pairwise[polarity]["n"],
                "n_agree": pairwise[polarity]["n_agree"],
                "agreement": _ratio(
                    pairwise[polarity]["n_agree"], pairwise[polarity]["n"]
                ),
            }
            for polarity in POLARITIES
        },
        "by_judge": {
            judge_id: {
                "model": by_judge[judge_id]["model"],
                "positive": _finalize_judge_polarity(by_judge[judge_id]["positive"]),
                "negative": _finalize_judge_polarity(by_judge[judge_id]["negative"]),
            }
            for judge_id in judge_ids
        },
    }


def aggregate_inter_judge(blocks: list[dict[str, Any]]) -> dict[str, Any]:
    pairwise = {polarity: {"n": 0, "n_agree": 0} for polarity in POLARITIES}
    models: dict[str, Any] = {}
    vs_counts: dict[tuple[str, str, str], dict[str, int]] = {}
    uni_counts: dict[tuple[str, str], dict[str, int]] = {}
    judge_ids: set[str] = set()

    for block in blocks:
        pa = block.get("pairwise_agreement") or {}
        for polarity in POLARITIES:
            stats = pa.get(polarity) or {}
            pairwise[polarity]["n"] += int(stats.get("n") or 0)
            pairwise[polarity]["n_agree"] += int(stats.get("n_agree") or 0)
        for judge_id, judge_block in (block.get("by_judge") or {}).items():
            judge_ids.add(judge_id)
            models[judge_id] = judge_block.get("model") or models.get(judge_id)
            for polarity in POLARITIES:
                polarity_block = judge_block.get(polarity) or {}
                for other, vs in (polarity_block.get("vs") or {}).items():
                    key = (judge_id, polarity, other)
                    bucket = vs_counts.setdefault(key, {"n": 0, "n_disagree": 0})
                    bucket["n"] += int(vs.get("n") or 0)
                    bucket["n_disagree"] += int(vs.get("n_disagree") or 0)
                uni = polarity_block.get("vs_unanimous_others") or {}
                uni_key = (judge_id, polarity)
                uni_bucket = uni_counts.setdefault(uni_key, {"n": 0, "n_disagree": 0})
                uni_bucket["n"] += int(uni.get("n") or 0)
                uni_bucket["n_disagree"] += int(uni.get("n_disagree") or 0)

    by_judge: dict[str, dict[str, Any]] = {}
    for judge_id in sorted(judge_ids):
        raw: dict[str, Any] = {
            polarity: {"vs": {}, "vs_unanimous_others": {"n": 0, "n_disagree": 0}}
            for polarity in POLARITIES
        }
        for (left, polarity, other), counts in vs_counts.items():
            if left != judge_id:
                continue
            raw[polarity]["vs"][other] = counts
        for (left, polarity), counts in uni_counts.items():
            if left != judge_id:
                continue
            raw[polarity]["vs_unanimous_others"] = counts
        by_judge[judge_id] = {
            "model": models.get(judge_id),
            "positive": _finalize_judge_polarity(raw["positive"]),
            "negative": _finalize_judge_polarity(raw["negative"]),
        }

    return {
        "pairwise_agreement": {
            polarity: {
                "n": pairwise[polarity]["n"],
                "n_agree": pairwise[polarity]["n_agree"],
                "agreement": _ratio(
                    pairwise[polarity]["n_agree"], pairwise[polarity]["n"]
                ),
            }
            for polarity in POLARITIES
        },
        "by_judge": by_judge,
    }


def summarize_mode_comparisons(rows: list[dict[str, Any]]) -> dict[str, Any]:
    score_gaps: list[float] = []
    grid_scores: list[float] = []
    per_scores: list[float] = []
    all_disagreements: list[dict[str, Any]] = []
    n_agree = 0
    n_total = 0
    n_missing_grid = 0
    n_missing_per_criterion = 0
    by_judge_agree: dict[str, int] = {}
    by_judge_total: dict[str, int] = {}
    by_judge_missing_grid: dict[str, int] = {}
    by_judge_missing_per: dict[str, int] = {}
    grid_blocks: list[dict[str, Any]] = []
    per_blocks: list[dict[str, Any]] = []
    for row in rows:
        comparison = row.get("comparison") or {}
        n_agree += int(comparison.get("n_agree") or 0)
        n_total += int(comparison.get("n") or 0)
        n_missing_grid += int(comparison.get("n_missing_grid") or 0)
        n_missing_per_criterion += int(comparison.get("n_missing_per_criterion") or 0)
        all_disagreements.extend(comparison.get("disagreements") or [])
        for judge_id, stats in (comparison.get("by_judge") or {}).items():
            by_judge_agree[judge_id] = by_judge_agree.get(judge_id, 0) + int(
                stats.get("n_agree") or 0
            )
            by_judge_total[judge_id] = by_judge_total.get(judge_id, 0) + int(
                stats.get("n") or 0
            )
            by_judge_missing_grid[judge_id] = by_judge_missing_grid.get(judge_id, 0) + int(
                stats.get("n_missing_grid") or 0
            )
            by_judge_missing_per[judge_id] = by_judge_missing_per.get(judge_id, 0) + int(
                stats.get("n_missing_per_criterion") or 0
            )
        grid_score = (row.get("grid") or {}).get("fused_score")
        per_score = (row.get("per_criterion") or {}).get("fused_score")
        if grid_score is not None and per_score is not None:
            grid_value = float(grid_score)
            per_value = float(per_score)
            score_gaps.append(abs(grid_value - per_value))
            grid_scores.append(grid_value)
            per_scores.append(per_value)
        inter_judge = row.get("inter_judge") or {}
        if inter_judge.get("grid"):
            grid_blocks.append(inter_judge["grid"])
        if inter_judge.get("per_criterion"):
            per_blocks.append(inter_judge["per_criterion"])

    return {
        "n_rows": len(rows),
        "criterion_agreement": None if n_total == 0 else n_agree / n_total,
        "n_criteria_compared": n_total,
        "n_missing_grid": n_missing_grid,
        "n_missing_per_criterion": n_missing_per_criterion,
        "mean_abs_fused_diff": mean(score_gaps),
        "spearman_fused": spearman_rho(grid_scores, per_scores),
        "n_score_pairs": len(score_gaps),
        "n_disagreements": len(all_disagreements),
        "disagreements": all_disagreements,
        "by_judge": {
            judge_id: {
                "n": by_judge_total[judge_id],
                "n_agree": by_judge_agree[judge_id],
                "agreement": None
                if by_judge_total[judge_id] == 0
                else by_judge_agree[judge_id] / by_judge_total[judge_id],
                "n_missing_grid": by_judge_missing_grid.get(judge_id, 0),
                "n_missing_per_criterion": by_judge_missing_per.get(judge_id, 0),
            }
            for judge_id in sorted(by_judge_total)
        },
        "inter_judge": {
            "grid": aggregate_inter_judge(grid_blocks),
            "per_criterion": aggregate_inter_judge(per_blocks),
        },
    }
