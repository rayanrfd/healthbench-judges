from __future__ import annotations

from typing import Any

from healthbench_judges.metrics import mean


def votes_by_criterion(output: dict[str, Any]) -> dict[int, bool]:
    votes: dict[int, bool] = {}
    for item in (output.get("verdict") or {}).get("results") or []:
        criterion_id = int(item["criterion_id"])
        if criterion_id not in votes:
            votes[criterion_id] = bool(item["criteria_met"])
    return votes


def compare_judge_outputs(
    grid_outputs: list[dict[str, Any]],
    per_outputs: list[dict[str, Any]],
    *,
    item_id: int,
) -> dict[str, Any]:
    per_by_id = {output.get("judge_id"): output for output in per_outputs}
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
                disagreements.append(
                    {
                        "id": item_id,
                        "judge_id": judge_id,
                        "criterion_id": criterion_id,
                        "grid": grid_vote,
                        "per_criterion": per_vote,
                    }
                )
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


def summarize_mode_comparisons(rows: list[dict[str, Any]]) -> dict[str, Any]:
    score_gaps: list[float] = []
    all_disagreements: list[dict[str, Any]] = []
    n_agree = 0
    n_total = 0
    n_missing_grid = 0
    n_missing_per_criterion = 0
    by_judge_agree: dict[str, int] = {}
    by_judge_total: dict[str, int] = {}
    by_judge_missing_grid: dict[str, int] = {}
    by_judge_missing_per: dict[str, int] = {}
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
            score_gaps.append(abs(float(grid_score) - float(per_score)))

    return {
        "n_rows": len(rows),
        "criterion_agreement": None if n_total == 0 else n_agree / n_total,
        "n_criteria_compared": n_total,
        "n_missing_grid": n_missing_grid,
        "n_missing_per_criterion": n_missing_per_criterion,
        "mean_abs_fused_diff": mean(score_gaps),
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
    }
