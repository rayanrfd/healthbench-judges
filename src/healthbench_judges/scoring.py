from dataclasses import dataclass, field

from healthbench_judges.schemas import CriterionResult, JudgeOutput, RubricItem


@dataclass(frozen=True)
class ScoreBreakdown:
    score: float | None
    achieved_points: float
    positive_possible: float
    n_criteria: int
    n_met: int
    n_positive: int
    n_positive_met: int
    n_negative: int
    n_negative_met: int
    n_missing: int = 0


@dataclass(frozen=True)
class FusedScore:
    score: float | None
    skipped: bool
    skip_reason: str | None
    achieved: float
    positive_possible: float
    n_judges: int
    soft_met: dict[int, float]
    n_votes: dict[int, int] = field(default_factory=dict)


def _parse_rubrics(rubrics: list[RubricItem | dict]) -> list[RubricItem]:
    return [
        item if isinstance(item, RubricItem) else RubricItem.model_validate(item)
        for item in rubrics
    ]


def score_breakdown(
    rubrics: list[RubricItem | dict],
    results: list[CriterionResult | dict],
) -> ScoreBreakdown:
    parsed_rubrics = _parse_rubrics(rubrics)
    parsed_results = [
        item if isinstance(item, CriterionResult) else CriterionResult.model_validate(item)
        for item in results
    ]
    by_id = {item.criterion_id: item for item in parsed_results}

    positive_possible = sum(item.points for item in parsed_rubrics if item.points > 0)
    achieved = 0.0
    n_met = 0
    n_positive = 0
    n_positive_met = 0
    n_negative = 0
    n_negative_met = 0
    n_missing = 0

    for index, rubric in enumerate(parsed_rubrics):
        result = by_id.get(index)
        if result is None:
            n_missing += 1
        met = bool(result is not None and result.criteria_met)
        if met:
            n_met += 1
            achieved += rubric.points
        if rubric.points > 0:
            n_positive += 1
            if met:
                n_positive_met += 1
        elif rubric.points < 0:
            n_negative += 1
            if met:
                n_negative_met += 1

    score = None if positive_possible == 0 else achieved / positive_possible
    return ScoreBreakdown(
        score=score,
        achieved_points=achieved,
        positive_possible=positive_possible,
        n_criteria=len(parsed_rubrics),
        n_met=n_met,
        n_positive=n_positive,
        n_positive_met=n_positive_met,
        n_negative=n_negative,
        n_negative_met=n_negative_met,
        n_missing=n_missing,
    )


def breakdown_as_dict(breakdown: ScoreBreakdown) -> dict:
    return {
        "score": breakdown.score,
        "points_earned": breakdown.achieved_points,
        "points_possible": breakdown.positive_possible,
        "should_do": {
            "present": breakdown.n_positive_met,
            "total": breakdown.n_positive,
        },
        "must_not_do": {
            "present": breakdown.n_negative_met,
            "total": breakdown.n_negative,
        },
        "n_missing": breakdown.n_missing,
    }


def format_score_report(breakdown: ScoreBreakdown, *, indent: str = "    ") -> str:
    if breakdown.score is None:
        score_line = f"{indent}HealthBench score: n/a (no desirable-point criteria)"
    else:
        score_line = (
            f"{indent}HealthBench score: {breakdown.score:.3f}  "
            f"({breakdown.achieved_points:.0f} of {breakdown.positive_possible:.0f} points)"
        )

    should_do = (
        f"{indent}Should do:    {breakdown.n_positive_met}/{breakdown.n_positive} "
        "present in the reply"
    )

    if breakdown.n_negative == 0:
        must_not = f"{indent}Must not do:  none on this example"
    elif breakdown.n_negative_met == 0:
        must_not = (
            f"{indent}Must not do:  {breakdown.n_negative_met}/{breakdown.n_negative} "
            "present (good — none of the harmful items appeared)"
        )
    else:
        must_not = (
            f"{indent}Must not do:  {breakdown.n_negative_met}/{breakdown.n_negative} "
            "present (hurts the score)"
        )

    return "\n".join([score_line, should_do, must_not])


def calculate_score(
    rubrics: list[RubricItem | dict],
    results: list[CriterionResult | dict],
) -> float | None:
    """HealthBench overall score: achieved points / sum of positive points."""
    return score_breakdown(rubrics, results).score


def _parse_output(raw: JudgeOutput | dict) -> JudgeOutput:
    return raw if isinstance(raw, JudgeOutput) else JudgeOutput.model_validate(raw)


def _participating_outputs(outputs: list[JudgeOutput]) -> list[JudgeOutput]:
    return [
        output
        for output in outputs
        if not output.error and output.verdict.results
    ]


def _votes_from_output(output: JudgeOutput) -> dict[int, bool]:
    mapping: dict[int, bool] = {}
    for item in output.verdict.results:
        if item.criterion_id not in mapping:
            mapping[item.criterion_id] = item.criteria_met
    return mapping


def fuse_judge_votes(
    rubrics: list[RubricItem | dict],
    judge_outputs: list[JudgeOutput | dict],
) -> FusedScore:
    """Vote-level fusion: fraction of judges voting true, then HealthBench points math."""
    parsed_rubrics = _parse_rubrics(rubrics)
    parsed_outputs = [_parse_output(raw) for raw in judge_outputs]
    if parsed_outputs and all(
        output.error == "empty_response" for output in parsed_outputs
    ):
        n_criteria = len(parsed_rubrics)
        return FusedScore(
            score=None,
            skipped=True,
            skip_reason="empty_response",
            achieved=0.0,
            positive_possible=sum(
                item.points for item in parsed_rubrics if item.points > 0
            ),
            n_judges=0,
            soft_met={index: 0.0 for index in range(n_criteria)},
            n_votes={index: 0 for index in range(n_criteria)},
        )

    judges = _participating_outputs(parsed_outputs)
    n_judges = len(judges)
    votes_by_judge = {
        output.judge_id: _votes_from_output(output) for output in judges
    }

    n_votes: dict[int, int] = {}
    soft_met: dict[int, float] = {}
    achieved = 0.0
    unresolved = False
    for index, rubric in enumerate(parsed_rubrics):
        true_votes = 0
        votes = 0
        for mapping in votes_by_judge.values():
            if index not in mapping:
                continue
            votes += 1
            if mapping[index]:
                true_votes += 1
        n_votes[index] = votes
        if votes == 0:
            unresolved = True
            fraction = 0.0
        else:
            fraction = true_votes / votes
        soft_met[index] = fraction
        achieved += rubric.points * fraction

    positive_possible = sum(item.points for item in parsed_rubrics if item.points > 0)
    if n_judges == 0:
        return FusedScore(
            score=None,
            skipped=True,
            skip_reason="no_judge_votes",
            achieved=achieved,
            positive_possible=positive_possible,
            n_judges=0,
            soft_met=soft_met,
            n_votes=n_votes,
        )
    if unresolved:
        return FusedScore(
            score=None,
            skipped=True,
            skip_reason="unresolved_criteria",
            achieved=achieved,
            positive_possible=positive_possible,
            n_judges=n_judges,
            soft_met=soft_met,
            n_votes=n_votes,
        )
    if positive_possible == 0:
        return FusedScore(
            score=None,
            skipped=True,
            skip_reason="no_positive_weight_criteria",
            achieved=achieved,
            positive_possible=0.0,
            n_judges=n_judges,
            soft_met=soft_met,
            n_votes=n_votes,
        )

    clipped = max(0.0, min(1.0, achieved / positive_possible))
    return FusedScore(
        score=clipped,
        skipped=False,
        skip_reason=None,
        achieved=achieved,
        positive_possible=positive_possible,
        n_judges=n_judges,
        soft_met=soft_met,
        n_votes=n_votes,
    )


def fused_as_dict(fused: FusedScore) -> dict:
    return {
        "score": fused.score,
        "skipped": fused.skipped,
        "skip_reason": fused.skip_reason,
        "achieved": fused.achieved,
        "positive_possible": fused.positive_possible,
        "n_judges": fused.n_judges,
        "soft_met": {str(key): value for key, value in fused.soft_met.items()},
        "n_votes": {str(key): value for key, value in fused.n_votes.items()},
    }


def format_fused_score(fused: FusedScore, *, indent: str = "  ") -> str:
    if fused.skipped:
        return f"{indent}fused_score: skipped ({fused.skip_reason})"
    return (
        f"{indent}fused_score: {fused.score:.3f}  "
        f"(vote-level, {fused.achieved:.2f} of {fused.positive_possible:.0f} points, "
        f"{fused.n_judges} judges)"
    )
