from healthbench_judges.schemas import CriterionResult, JudgeVerdict


def validate_coverage(
    verdict: JudgeVerdict,
    n_criteria: int,
) -> tuple[JudgeVerdict, list[int], list[int], list[int]]:
    """Keep the first in-range result per criterion id; record gaps and extras."""
    seen: dict[int, CriterionResult] = {}
    duplicate_ids: list[int] = []
    out_of_range_ids: list[int] = []

    for item in verdict.results:
        criterion_id = item.criterion_id
        if criterion_id < 0 or criterion_id >= n_criteria:
            out_of_range_ids.append(criterion_id)
            continue
        if criterion_id in seen:
            duplicate_ids.append(criterion_id)
            continue
        seen[criterion_id] = item

    missing_ids = sorted(set(range(n_criteria)) - set(seen))
    clean = JudgeVerdict(results=[seen[index] for index in sorted(seen)])
    return (
        clean,
        missing_ids,
        sorted(set(duplicate_ids)),
        sorted(set(out_of_range_ids)),
    )
