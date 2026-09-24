from typing import Annotated, Literal, NotRequired, TypedDict

import operator


class GraphState(TypedDict):
    messages: list[dict[str, str]]
    rubrics: list[dict]
    response: NotRequired[str]
    skip_generation: NotRequired[bool]
    judge_outputs: Annotated[list[dict], operator.add]
    scores: NotRequired[dict[str, float | None]]
    fused_score: NotRequired[float | None]
    fused: NotRequired[dict]
    judge_mode: NotRequired[Literal["grid", "per_criterion"]]
