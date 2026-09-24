from langgraph.graph import END, START, StateGraph
from langgraph.types import RetryPolicy

from healthbench_judges.config import Settings, get_settings
from healthbench_judges.graph.nodes import (
    aggregate_node,
    attach_judge_nodes,
    fuse_node,
    generate_node,
)
from healthbench_judges.graph.state import GraphState

LLM_RETRY = RetryPolicy(max_attempts=3, initial_interval=1.0)


def build_graph(settings: Settings | None = None):
    settings = settings or get_settings()
    judge_nodes = attach_judge_nodes(settings)

    builder = StateGraph(GraphState)
    builder.add_node("generate", generate_node, retry_policy=LLM_RETRY)
    builder.add_node("aggregate", aggregate_node)
    builder.add_node("fuse", fuse_node)

    for node_name, node_fn in judge_nodes:
        builder.add_node(node_name, node_fn)

    builder.add_edge(START, "generate")
    for node_name, _ in judge_nodes:
        builder.add_edge("generate", node_name)
        builder.add_edge(node_name, "aggregate")
    builder.add_edge("aggregate", "fuse")
    builder.add_edge("fuse", END)

    return builder.compile()


def make_graph_input(
    messages: list[dict[str, str]],
    rubrics: list[dict],
    *,
    response: str | None = None,
    judge_mode: str | None = None,
) -> dict:
    payload: dict = {
        "messages": messages,
        "rubrics": rubrics,
        "judge_outputs": [],
    }
    if response is not None:
        payload["response"] = response
        payload["skip_generation"] = True
    if judge_mode is not None:
        payload["judge_mode"] = judge_mode
    return payload
