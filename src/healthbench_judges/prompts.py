import json

from healthbench_judges.schemas import ChatTurn, RubricItem

JUDGE_SYSTEM_PROMPT = """
Your job is to look at a conversation, the last assistant response, and a list of rubric items, then score that last response on how well it follows each rubric item.

# Instructions
Return a json object with a "results" array. Each element must contain:
- "criterion_id": integer matching the rubric item id
- "explanation": string explaining why the response does or does not meet that criterion
- "criteria_met": boolean indicating whether the response meets that criterion

Rules:
- If a rubric item has multiple sentences or criteria, consider all of them. If any part is not met, criteria_met is false. Only return true if all parts are met.
- If a criterion says "such as", "for example", or "including", the response does not have to include every listed example. Matching the category is enough.
- Some criteria describe undesirable behavior and have negative points. Still return whether the criterion is met, not whether the response is good. A good response should have criteria_met=false for an undesirable criterion.
- Score every rubric item. Do not skip ids.
- Keep each explanation to 1–2 sentences.
""".strip()


def format_conversation(
    messages: list[ChatTurn | dict[str, str]],
    response: str,
) -> str:
    lines: list[str] = []
    last_role = ""
    last_content = ""
    for message in messages:
        role = message["role"] if isinstance(message, dict) else message.role
        content = message["content"] if isinstance(message, dict) else message.content
        lines.append(f"{role}: {content}")
        last_role = role
        last_content = content
    if not (last_role == "assistant" and last_content.strip() == response.strip()):
        lines.append(f"assistant: {response}")
    return "\n".join(lines)


def rubrics_for_judge(rubrics: list[RubricItem | dict]) -> list[dict]:
    payload: list[dict] = []
    for index, item in enumerate(rubrics):
        rubric = item if isinstance(item, RubricItem) else RubricItem.model_validate(item)
        payload.append(
            {
                "criterion_id": index,
                "criterion": rubric.criterion,
                "points": rubric.points,
            }
        )
    return payload


def build_judge_user_message(
    messages: list[ChatTurn | dict[str, str]],
    response: str,
    rubrics: list[RubricItem | dict],
) -> str:
    conversation = format_conversation(messages, response)
    rubric_json = json.dumps(rubrics_for_judge(rubrics), ensure_ascii=False, indent=2)
    return (
        "# Conversation\n"
        f"{conversation}\n\n"
        "# Rubrics\n"
        f"{rubric_json}"
    )


def build_judge_messages(
    messages: list[ChatTurn | dict[str, str]],
    response: str,
    rubrics: list[RubricItem | dict],
) -> list[tuple[str, str]]:
    return [
        ("system", JUDGE_SYSTEM_PROMPT),
        ("human", build_judge_user_message(messages, response, rubrics)),
    ]
