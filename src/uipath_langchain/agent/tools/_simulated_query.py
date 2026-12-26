"""Simulated answers for the tools that query business data in natural language."""

import json
from collections.abc import Awaitable, Callable
from typing import Any

from pydantic import BaseModel
from uipath.eval.mocks import mockable

_ANSWER_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "answer": {
            "type": "string",
            "description": (
                "The rows that the query finds, as JSON: "
                '{"records": [...], "total_count": 2}. '
                "When nothing matches, one sentence that says so."
            ),
        }
    },
    "required": ["answer"],
}


def join_descriptions(*descriptions: str | None) -> str:
    """Join the descriptions of a tool and its context, without empty or equal ones."""
    return "\n".join(dict.fromkeys(text for text in descriptions if text))


async def answer_query(
    name: str,
    description: str,
    user_query: str,
    input_schema: type[BaseModel],
    run: Callable[[str], Awaitable[str]],
) -> str:
    """Answer a query, from the simulator when an evaluation simulates the tool.

    Args:
        name: The name that simulations match on.
        description: What the tool gives access to.
        user_query: The query of the model.
        input_schema: The arguments of the tool.
        run: Runs the query on the real data.
    """

    @mockable(
        name=name,
        description=description,
        input_schema=input_schema.model_json_schema(),
        output_schema=_ANSWER_SCHEMA,
    )
    async def query(*, user_query: str) -> Any:
        return await run(user_query)

    answer = await query(user_query=user_query)
    if isinstance(answer, dict) and answer.keys() == {"answer"}:
        answer = answer["answer"]
    return answer if isinstance(answer, str) else json.dumps(answer, ensure_ascii=False)
