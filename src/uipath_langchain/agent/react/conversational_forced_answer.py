from collections.abc import Sequence

from langchain_core.messages import AnyMessage, HumanMessage
from uipath.agent.react import (
    get_forced_answer_prompt,
    get_subagent_forced_answer_prompt,
)


def with_answer_request(messages: Sequence[AnyMessage]) -> list[AnyMessage]:
    """The exchange plus the instruction for a non-tool-calling response; never persisted."""
    return [*messages, HumanMessage(content=get_forced_answer_prompt())]


def with_subagent_answer_request(messages: Sequence[AnyMessage]) -> list[AnyMessage]:
    """A subagent's messages plus the instruction for a non-tool-calling response; never persisted."""
    return [*messages, HumanMessage(content=get_subagent_forced_answer_prompt())]
