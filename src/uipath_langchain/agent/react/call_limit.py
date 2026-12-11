"""The last model call of a conversational turn, reserved for an answer.

Shared by both engines: the standard loop calls this from `LLMNode.__call__`,
the advanced one from its iteration-budget middleware.
"""

from collections.abc import Sequence

from langchain_core.messages import AnyMessage, HumanMessage
from uipath.agent.react import get_forced_answer_prompt


def is_forced_answer_turn(spent: int, limit: int) -> bool:
    """Whether this call is the turn's last, reserved for an answer.

    The window is the single point `limit - 1`, so the loop's existing
    `>= limit` check stays as the backstop. A half-open `>= limit - 1` would
    answer again on a reply that came back with a tool call anyway.
    """
    return spent == limit - 1


def with_answer_request(messages: Sequence[AnyMessage]) -> list[AnyMessage]:
    """The answer call's messages: the exchange plus a one-shot instruction.

    Never persisted -- both engines emit an exchange's messages as its response,
    so a stored instruction would show up as a user turn nobody sent.
    """
    return [*messages, HumanMessage(content=get_forced_answer_prompt())]
