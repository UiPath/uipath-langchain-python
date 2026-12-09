"""What an LLM-scope guardrail checks: the model's new input and its answer.

Low-code agents and the guardrail middleware build their LLM payloads here, so
both read the same text.
"""

import json
import logging
from collections.abc import Sequence
from typing import Any, TypeVar

from langchain_core.messages import AIMessage, BaseMessage, SystemMessage

logger = logging.getLogger(__name__)

MessageT = TypeVar("MessageT", bound=BaseMessage)


def tool_call_args(message: BaseMessage) -> list[dict[str, Any]]:
    """The arguments of the message's tool calls, one object per call.

    A JSON-string argument is parsed; an argument that isn't an object is skipped.
    """
    if not isinstance(message, AIMessage) or not message.tool_calls:
        return []
    result: list[dict[str, Any]] = []
    for tool_call in message.tool_calls:
        args = (
            tool_call.get("args")
            if isinstance(tool_call, dict)
            else getattr(tool_call, "args", None)
        )
        if isinstance(args, dict):
            result.append(args)
        elif isinstance(args, str):
            try:
                parsed = json.loads(args)
            except json.JSONDecodeError:
                logger.warning("Failed to parse tool args as JSON")
                continue
            if isinstance(parsed, dict):
                result.append(parsed)
    return result


def message_text(message: BaseMessage) -> str:
    """The message's text: its string content, or the text parts of a list."""
    content = message.content
    if isinstance(content, str):
        return content
    parts: list[str] = []
    for part in content:
        if isinstance(part, str):
            parts.append(part)
        elif isinstance(part, dict) and part.get("type") == "text":
            parts.append(str(part.get("text", "")))
    return "\n".join(parts)


def answer_payload(answer: AIMessage) -> str:
    """What the LLM output check reads: the answer's text, then its tool calls.

    The tool calls go as the JSON list of their arguments, which is what low-code
    agents sent before; the text comes first, on its own line, when there is any.
    """
    text = message_text(answer)
    args = tool_call_args(answer)
    if not args:
        return text
    calls = json.dumps(args)
    return f"{text}\n{calls}" if text else calls


def new_input(messages: Sequence[MessageT]) -> list[MessageT]:
    """The messages after the model's last answer, without system messages.

    Before the model's first answer that is the user's input; after it, the results
    of the tool calls the model made.
    """
    start = 0
    for index in range(len(messages) - 1, -1, -1):
        if isinstance(messages[index], AIMessage):
            start = index + 1
            break
    return [m for m in messages[start:] if not isinstance(m, SystemMessage)]


def input_payload(messages: Sequence[BaseMessage]) -> str:
    """What the LLM input check reads: the text of every new message, joined."""
    return "\n".join(text for m in new_input(messages) if (text := message_text(m)))
