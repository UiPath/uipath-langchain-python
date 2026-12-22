"""One exchange of a chat: the user's latest message and every answer to it."""

from collections.abc import Sequence
from typing import Any

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage

from ..._utils._attachments import render_attachments_block
from .guardrail_payloads import _joined, _Part, _read


def exchange_start(
    messages: Sequence[BaseMessage], initial_message_count: int | None
) -> int:
    """Where the exchange's reply starts: after the run's initial messages.

    Without a count, after the last user message.
    """
    if initial_message_count is not None:
        return initial_message_count
    for index in range(len(messages) - 1, -1, -1):
        if isinstance(messages[index], HumanMessage):
            return index + 1
    return len(messages)


def user_message(
    messages: Sequence[BaseMessage], start: int | None = None
) -> HumanMessage | None:
    """The user's message the exchange answers: the last one before ``start``."""
    for message in reversed(messages[:start]):
        if isinstance(message, HumanMessage):
            return message
    return None


def _typed_parts(message: HumanMessage) -> list[_Part]:
    """The text without the attachment references the runtime added. Those are told
    by their exact text, as a user can type the same tags."""
    files = user_files(message)
    references = render_attachments_block(files) if files else None
    return [
        part for part in _read([message]) if part.editable and part.text != references
    ]


def user_text(message: HumanMessage) -> str:
    return _joined(_typed_parts(message))


def user_files(message: HumanMessage) -> list[dict[str, Any]]:
    attachments = message.additional_kwargs.get("attachments")
    return list(attachments) if isinstance(attachments, list) else []


def reply(messages: Sequence[BaseMessage], start: int) -> list[AIMessage]:
    """The model's answers in the exchange, in order."""
    return [message for message in messages[start:] if isinstance(message, AIMessage)]


def reply_text(messages: Sequence[BaseMessage], start: int) -> str:
    return _joined(_read(reply(messages, start)))
