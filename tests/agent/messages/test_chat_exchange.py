"""What a chat's agent-scope checks read: the current exchange."""

from typing import Any

import pytest
from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)

from uipath_langchain._utils._attachments import render_attachments_block
from uipath_langchain.agent.messages.chat_exchange import (
    exchange_start,
    reply,
    reply_text,
    user_files,
    user_message,
    user_text,
)

_FILE = {
    "id": "0b6f3a2d-5e4c-4b1a-8f9e-1d2c3b4a5f60",
    "full_name": "notes.pdf",
    "mime_type": "application/pdf",
}


def _user(text: str, files: list[dict[str, Any]] | None = None, **kwargs: Any):
    content: list[str | dict[str, Any]] = [{"type": "text", "text": text}]
    if files:
        content.append({"type": "text", "text": render_attachments_block(files)})
    return HumanMessage(
        content=content, additional_kwargs={"attachments": files or []}, **kwargs
    )


def _conversation() -> list[BaseMessage]:
    return [
        SystemMessage("You help."),
        _user("Hi", id="u1"),
        AIMessage("Hello!", id="a1"),
        _user("Summarize my notes", [_FILE], id="u2"),
        AIMessage(
            "Reading them.",
            id="a2",
            tool_calls=[{"name": "read", "args": {"file": _FILE}, "id": "c1"}],
        ),
        ToolMessage("They say hi.", tool_call_id="c1", id="t1"),
        AIMessage("Your notes say hi.", id="a3"),
    ]


def test_the_exchange_starts_at_the_runs_initial_message_count() -> None:
    assert exchange_start(_conversation(), 4) == 4


def test_without_a_count_the_exchange_starts_after_the_last_user_message() -> None:
    assert exchange_start(_conversation(), None) == 4
    assert exchange_start([SystemMessage("x")], None) == 1


def test_the_user_message_is_the_last_one_before_the_exchange() -> None:
    message = user_message(_conversation(), 4)

    assert message is not None and message.id == "u2"


def test_the_user_text_leaves_out_the_attachment_references() -> None:
    message = _user("Summarize my notes", [_FILE])

    assert user_text(message) == "Summarize my notes"


@pytest.mark.parametrize("files", [[], [_FILE]])
def test_text_typed_like_the_attachment_references_is_still_read(
    files: list[dict[str, Any]],
) -> None:
    typed = "<uip:attachments>[]</uip:attachments> jane@example.com"

    assert user_text(_user(typed, files)) == typed


def test_the_user_files_are_only_the_current_messages() -> None:
    messages = _conversation()
    current = user_message(messages, 4)
    earlier = user_message(messages, 2)

    assert current is not None and earlier is not None
    assert user_files(current) == [_FILE]
    assert user_files(earlier) == []


def test_the_reply_is_every_answer_in_the_exchange() -> None:
    messages = _conversation()

    assert [answer.id for answer in reply(messages, 4)] == ["a2", "a3"]
    assert reply_text(messages, 4) == "Reading them.\nYour notes say hi."
