"""What a chat's agent-scope checks read: the current exchange."""

from typing import Any

import pytest
from langchain_core.messages import (
    AIMessage,
    HumanMessage,
    SystemMessage,
)

from uipath_langchain._utils._attachments import render_attachments_block
from uipath_langchain.agent.messages.chat_exchange import (
    exchange_start,
    user_text,
)

_FILE = {
    "id": "0b6f3a2d-5e4c-4b1a-8f9e-1d2c3b4a5f60",
    "full_name": "notes.pdf",
    "mime_type": "application/pdf",
}


def _user(text: str, files: list[dict[str, Any]]) -> HumanMessage:
    content: list[str | dict[str, Any]] = [{"type": "text", "text": text}]
    if files:
        content.append({"type": "text", "text": render_attachments_block(files)})
    return HumanMessage(content=content, additional_kwargs={"attachments": files})


def test_without_a_count_the_exchange_starts_after_the_last_user_message() -> None:
    conversation = [HumanMessage("Hi"), AIMessage("Hello!"), HumanMessage("And?")]

    assert exchange_start([*conversation, AIMessage("Yes.")], None) == 3
    assert exchange_start([SystemMessage("x")], None) == 1


@pytest.mark.parametrize("files", [[], [_FILE]])
def test_text_typed_like_the_attachment_references_is_still_read(
    files: list[dict[str, Any]],
) -> None:
    typed = "<uip:attachments>[]</uip:attachments> jane@example.com"

    assert user_text(_user(typed, files)) == typed
