"""The note that tells the model a reviewer changed a tool call's arguments."""

from typing import Any

from langchain.agents.middleware import ModelRequest
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from uipath_langchain.guardrails.middlewares._review_notes import (
    EDITED_CALLS_KEY,
    edited_fields,
    review_note,
    with_review_notes,
    without_review_notes,
)
from uipath_langchain.guardrails.middlewares._verdicts import _OUTPUT_ACTIONS_KEY

_NOTE = review_note(["content", "filePath"])


def _request(*messages: Any, record: dict[str, Any] | None = None) -> ModelRequest:
    state: dict[str, Any] = {"messages": list(messages)}
    if record is not None:
        state[_OUTPUT_ACTIONS_KEY] = {EDITED_CALLS_KEY: record}
    return ModelRequest(
        model=GenericFakeChatModel(messages=iter([])),
        messages=list(messages),
        state=state,  # type: ignore[arg-type]
    )


_EDITED = {"c1": {"tool": "Create_File", "fields": ["content", "filePath"]}}


def test_a_text_result_gets_the_note_after_a_blank_line() -> None:
    request = _request(ToolMessage('{"file": 1}', tool_call_id="c1"), record=_EDITED)

    (message,) = with_review_notes(request).messages

    assert message.content == f'{{"file": 1}}\n\n{_NOTE}'


def test_a_result_of_blocks_gets_a_text_block() -> None:
    blocks: list[str | dict[Any, Any]] = [{"type": "text", "text": "saved"}]
    request = _request(ToolMessage(blocks, tool_call_id="c1"), record=_EDITED)

    (message,) = with_review_notes(request).messages

    assert message.content == [*blocks, {"type": "text", "text": _NOTE}]


def test_a_noted_result_is_not_noted_twice() -> None:
    request = with_review_notes(
        _request(ToolMessage("saved", tool_call_id="c1"), record=_EDITED)
    )

    assert with_review_notes(request) is request


def test_other_messages_and_requests_without_a_record_are_left_alone() -> None:
    messages = [
        HumanMessage("hi"),
        AIMessage("", tool_calls=[{"name": "x", "args": {}, "id": "c2"}]),
        ToolMessage("other", tool_call_id="c2"),
    ]
    noted = _request(*messages, record=_EDITED)
    plain = _request(*messages)

    assert with_review_notes(noted) is noted
    assert with_review_notes(plain) is plain


def test_edited_fields_name_added_removed_and_changed_keys() -> None:
    assert edited_fields(
        {"fileName": "a", "content": None, "filePath": "/a"},
        {"fileName": "a", "content": "x", "filePath": None, "extra": 1},
    ) == ["content", "extra", "filePath"]
    assert edited_fields({"a": 1, "b": 2}, {"a": 1}) == ["b"]


def test_checks_read_the_results_without_their_notes() -> None:
    results = [
        ToolMessage("saved", tool_call_id="c1"),
        ToolMessage([{"type": "text", "text": "saved"}], tool_call_id="c2"),
        ToolMessage("", tool_call_id="c3"),
        ToolMessage("kept", tool_call_id="c4"),
    ]
    record = {key: _EDITED["c1"] for key in ("c1", "c2", "c3")}
    noted = with_review_notes(_request(*results, record=record))

    assert [m.content for m in without_review_notes(noted)] == [
        m.content for m in results
    ]
