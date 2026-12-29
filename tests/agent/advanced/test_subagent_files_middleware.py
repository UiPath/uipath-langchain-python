"""The record of sent files a tool call adds to its result."""

from typing import Any

import pytest
from langchain_core.messages import ToolMessage
from langgraph.types import Command

from uipath_langchain.agent.advanced.subagent_files_middleware import (
    _with_files_sent,
)
from uipath_langchain.guardrails.middlewares._verdicts import _FILES_SENT_KEY

_REPORTED = {"check": ["b"]}


def _message() -> ToolMessage:
    return ToolMessage(content="done", tool_call_id="t1")


def test_a_result_is_kept_when_no_subagent_reported() -> None:
    result = _message()

    assert _with_files_sent(result, {}) is result


def test_a_message_becomes_a_command_with_the_record() -> None:
    message = _message()

    result = _with_files_sent(message, _REPORTED)

    assert isinstance(result, Command)
    assert result.update == {"messages": [message], _FILES_SENT_KEY: _REPORTED}


def test_a_record_in_the_update_is_merged() -> None:
    command: Command[Any] = Command(
        update={"messages": [_message()], _FILES_SENT_KEY: {"check": ["a"]}}
    )

    result = _with_files_sent(command, _REPORTED)

    assert isinstance(result, Command)
    assert isinstance(result.update, dict)
    assert result.update[_FILES_SENT_KEY] == {"check": ["a", "b"]}


@pytest.mark.parametrize(
    "update",
    [None, [("messages", [ToolMessage(content="done", tool_call_id="t1")])]],
    ids=["routing-only", "list"],
)
def test_other_update_shapes_keep_the_record_and_the_route(update: Any) -> None:
    command: Command[Any] = Command(update=update, goto="next")

    result = _with_files_sent(command, _REPORTED)

    assert isinstance(result, Command)
    assert result.goto == "next"
    update_out: Any = result.update
    pairs = list(update_out.items()) if isinstance(update_out, dict) else update_out
    assert (_FILES_SENT_KEY, _REPORTED) in pairs
