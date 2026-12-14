"""Tests for unknown_tool_node.py module."""

from typing import Any

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from uipath_langchain.agent.exceptions import (
    AgentRuntimeError,
    AgentRuntimeErrorCode,
)
from uipath_langchain.agent.react.types import AgentGraphState
from uipath_langchain.agent.react.unknown_tool_node import unknown_tool_node


def _state(tool_name: str) -> AgentGraphState:
    ai_message = AIMessage(
        content="",
        tool_calls=[{"name": tool_name, "args": {"q": 1}, "id": "call_1"}],
    )
    return AgentGraphState(messages=[HumanMessage(content="hi"), ai_message])


class TestUnknownToolNode:
    def test_name_without_valid_characters_is_replaced_by_fallback(self) -> None:
        messages = unknown_tool_node(_state("検索"))["messages"]

        assert len(messages) == 2
        ai_message, tool_message = messages
        assert isinstance(ai_message, AIMessage)
        assert ai_message.tool_calls[0]["name"] == "unknown_tool"
        assert ai_message.tool_calls[0]["id"] == "call_1"
        assert ai_message.tool_calls[0]["args"] == {"q": 1}
        assert isinstance(tool_message, ToolMessage)
        assert tool_message.name == "unknown_tool"
        assert tool_message.status == "error"
        assert tool_message.tool_call_id == "call_1"

    def test_error_message_uses_replayed_name(self) -> None:
        messages = unknown_tool_node(_state("search database"))["messages"]

        tool_message = messages[-1]
        assert isinstance(tool_message, ToolMessage)
        assert str(tool_message.content).startswith(
            "Error: search_database is not a valid tool"
        )

    def test_valid_name_only_adds_tool_message(self) -> None:
        messages = unknown_tool_node(_state("other_tool"))["messages"]

        assert len(messages) == 1
        assert isinstance(messages[0], ToolMessage)
        assert messages[0].name == "other_tool"

    def test_name_sanitized_to_a_given_tool_uses_fallback(self) -> None:
        messages = unknown_tool_node(_state("get weather"), tool_names={"get_weather"})[
            "messages"
        ]

        ai_message, tool_message = messages
        assert isinstance(ai_message, AIMessage)
        assert ai_message.tool_calls[0]["name"] == "unknown_tool"
        assert isinstance(tool_message, ToolMessage)
        assert tool_message.name == "unknown_tool"
        assert str(tool_message.content).startswith(
            "Error: unknown_tool is not a valid tool"
        )

    def test_fallback_skips_a_given_tool_named_unknown_tool(self) -> None:
        messages = unknown_tool_node(_state("検索"), tool_names={"unknown_tool"})[
            "messages"
        ]

        ai_message, tool_message = messages
        assert isinstance(ai_message, AIMessage)
        assert ai_message.tool_calls[0]["name"] == "unknown_tool_2"
        assert isinstance(tool_message, ToolMessage)
        assert tool_message.name == "unknown_tool_2"

    def test_without_pending_tool_call_raises_routing_error(self) -> None:
        answered = _state("other_tool").messages
        state = AgentGraphState(
            messages=[
                *answered,
                ToolMessage(content="x", tool_call_id="call_1", name="other_tool"),
            ]
        )

        with pytest.raises(AgentRuntimeError) as exc_info:
            unknown_tool_node(state)

        assert exc_info.value.error_info.code == AgentRuntimeError.full_code(
            AgentRuntimeErrorCode.ROUTING_ERROR
        )


def _invalid_call(call_id: str | None, name: str | None = "search") -> dict[str, Any]:
    return {
        "type": "invalid_tool_call",
        "name": name,
        "args": '{"q": "x"',
        "id": call_id,
        "error": "Expecting ',' delimiter: line 1 column 10 (char 9)",
    }


class TestUnknownToolNodeInvalidToolCalls:
    """Calls whose arguments could not be parsed are answered with a tool error."""

    def test_each_pending_invalid_call_gets_an_error(self) -> None:
        ai_message = AIMessage(
            content="",
            invalid_tool_calls=[_invalid_call("call_1"), _invalid_call("call_2")],
        )
        state = AgentGraphState(messages=[HumanMessage(content="hi"), ai_message])

        messages = unknown_tool_node(state)["messages"]

        assert [m.tool_call_id for m in messages] == ["call_1", "call_2"]  # type: ignore[union-attr]
        for message in messages:
            assert isinstance(message, ToolMessage)
            assert message.status == "error"
            assert message.name == "search"
            assert "not valid JSON" in str(message.content)
            assert "Expecting ',' delimiter" in str(message.content)

    def test_invalid_calls_are_answered_before_a_pending_valid_call(self) -> None:
        ai_message = AIMessage(
            content="",
            tool_calls=[{"name": "other_tool", "args": {}, "id": "call_ok"}],
            invalid_tool_calls=[_invalid_call("call_bad")],
        )
        state = AgentGraphState(messages=[HumanMessage(content="hi"), ai_message])

        messages = unknown_tool_node(state)["messages"]

        assert len(messages) == 1
        assert isinstance(messages[0], ToolMessage)
        assert messages[0].tool_call_id == "call_bad"

    def test_answered_and_id_less_invalid_calls_are_skipped(self) -> None:
        ai_message = AIMessage(
            content="",
            invalid_tool_calls=[
                _invalid_call("call_1"),
                _invalid_call(None),
                _invalid_call("call_2", name=None),
            ],
        )
        state = AgentGraphState(
            messages=[
                HumanMessage(content="hi"),
                ai_message,
                ToolMessage(content="x", tool_call_id="call_1", status="error"),
            ]
        )

        messages = unknown_tool_node(state)["messages"]

        assert len(messages) == 1
        assert isinstance(messages[0], ToolMessage)
        assert messages[0].tool_call_id == "call_2"
        assert messages[0].name == "unknown_tool"
