"""Tests for unknown_tool_node.py module."""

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

    @pytest.mark.parametrize(
        "raw,registered",
        [("get weather", "get_weather"), ("2nd_lookup", "_2nd_lookup")],
    )
    def test_name_sanitized_to_a_given_tool_uses_fallback(
        self, raw: str, registered: str
    ) -> None:
        messages = unknown_tool_node(_state(raw), tool_names={registered})["messages"]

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
