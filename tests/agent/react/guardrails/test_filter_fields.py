"""Tests for the Filter functions of low-code guardrails in isolation.

These tests validate the filter behavior independently of guardrail rules: the
functions remove specified fields from tool inputs/outputs, regardless of which
rule triggered the guardrail. They were the tests of the removed FilterAction
node, which returned the command these functions build.
"""

from __future__ import annotations

import json
from collections.abc import Awaitable, Callable
from typing import TYPE_CHECKING, Any

import pytest
from langchain_core.messages import AIMessage, ToolMessage
from langgraph.types import Command
from uipath.core.guardrails.guardrails import FieldReference, FieldSource

from uipath_langchain.agent.react.guardrails._execution_stage import ExecutionStage
from uipath_langchain.agent.react.guardrails._filter_fields import _filter_tool_fields
from uipath_langchain.agent.react.types import AgentGuardrailsGraphState

if TYPE_CHECKING:
    from _pytest.capture import CaptureFixture  # noqa: F401
    from _pytest.fixtures import FixtureRequest  # noqa: F401
    from _pytest.logging import LogCaptureFixture  # noqa: F401
    from _pytest.monkeypatch import MonkeyPatch  # noqa: F401
    from pytest_mock.plugin import MockerFixture  # noqa: F401


def create_field_reference(path: str, source: str) -> FieldReference:
    """Create a FieldReference object."""
    return FieldReference(
        path=path,
        source=FieldSource.INPUT if source == "input" else FieldSource.OUTPUT,
    )


def _tool_filter(
    fields: list[FieldReference], stage: ExecutionStage, tool_name: str
) -> Callable[[AgentGuardrailsGraphState], Awaitable[Any]]:
    """What the removed Filter node did at Tool scope."""

    async def node(state: AgentGuardrailsGraphState) -> Any:
        return _filter_tool_fields(state, fields, stage, tool_name).command

    return node


class TestFilterToolFields:
    """Test the Filter functions for various scenarios."""

    @pytest.mark.asyncio
    async def test_filter_input_at_pre_execution(self) -> None:
        """Filter single input field at PRE_EXECUTION."""
        fields = [create_field_reference("sentence", "input")]
        node = _tool_filter(
            fields, ExecutionStage.PRE_EXECUTION, "Agent___Sentence_Analyzer"
        )

        # Create state with tool call
        ai_message = AIMessage(
            content="",
            tool_calls=[
                {
                    "name": "Agent___Sentence_Analyzer",
                    "args": {"sentence": "Test sentence"},
                    "id": "call_1",
                }
            ],
        )
        state = AgentGuardrailsGraphState(messages=[ai_message])

        result = await node(state)

        # Verify input field was filtered
        assert isinstance(result, Command)
        assert result.update is not None
        updated_message = result.update["messages"][0]
        assert updated_message.tool_calls[0]["args"] == {}

    @pytest.mark.asyncio
    async def test_filter_output_at_post_execution(self) -> None:
        """Filter single output field at POST_EXECUTION."""
        fields = [create_field_reference("content", "output")]
        node = _tool_filter(
            fields, ExecutionStage.POST_EXECUTION, "Agent___Sentence_Analyzer"
        )

        # Create state with tool message
        tool_message = ToolMessage(
            content='{"content": "Test content", "other": "data"}',
            tool_call_id="call_1",
            name="Agent___Sentence_Analyzer",
        )
        state = AgentGuardrailsGraphState(messages=[tool_message])

        result = await node(state)

        # Verify output field was filtered
        assert isinstance(result, Command)
        assert result.update is not None
        updated_message = result.update["messages"][0]
        parsed_content = json.loads(updated_message.content)
        assert "content" not in parsed_content
        assert parsed_content["other"] == "data"

    @pytest.mark.asyncio
    async def test_filter_both_input_and_output_at_pre(self) -> None:
        """Filter both input and output fields at PRE_EXECUTION (only input filtered)."""
        fields = [
            create_field_reference("sentence", "input"),
            create_field_reference("content", "output"),
        ]
        node = _tool_filter(
            fields, ExecutionStage.PRE_EXECUTION, "Agent___Sentence_Analyzer"
        )

        ai_message = AIMessage(
            content="",
            tool_calls=[
                {
                    "name": "Agent___Sentence_Analyzer",
                    "args": {"sentence": "Test sentence"},
                    "id": "call_1",
                }
            ],
        )
        state = AgentGuardrailsGraphState(messages=[ai_message])

        result = await node(state)

        # At PRE_EXECUTION, only input fields should be filtered
        assert isinstance(result, Command)
        assert result.update is not None
        updated_message = result.update["messages"][0]
        assert updated_message.tool_calls[0]["args"] == {}

    @pytest.mark.asyncio
    async def test_filter_both_input_and_output_at_post(self) -> None:
        """Filter multiple input and output fields at POST_EXECUTION (only output filtered).

        This test validates:
        - Multiple input fields specified (but not filtered at POST)
        - Multiple output fields filtered at POST_EXECUTION
        - Unspecified fields remain intact
        """
        fields = [
            create_field_reference("sentence", "input"),
            create_field_reference("param", "input"),
            create_field_reference("content", "output"),
            create_field_reference("metadata", "output"),
        ]
        node = _tool_filter(
            fields, ExecutionStage.POST_EXECUTION, "Agent___Sentence_Analyzer"
        )

        # Create state with both AIMessage (with tool call) and ToolMessage
        ai_message = AIMessage(
            content="",
            tool_calls=[
                {
                    "name": "Agent___Sentence_Analyzer",
                    "args": {
                        "sentence": "Test sentence",
                        "param": "value",
                        "keep_input": "this",
                    },
                    "id": "call_1",
                }
            ],
        )
        tool_message = ToolMessage(
            content='{"content": "Test content", "metadata": "info", "keep_output": "this"}',
            tool_call_id="call_1",
            name="Agent___Sentence_Analyzer",
        )
        state = AgentGuardrailsGraphState(messages=[ai_message, tool_message])

        result = await node(state)

        # At POST_EXECUTION, only output fields should be filtered (not input)
        assert isinstance(result, Command)
        assert result.update is not None

        # Check input was NOT filtered (all input args remain)
        updated_ai_message = result.update["messages"][0]
        assert updated_ai_message.tool_calls[0]["args"] == {
            "sentence": "Test sentence",
            "param": "value",
            "keep_input": "this",
        }

        # Check multiple output fields were filtered, but unspecified field remains
        updated_tool_message = result.update["messages"][1]
        parsed_content = json.loads(updated_tool_message.content)
        assert "content" not in parsed_content
        assert "metadata" not in parsed_content
        assert parsed_content["keep_output"] == "this"

    # Edge cases and error handling
    @pytest.mark.asyncio
    async def test_filter_with_no_fields_returns_empty(self) -> None:
        """Filter action with no fields returns empty dict."""
        node = _tool_filter([], ExecutionStage.PRE_EXECUTION, "test_tool")

        state = AgentGuardrailsGraphState(messages=[])
        result = await node(state)

        assert result == {}

    @pytest.mark.asyncio
    async def test_filter_input_with_no_matching_tool_call(self) -> None:
        """Filter input when no matching tool call exists returns empty dict."""
        fields = [create_field_reference("sentence", "input")]
        node = _tool_filter(
            fields, ExecutionStage.PRE_EXECUTION, "Agent___Sentence_Analyzer"
        )

        # Tool call with different name
        ai_message = AIMessage(
            content="",
            tool_calls=[
                {
                    "name": "Different_Tool",
                    "args": {"sentence": "Test"},
                    "id": "call_1",
                }
            ],
        )
        state = AgentGuardrailsGraphState(messages=[ai_message])

        result = await node(state)

        # No matching tool, should return empty
        assert result == {}

    @pytest.mark.asyncio
    async def test_filter_output_with_no_matching_tool_message(self) -> None:
        """Filter output processes last ToolMessage regardless of name."""
        fields = [create_field_reference("content", "output")]
        node = _tool_filter(
            fields, ExecutionStage.POST_EXECUTION, "Agent___Sentence_Analyzer"
        )

        # Tool message with different name - still gets processed
        tool_message = ToolMessage(
            content='{"content": "Test", "other": "data"}',
            tool_call_id="call_1",
            name="Different_Tool",
        )
        state = AgentGuardrailsGraphState(messages=[tool_message])

        result = await node(state)

        # Output filtering processes last ToolMessage regardless of name
        assert isinstance(result, Command)
        assert result.update is not None
        updated_message = result.update["messages"][0]
        parsed_content = json.loads(updated_message.content)
        assert "content" not in parsed_content
        assert parsed_content["other"] == "data"

    @pytest.mark.asyncio
    async def test_filter_output_with_non_json_content(self) -> None:
        """Filter output with non-JSON content returns empty dict."""
        fields = [create_field_reference("content", "output")]
        node = _tool_filter(
            fields, ExecutionStage.POST_EXECUTION, "Agent___Sentence_Analyzer"
        )

        tool_message = ToolMessage(
            content="Not JSON content",
            tool_call_id="call_1",
            name="Agent___Sentence_Analyzer",
        )
        state = AgentGuardrailsGraphState(messages=[tool_message])

        result = await node(state)

        # Non-JSON content, should return empty
        assert result == {}

    @pytest.mark.asyncio
    async def test_filter_input_field_not_in_args(self) -> None:
        """Filter input when field doesn't exist in args returns empty dict."""
        fields = [create_field_reference("nonexistent_field", "input")]
        node = _tool_filter(
            fields, ExecutionStage.PRE_EXECUTION, "Agent___Sentence_Analyzer"
        )

        ai_message = AIMessage(
            content="",
            tool_calls=[
                {
                    "name": "Agent___Sentence_Analyzer",
                    "args": {"sentence": "Test"},
                    "id": "call_1",
                }
            ],
        )
        state = AgentGuardrailsGraphState(messages=[ai_message])

        result = await node(state)

        # Field doesn't exist, should return empty (no modification)
        assert result == {}

    @pytest.mark.asyncio
    async def test_filter_output_field_not_in_content(self) -> None:
        """Filter output when field doesn't exist in content returns empty dict."""
        fields = [create_field_reference("nonexistent_field", "output")]
        node = _tool_filter(
            fields, ExecutionStage.POST_EXECUTION, "Agent___Sentence_Analyzer"
        )

        tool_message = ToolMessage(
            content='{"content": "Test"}',
            tool_call_id="call_1",
            name="Agent___Sentence_Analyzer",
        )
        state = AgentGuardrailsGraphState(messages=[tool_message])

        result = await node(state)

        # Field doesn't exist, should return empty (no modification)
        assert result == {}

    @pytest.mark.asyncio
    async def test_filter_with_empty_messages_returns_empty(self) -> None:
        """Filter action with empty messages returns empty dict."""
        fields = [create_field_reference("sentence", "input")]
        node = _tool_filter(fields, ExecutionStage.PRE_EXECUTION, "test_tool")

        state = AgentGuardrailsGraphState(messages=[])
        result = await node(state)

        assert result == {}


class TestFilterToolFieldsEdges:
    """What the Filter functions leave alone."""

    def test_a_call_already_answered_is_not_filtered(self) -> None:
        state = AgentGuardrailsGraphState(
            messages=[
                AIMessage(
                    content="",
                    tool_calls=[
                        {"name": "lookup", "args": {"note": "x"}, "id": "call_1"}
                    ],
                ),
                ToolMessage(content="ok", tool_call_id="call_1"),
            ]
        )

        result = _filter_tool_fields(
            state,
            [create_field_reference("note", "input")],
            ExecutionStage.PRE_EXECUTION,
            "lookup",
        )

        assert result.command == {}

    @pytest.mark.parametrize(
        "content",
        ["(1, 2)", "[1, 2]", [{"type": "text", "text": "x"}]],
        ids=["python-tuple", "json-list", "content-blocks"],
    )
    def test_an_output_that_is_not_an_object_is_not_filtered(
        self, content: Any
    ) -> None:
        state = AgentGuardrailsGraphState(
            messages=[ToolMessage(content=content, tool_call_id="call_1")]
        )

        result = _filter_tool_fields(
            state,
            [create_field_reference("note", "output")],
            ExecutionStage.POST_EXECUTION,
            "lookup",
        )

        assert result.command == {}

    def test_a_python_literal_output_is_filtered_as_json(self) -> None:
        state = AgentGuardrailsGraphState(
            messages=[
                ToolMessage(content="{'note': 'x', 'name': 'Ada'}", tool_call_id="c1")
            ]
        )

        result = _filter_tool_fields(
            state,
            [create_field_reference("note", "output")],
            ExecutionStage.POST_EXECUTION,
            "lookup",
        )

        assert result.updated_output == {"name": "Ada"}
