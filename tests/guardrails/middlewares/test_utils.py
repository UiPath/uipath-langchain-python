"""Tests for guardrail middleware utility functions."""

from typing import Any
from unittest.mock import MagicMock, patch

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langgraph.prebuilt.tool_node import ToolCallRequest
from langgraph.types import Command

from uipath_langchain.guardrails.middlewares._base import _apply_text_modification
from uipath_langchain.guardrails.middlewares._utils import (
    create_modified_tool_request,
    create_modified_tool_result,
    extract_text_from_messages,
    split_edit,
)


def _make_request(args: dict[str, Any] | str | None = None) -> ToolCallRequest:
    resolved_args: dict[str, Any] | str = args if args is not None else {"x": 1}
    return ToolCallRequest(
        tool_call={"id": "tc1", "name": "my_tool", "args": resolved_args},  # type: ignore[typeddict-item]
        tool=MagicMock(),
        state={},
        runtime=MagicMock(),
    )


def _make_tool_message(content: str = '{"result": "ok"}') -> ToolMessage:
    return ToolMessage(content=content, tool_call_id="tc1")


# ---------------------------------------------------------------------------
# TestCreateModifiedToolRequest
# ---------------------------------------------------------------------------


class TestCreateModifiedToolRequest:
    def test_happy_path_replaces_args(self) -> None:
        request = _make_request(args={"x": 1})
        result = create_modified_tool_request(request, {"x": 99})
        assert result.tool_call["args"] == {"x": 99}

    def test_fallback_when_replace_raises_type_error(self) -> None:
        request = _make_request(args={"x": 1})
        with patch("dataclasses.replace", side_effect=TypeError("not a dataclass")):
            result = create_modified_tool_request(request, {"x": 2})
        assert result.tool_call["args"] == {"x": 2}

    def test_str_args_accepted(self) -> None:
        request = _make_request(args={"x": 1})
        result = create_modified_tool_request(request, "filtered string")
        assert result.tool_call["args"] == "filtered string"


# ---------------------------------------------------------------------------
# TestCreateModifiedToolResult
# ---------------------------------------------------------------------------


class TestCreateModifiedToolResult:
    def test_tool_message_single_output_key_str_unwrapped(self) -> None:
        msg = _make_tool_message("original text")
        result = create_modified_tool_result(msg, {"output": "filtered"})
        assert isinstance(result, ToolMessage)
        assert result.content == "filtered"

    def test_tool_message_multi_key_dict_json_serialized(self) -> None:
        msg = _make_tool_message("original text")
        result = create_modified_tool_result(msg, {"a": 1, "b": 2})
        assert isinstance(result, ToolMessage)
        assert result.content == '{"a": 1, "b": 2}'

    def test_tool_message_str_output_used_directly(self) -> None:
        msg = _make_tool_message("original text")
        result = create_modified_tool_result(msg, "plain string")
        assert isinstance(result, ToolMessage)
        assert result.content == "plain string"

    def test_command_with_tool_message_updates_content(self) -> None:
        tool_msg = _make_tool_message('{"x": 1}')
        cmd: Command[Any] = Command(update={"messages": [tool_msg]})
        result = create_modified_tool_result(cmd, {"x": "filtered"})
        assert isinstance(result, Command)
        inner_msg = result.update["messages"][0]  # type: ignore[index]
        assert isinstance(inner_msg, ToolMessage)
        assert "filtered" in inner_msg.content

    def test_command_without_tool_message_returned_unchanged(self) -> None:
        cmd: Command[Any] = Command(update={"messages": [AIMessage(content="hi")]})
        result = create_modified_tool_result(cmd, {"output": "new"})
        assert result is cmd

    def test_unknown_type_returned_unchanged(self) -> None:
        obj = "not a message"
        result = create_modified_tool_result(obj, {"output": "new"})  # type: ignore[arg-type]
        assert result is obj


# ---------------------------------------------------------------------------
# TestExtractTextFromMessages
# ---------------------------------------------------------------------------


class TestExtractTextFromMessages:
    def test_human_message_str_content(self) -> None:
        msgs: list[BaseMessage] = [HumanMessage(content="hello")]
        assert extract_text_from_messages(msgs) == "hello"

    def test_multimodal_list_extracts_text_part(self) -> None:
        msgs: list[BaseMessage] = [
            HumanMessage(
                content=[
                    {"type": "text", "text": "hi"},
                    {"type": "image_url", "url": "http://example.com/img.png"},
                ]
            )
        ]
        assert extract_text_from_messages(msgs) == "hi"

    def test_non_text_parts_ignored(self) -> None:
        msgs: list[BaseMessage] = [
            HumanMessage(
                content=[{"type": "image_url", "url": "http://example.com/img.png"}]
            )
        ]
        assert extract_text_from_messages(msgs) == ""

    def test_tool_messages_skipped(self) -> None:
        msgs: list[BaseMessage] = [
            ToolMessage(content="tool output", tool_call_id="tc1")
        ]
        assert extract_text_from_messages(msgs) == ""

    def test_multiple_messages_joined_with_newline(self) -> None:
        msgs: list[BaseMessage] = [
            HumanMessage(content="first"),
            AIMessage(content="second"),
        ]
        assert extract_text_from_messages(msgs) == "first\nsecond"


# ---------------------------------------------------------------------------
# TestSplitEdit / TestApplyTextModification
# ---------------------------------------------------------------------------


class TestSplitEdit:
    def test_one_part_takes_the_whole_edit(self) -> None:
        assert split_edit(["a FLAG b"], "a *** b") == ["a *** b"]

    def test_an_edit_stays_in_its_part(self) -> None:
        assert split_edit(["hello", "look up FLAG"], "hello\nlook up ***") == [
            "hello",
            "look up ***",
        ]

    def test_edits_in_several_parts(self) -> None:
        assert split_edit(["FLAG one", "two FLAG"], "*** one\ntwo ***") == [
            "*** one",
            "two ***",
        ]

    def test_a_span_over_a_boundary_goes_to_the_part_it_starts_in(self) -> None:
        assert split_edit(["one FLAG", "FLAG two"], "one *** two") == [
            "one ***",
            " two",
        ]


class TestApplyTextModification:
    def test_an_edit_of_several_messages_reaches_the_one_it_changed(self) -> None:
        messages: list[BaseMessage] = [
            HumanMessage(content="hello"),
            AIMessage(content=""),
            AIMessage(content="I will look up FLAG"),
        ]
        original = extract_text_from_messages(messages)

        _apply_text_modification(messages, original, original.replace("FLAG", "***"))

        assert [m.content for m in messages] == ["hello", "", "I will look up ***"]

    def test_an_edit_reaches_text_blocks_and_keeps_other_blocks(self) -> None:
        image: dict[str, Any] = {
            "type": "image_url",
            "url": "http://example.com/img.png",
        }
        blocks: list[str | dict[str, Any]] = [
            {"type": "text", "text": "FLAG here"},
            image,
        ]
        message = AIMessage(content=blocks)
        copy = message.model_copy()

        _apply_text_modification([copy], "FLAG here", "*** here")

        assert copy.content == [{"type": "text", "text": "*** here"}, image]
        assert message.content == [{"type": "text", "text": "FLAG here"}, image]

    def test_tool_messages_are_left_alone(self) -> None:
        messages: list[BaseMessage] = [
            HumanMessage(content="FLAG"),
            ToolMessage(content="FLAG", tool_call_id="tc1"),
        ]

        _apply_text_modification(messages, "FLAG", "***")

        assert [m.content for m in messages] == ["***", "FLAG"]

    def test_text_that_is_not_the_messages_is_ignored(self) -> None:
        messages: list[BaseMessage] = [HumanMessage(content="hello FLAG")]

        _apply_text_modification(messages, "FLAG", "***")

        assert messages[0].content == "hello FLAG"
