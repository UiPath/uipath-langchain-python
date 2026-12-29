"""Tests for UiPathChatMessagesMapper."""

from unittest.mock import AsyncMock, patch

import pytest
from langchain_core.messages import (
    AIMessage,
    AIMessageChunk,
    AnyMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from uipath.core.chat import (
    UiPathConversationCitation,
    UiPathConversationCitationSourceMedia,
    UiPathConversationCitationSourceUrl,
    UiPathConversationContentPart,
    UiPathConversationMessage,
    UiPathExternalValue,
    UiPathInlineValue,
)

from uipath_langchain.agent.contracts.tool_call_streaming import (
    DISABLE_TOOL_CALL_STREAMING_METADATA_KEY,
)
from uipath_langchain.runtime.messages import UiPathChatMessagesMapper

# Helper timestamp string for tests
TEST_TIMESTAMP = "2025-01-15T10:30:00Z"

# Stream metadata of a model marked by without_tool_call_streaming
_MARKED = {DISABLE_TOOL_CALL_STREAMING_METADATA_KEY: True}


def create_mock_storage():
    """Create a mock storage object for testing."""
    storage = AsyncMock()
    storage.get_value = AsyncMock(return_value=None)
    storage.set_value = AsyncMock()
    return storage


class TestExtractText:
    """Tests for the _extract_text method."""

    def test_extract_text_from_string(self):
        """Should return string content as-is."""
        mapper = UiPathChatMessagesMapper("test-runtime", None)

        result = mapper._extract_text("hello world")

        assert result == "hello world"

    def test_extract_text_from_list_with_text_parts(self):
        """Should extract text from list of content parts."""
        mapper = UiPathChatMessagesMapper("test-runtime", None)
        content = [
            {"type": "text", "text": "hello "},
            {"type": "text", "text": "world"},
        ]

        result = mapper._extract_text(content)

        assert result == "hello world"

    def test_extract_text_from_list_ignores_non_text_parts(self):
        """Should ignore non-text parts in content list."""
        mapper = UiPathChatMessagesMapper("test-runtime", None)
        content = [
            {"type": "text", "text": "hello"},
            {"type": "image", "url": "http://example.com/img.png"},
            {"type": "text", "text": " world"},
        ]

        result = mapper._extract_text(content)

        assert result == "hello world"

    def test_extract_text_from_empty_list(self):
        """Should return empty string for empty list."""
        mapper = UiPathChatMessagesMapper("test-runtime", None)

        result = mapper._extract_text([])

        assert result == ""

    def test_extract_text_from_none(self):
        """Should return empty string for None."""
        mapper = UiPathChatMessagesMapper("test-runtime", None)

        result = mapper._extract_text(None)

        assert result == ""

    def test_extract_text_from_other_type(self):
        """Should convert other types to string."""
        mapper = UiPathChatMessagesMapper("test-runtime", None)

        result = mapper._extract_text(123)

        assert result == "123"


class TestMapMessages:
    """Tests for the map_messages method."""

    def test_map_messages_raises_on_non_list(self):
        """Should raise TypeError when messages is not a list."""
        mapper = UiPathChatMessagesMapper("test-runtime", None)

        with pytest.raises(TypeError, match="messages must be a list"):
            mapper.map_messages("not a list")  # type: ignore[arg-type]

    def test_map_messages_returns_empty_list_for_empty_input(self):
        """Should return empty list for empty input."""
        mapper = UiPathChatMessagesMapper("test-runtime", None)

        result = mapper.map_messages([])

        assert result == []

    def test_map_messages_passes_through_langchain_messages(self):
        """Should return LangChain messages as-is."""
        mapper = UiPathChatMessagesMapper("test-runtime", None)
        messages = [
            HumanMessage(content="hello"),
            AIMessage(content="hi there"),
        ]

        result = mapper.map_messages(messages)

        assert result == messages

    def test_map_messages_converts_uipath_messages(self):
        """Should convert UiPath messages to HumanMessages."""
        mapper = UiPathChatMessagesMapper("test-runtime", None)
        uipath_msg = UiPathConversationMessage(
            message_id="msg-1",
            role="user",
            created_at=TEST_TIMESTAMP,
            updated_at=TEST_TIMESTAMP,
            content_parts=[
                UiPathConversationContentPart(
                    content_part_id="part-1",
                    mime_type="text/plain",
                    data=UiPathInlineValue(inline="hello world"),
                    citations=[],
                    created_at=TEST_TIMESTAMP,
                    updated_at=TEST_TIMESTAMP,
                )
            ],
            tool_calls=[],
            interrupts=[],
        )

        result = mapper.map_messages([uipath_msg])

        assert len(result) == 1
        msg = result[0]
        assert isinstance(msg, HumanMessage)
        assert msg.content_blocks[0]["text"] == "hello world"  # type: ignore[typeddict-item]
        assert msg.content_blocks[0]["id"] == "part-1"
        assert msg.additional_kwargs["message_id"] == "msg-1"
        assert msg.additional_kwargs["created_at"] == TEST_TIMESTAMP
        assert msg.additional_kwargs["updated_at"] == TEST_TIMESTAMP

    def test_map_messages_converts_dict_messages(self):
        """Should convert dict messages to HumanMessages."""
        mapper = UiPathChatMessagesMapper("test-runtime", None)
        dict_msg = {
            "message_id": "msg-1",
            "role": "user",
            "createdAt": "2025-01-15T10:30:00Z",
            "updatedAt": "2025-01-15T10:30:00Z",
            "content_parts": [
                {
                    "content_part_id": "part-1",
                    "mime_type": "text/plain",
                    "data": {"inline": "hello from dict"},
                    "citations": [],
                    "createdAt": "2025-01-15T10:30:00Z",
                    "updatedAt": "2025-01-15T10:30:00Z",
                }
            ],
            "tool_calls": [],
            "interrupts": [],
        }

        result = mapper.map_messages([dict_msg])

        assert len(result) == 1
        assert isinstance(result[0], HumanMessage)
        assert result[0].content_blocks[0]["text"] == "hello from dict"  # type: ignore[typeddict-item]

    def test_map_messages_raises_on_mixed_uipath_types(self):
        """Should raise TypeError for mixed UiPath message types."""
        mapper = UiPathChatMessagesMapper("test-runtime", None)
        uipath_msg = UiPathConversationMessage(
            message_id="msg-1",
            role="user",
            created_at=TEST_TIMESTAMP,
            updated_at=TEST_TIMESTAMP,
            content_parts=[],
            tool_calls=[],
            interrupts=[],
        )

        with pytest.raises(TypeError, match="Mixed message types not supported"):
            mapper.map_messages([uipath_msg, "not a uipath message"])

    def test_map_messages_passthrough_unknown_types(self):
        """Should pass through unknown types."""
        mapper = UiPathChatMessagesMapper("test-runtime", None)
        unknown = [{"unknown_field": "value"}]

        result = mapper.map_messages(unknown)

        assert result == unknown

    def test_map_messages_handles_user_message_with_multiple_content_parts(self):
        """Should create single HumanMessage with multiple content blocks."""
        mapper = UiPathChatMessagesMapper("test-runtime", None)
        uipath_msg = UiPathConversationMessage(
            message_id="msg-1",
            role="user",
            created_at=TEST_TIMESTAMP,
            updated_at=TEST_TIMESTAMP,
            content_parts=[
                UiPathConversationContentPart(
                    content_part_id="part-1",
                    mime_type="text/plain",
                    data=UiPathInlineValue(inline="first part"),
                    citations=[],
                    created_at=TEST_TIMESTAMP,
                    updated_at=TEST_TIMESTAMP,
                ),
                UiPathConversationContentPart(
                    content_part_id="part-2",
                    mime_type="text/plain",
                    data=UiPathInlineValue(inline="second part"),
                    citations=[],
                    created_at=TEST_TIMESTAMP,
                    updated_at=TEST_TIMESTAMP,
                ),
            ],
            tool_calls=[],
            interrupts=[],
        )

        result = mapper.map_messages([uipath_msg])

        assert len(result) == 1
        msg = result[0]
        assert isinstance(msg, HumanMessage)
        assert len(msg.content_blocks) == 2
        assert msg.content_blocks[0]["text"] == "first part"  # type: ignore[typeddict-item]
        assert msg.content_blocks[0]["id"] == "part-1"
        assert msg.content_blocks[1]["text"] == "second part"  # type: ignore[typeddict-item]
        assert msg.content_blocks[1]["id"] == "part-2"

    def test_map_messages_handles_user_message_without_content_parts(self):
        """Should handle UiPath message without content parts."""
        mapper = UiPathChatMessagesMapper("test-runtime", None)
        uipath_msg = UiPathConversationMessage(
            message_id="msg-1",
            role="user",
            created_at=TEST_TIMESTAMP,
            updated_at=TEST_TIMESTAMP,
            content_parts=[],
            tool_calls=[],
            interrupts=[],
        )

        result = mapper.map_messages([uipath_msg])

        assert len(result) == 1
        msg = result[0]
        assert isinstance(msg, HumanMessage)
        assert msg.content == []  # Empty content_blocks list
        assert msg.additional_kwargs["message_id"] == "msg-1"

    def test_map_messages_converts_service_role_to_human_message(self):
        """Should convert UiPath service-role messages (from UiPath Conversational Service) to HumanMessages."""
        mapper = UiPathChatMessagesMapper("test-runtime", None)
        uipath_msg = UiPathConversationMessage(
            message_id="msg-1",
            role="service",
            created_at=TEST_TIMESTAMP,
            updated_at=TEST_TIMESTAMP,
            content_parts=[
                UiPathConversationContentPart(
                    content_part_id="part-1",
                    mime_type="text/plain",
                    data=UiPathInlineValue(inline="service-provided context"),
                    citations=[],
                    created_at=TEST_TIMESTAMP,
                    updated_at=TEST_TIMESTAMP,
                )
            ],
            tool_calls=[],
            interrupts=[],
        )

        result = mapper.map_messages([uipath_msg])

        assert len(result) == 1
        msg = result[0]
        assert isinstance(msg, HumanMessage)
        assert msg.content_blocks[0]["text"] == "service-provided context"  # type: ignore[typeddict-item]
        assert msg.additional_kwargs["message_id"] == "msg-1"

    def test_map_messages_handles_assistant_message_without_tool_calls(self):
        """Should convert assistant role to AIMessage."""
        mapper = UiPathChatMessagesMapper("test-runtime", None)
        uipath_msg = UiPathConversationMessage(
            message_id="msg-1",
            role="assistant",
            created_at=TEST_TIMESTAMP,
            updated_at=TEST_TIMESTAMP,
            content_parts=[
                UiPathConversationContentPart(
                    content_part_id="part-1",
                    mime_type="text/plain",
                    data=UiPathInlineValue(inline="I can help with that!"),
                    citations=[],
                    created_at=TEST_TIMESTAMP,
                    updated_at=TEST_TIMESTAMP,
                )
            ],
            tool_calls=[],
            interrupts=[],
        )

        result = mapper.map_messages([uipath_msg])

        assert len(result) == 1
        msg = result[0]
        assert isinstance(msg, AIMessage)
        assert msg.content == "I can help with that!"
        assert msg.id == "msg-1"
        assert msg.additional_kwargs["message_id"] == "msg-1"

    def test_map_messages_handles_tool_calls_without_results(self):
        """Should include tool calls without results with empty content and error status."""
        mapper = UiPathChatMessagesMapper("test-runtime", None)
        from uipath.core.chat import UiPathConversationToolCall

        uipath_msg = UiPathConversationMessage(
            message_id="msg-1",
            role="assistant",
            created_at=TEST_TIMESTAMP,
            updated_at=TEST_TIMESTAMP,
            content_parts=[
                UiPathConversationContentPart(
                    content_part_id="part-1",
                    mime_type="text/plain",
                    data=UiPathInlineValue(inline="Let me search for that."),
                    citations=[],
                    created_at=TEST_TIMESTAMP,
                    updated_at=TEST_TIMESTAMP,
                )
            ],
            tool_calls=[
                UiPathConversationToolCall(
                    tool_call_id="call-123",
                    name="search database",
                    input={"query": "test query"},
                    timestamp=TEST_TIMESTAMP,
                    created_at=TEST_TIMESTAMP,
                    updated_at=TEST_TIMESTAMP,
                )
            ],
            interrupts=[],
        )

        result = mapper.map_messages([uipath_msg])

        # AIMessage + ToolMessage
        assert len(result) == 2
        ai_msg = result[0]
        assert isinstance(ai_msg, AIMessage)
        assert len(ai_msg.tool_calls) == 1
        assert ai_msg.tool_calls[0]["id"] == "call-123"
        assert ai_msg.tool_calls[0]["name"] == "search_database"

        tool_msg = result[1]
        assert isinstance(tool_msg, ToolMessage)
        assert tool_msg.tool_call_id == "call-123"
        assert tool_msg.content == ""  # Empty content for tool without result
        assert tool_msg.status == "error"  # Error status for tool without result

    def test_map_messages_includes_tool_calls_with_results(self):
        """Should create AIMessage with tool_calls AND ToolMessage for completed tool calls."""
        mapper = UiPathChatMessagesMapper("test-runtime", None)
        from uipath.core.chat import (
            UiPathConversationToolCall,
            UiPathConversationToolCallResult,
        )

        uipath_msg = UiPathConversationMessage(
            message_id="msg-1",
            role="assistant",
            created_at=TEST_TIMESTAMP,
            updated_at=TEST_TIMESTAMP,
            content_parts=[
                UiPathConversationContentPart(
                    content_part_id="part-1",
                    mime_type="text/plain",
                    data=UiPathInlineValue(inline="Let me search for that."),
                    citations=[],
                    created_at=TEST_TIMESTAMP,
                    updated_at=TEST_TIMESTAMP,
                )
            ],
            tool_calls=[
                UiPathConversationToolCall(
                    tool_call_id="call-123",
                    name="search database",
                    input={"query": "test query"},
                    result=UiPathConversationToolCallResult(
                        output={"results": ["item1", "item2"]},
                        is_error=False,
                    ),
                    timestamp=TEST_TIMESTAMP,
                    created_at=TEST_TIMESTAMP,
                    updated_at=TEST_TIMESTAMP,
                )
            ],
            interrupts=[],
        )

        result = mapper.map_messages([uipath_msg])

        # Should have AIMessage + ToolMessage
        assert len(result) == 2

        # Check AIMessage
        ai_msg = result[0]
        assert isinstance(ai_msg, AIMessage)
        assert ai_msg.content == "Let me search for that."
        assert len(ai_msg.tool_calls) == 1
        tool_call = ai_msg.tool_calls[0]
        assert (
            tool_call["name"] == "search_database"
        )  # Spaces replaced with underscores
        assert tool_call["args"] == {"query": "test query"}
        assert tool_call["id"] == "call-123"

        # Check ToolMessage
        tool_msg = result[1]
        assert isinstance(tool_msg, ToolMessage)
        assert tool_msg.tool_call_id == "call-123"
        assert tool_msg.content == '{"results": ["item1", "item2"]}'
        assert tool_msg.status == "success"

    @pytest.mark.parametrize(
        "raw_name,expected_name",
        [
            ("search database", "search_database"),
            ("Slack.Notifier", "SlackNotifier"),
            ("検索", "unknown_tool"),
            ("!!!", "unknown_tool"),
        ],
    )
    def test_map_messages_sanitizes_replayed_tool_call_names(
        self, raw_name: str, expected_name: str
    ) -> None:
        """Should normalize replayed tool call names and keep the tool call id."""
        mapper = UiPathChatMessagesMapper("test-runtime", None)
        from uipath.core.chat import (
            UiPathConversationToolCall,
            UiPathConversationToolCallResult,
        )

        uipath_msg = UiPathConversationMessage(
            message_id="msg-1",
            role="assistant",
            created_at=TEST_TIMESTAMP,
            updated_at=TEST_TIMESTAMP,
            content_parts=[],
            tool_calls=[
                UiPathConversationToolCall(
                    tool_call_id="call-123",
                    name=raw_name,
                    input={},
                    result=UiPathConversationToolCallResult(
                        output={"ok": True},
                        is_error=False,
                    ),
                    timestamp=TEST_TIMESTAMP,
                    created_at=TEST_TIMESTAMP,
                    updated_at=TEST_TIMESTAMP,
                )
            ],
            interrupts=[],
        )

        result = mapper.map_messages([uipath_msg])

        assert result[0].tool_calls[0]["name"] == expected_name
        assert result[1].tool_call_id == "call-123"

    def test_map_messages_keeps_registered_tool_call_names(self) -> None:
        """Should keep a replayed tool call name that matches a registered tool."""
        from uipath.core.chat import UiPathConversationToolCall

        mapper = UiPathChatMessagesMapper("test-runtime", None)
        mapper.registered_tool_names = frozenset({"github.search"})
        uipath_msg = UiPathConversationMessage(
            message_id="msg-1",
            role="assistant",
            created_at=TEST_TIMESTAMP,
            updated_at=TEST_TIMESTAMP,
            content_parts=[],
            tool_calls=[
                UiPathConversationToolCall(
                    tool_call_id=f"call-{index}",
                    name=name,
                    input={},
                    timestamp=TEST_TIMESTAMP,
                    created_at=TEST_TIMESTAMP,
                    updated_at=TEST_TIMESTAMP,
                )
                for index, name in enumerate(["github.search", "Slack.Notifier"])
            ],
            interrupts=[],
        )

        result = mapper.map_messages([uipath_msg])

        assert [call["name"] for call in result[0].tool_calls] == [
            "github.search",
            "SlackNotifier",
        ]

    def test_map_messages_does_not_replay_unknown_name_as_registered_tool(
        self,
    ) -> None:
        """Should not replay an unknown name under the name of a registered tool."""
        from uipath.core.chat import UiPathConversationToolCall

        mapper = UiPathChatMessagesMapper("test-runtime", None)
        mapper.registered_tool_names = frozenset({"get_weather"})
        uipath_msg = UiPathConversationMessage(
            message_id="msg-1",
            role="assistant",
            created_at=TEST_TIMESTAMP,
            updated_at=TEST_TIMESTAMP,
            content_parts=[],
            tool_calls=[
                UiPathConversationToolCall(
                    tool_call_id="call-1",
                    name="get weather",
                    input={},
                    timestamp=TEST_TIMESTAMP,
                    created_at=TEST_TIMESTAMP,
                    updated_at=TEST_TIMESTAMP,
                )
            ],
            interrupts=[],
        )

        result = mapper.map_messages([uipath_msg])

        assert result[0].tool_calls[0]["name"] == "unknown_tool"

    def test_map_messages_includes_tool_calls_with_error_results(self):
        """Should create ToolMessage with error status for failed tool calls."""
        mapper = UiPathChatMessagesMapper("test-runtime", None)
        from uipath.core.chat import (
            UiPathConversationToolCall,
            UiPathConversationToolCallResult,
        )

        uipath_msg = UiPathConversationMessage(
            message_id="msg-1",
            role="assistant",
            created_at=TEST_TIMESTAMP,
            updated_at=TEST_TIMESTAMP,
            content_parts=[],
            tool_calls=[
                UiPathConversationToolCall(
                    tool_call_id="call-456",
                    name="failing tool",
                    input={"param": "value"},
                    result=UiPathConversationToolCallResult(
                        output="Tool execution failed",
                        is_error=True,
                    ),
                    timestamp=TEST_TIMESTAMP,
                    created_at=TEST_TIMESTAMP,
                    updated_at=TEST_TIMESTAMP,
                )
            ],
            interrupts=[],
        )

        result = mapper.map_messages([uipath_msg])

        assert len(result) == 2
        tool_msg = result[1]
        assert isinstance(tool_msg, ToolMessage)
        assert tool_msg.status == "error"
        assert tool_msg.content == "Tool execution failed"

    def test_map_messages_includes_tool_calls_with_string_output(self):
        """Should handle string output in tool results without JSON serialization."""
        mapper = UiPathChatMessagesMapper("test-runtime", None)
        from uipath.core.chat import (
            UiPathConversationToolCall,
            UiPathConversationToolCallResult,
        )

        uipath_msg = UiPathConversationMessage(
            message_id="msg-1",
            role="assistant",
            created_at=TEST_TIMESTAMP,
            updated_at=TEST_TIMESTAMP,
            content_parts=[],
            tool_calls=[
                UiPathConversationToolCall(
                    tool_call_id="call-789",
                    name="string tool",
                    input={},
                    result=UiPathConversationToolCallResult(
                        output="plain text result",
                        is_error=False,
                    ),
                    timestamp=TEST_TIMESTAMP,
                    created_at=TEST_TIMESTAMP,
                    updated_at=TEST_TIMESTAMP,
                )
            ],
            interrupts=[],
        )

        result = mapper.map_messages([uipath_msg])

        assert len(result) == 2
        tool_msg = result[1]
        assert isinstance(tool_msg, ToolMessage)
        assert tool_msg.content == "plain text result"

    def test_map_messages_includes_tool_calls_with_none_output(self):
        """Should handle None output in tool results as empty string."""
        mapper = UiPathChatMessagesMapper("test-runtime", None)
        from uipath.core.chat import (
            UiPathConversationToolCall,
            UiPathConversationToolCallResult,
        )

        uipath_msg = UiPathConversationMessage(
            message_id="msg-1",
            role="assistant",
            created_at=TEST_TIMESTAMP,
            updated_at=TEST_TIMESTAMP,
            content_parts=[],
            tool_calls=[
                UiPathConversationToolCall(
                    tool_call_id="call-999",
                    name="none tool",
                    input={},
                    result=UiPathConversationToolCallResult(
                        output=None,
                        is_error=False,
                    ),
                    timestamp=TEST_TIMESTAMP,
                    created_at=TEST_TIMESTAMP,
                    updated_at=TEST_TIMESTAMP,
                )
            ],
            interrupts=[],
        )

        result = mapper.map_messages([uipath_msg])

        assert len(result) == 2
        tool_msg = result[1]
        assert isinstance(tool_msg, ToolMessage)
        assert tool_msg.content == ""

    def test_map_messages_includes_multiple_tool_calls_with_mixed_results(self):
        """Should handle multiple tool calls, some with results and some without."""
        mapper = UiPathChatMessagesMapper("test-runtime", None)
        from uipath.core.chat import (
            UiPathConversationToolCall,
            UiPathConversationToolCallResult,
        )

        uipath_msg = UiPathConversationMessage(
            message_id="msg-1",
            role="assistant",
            created_at=TEST_TIMESTAMP,
            updated_at=TEST_TIMESTAMP,
            content_parts=[],
            tool_calls=[
                # Tool call with result
                UiPathConversationToolCall(
                    tool_call_id="call-1",
                    name="tool with result",
                    input={"a": 1},
                    result=UiPathConversationToolCallResult(
                        output={"status": "done"},
                        is_error=False,
                    ),
                    timestamp=TEST_TIMESTAMP,
                    created_at=TEST_TIMESTAMP,
                    updated_at=TEST_TIMESTAMP,
                ),
                # Tool call without result
                UiPathConversationToolCall(
                    tool_call_id="call-2",
                    name="tool without result",
                    input={"b": 2},
                    timestamp=TEST_TIMESTAMP,
                    created_at=TEST_TIMESTAMP,
                    updated_at=TEST_TIMESTAMP,
                ),
            ],
            interrupts=[],
        )

        result = mapper.map_messages([uipath_msg])

        # Should have AIMessage + 2 ToolMessages (for both tool calls)
        assert len(result) == 3

        ai_msg = result[0]
        assert isinstance(ai_msg, AIMessage)
        # All tool calls are included
        assert len(ai_msg.tool_calls) == 2
        assert ai_msg.tool_calls[0]["id"] == "call-1"
        assert ai_msg.tool_calls[0]["name"] == "tool_with_result"  # Spaces replaced
        assert ai_msg.tool_calls[1]["id"] == "call-2"
        assert ai_msg.tool_calls[1]["name"] == "tool_without_result"

        # First ToolMessage (with result)
        tool_msg_1 = result[1]
        assert isinstance(tool_msg_1, ToolMessage)
        assert tool_msg_1.tool_call_id == "call-1"
        assert tool_msg_1.content == '{"status": "done"}'
        assert tool_msg_1.status == "success"

        # Second ToolMessage (without result)
        tool_msg_2 = result[2]
        assert isinstance(tool_msg_2, ToolMessage)
        assert tool_msg_2.tool_call_id == "call-2"
        assert tool_msg_2.content == ""  # Empty content for tool without result
        assert tool_msg_2.status == "error"  # Error status for tool without result

    def test_map_messages_handles_tool_calls_without_input(self):
        """Should handle tool call with None input and with result."""
        mapper = UiPathChatMessagesMapper("test-runtime", None)
        from uipath.core.chat import (
            UiPathConversationToolCall,
            UiPathConversationToolCallResult,
        )

        uipath_msg = UiPathConversationMessage(
            message_id="msg-1",
            role="assistant",
            created_at=TEST_TIMESTAMP,
            updated_at=TEST_TIMESTAMP,
            content_parts=[],
            tool_calls=[
                UiPathConversationToolCall(
                    tool_call_id="call-123",
                    name="simple tool",
                    input=None,
                    result=UiPathConversationToolCallResult(
                        output="success",
                        is_error=False,
                    ),
                    timestamp=TEST_TIMESTAMP,
                    created_at=TEST_TIMESTAMP,
                    updated_at=TEST_TIMESTAMP,
                )
            ],
            interrupts=[],
        )

        result = mapper.map_messages([uipath_msg])

        assert len(result) == 2
        msg = result[0]
        assert isinstance(msg, AIMessage)
        assert len(msg.tool_calls) == 1
        # Should default to empty dict when input is None
        assert msg.tool_calls[0]["args"] == {}

    def test_map_messages_handles_mixed_user_and_assistant_messages(self):
        """Should handle realistic conversation with mixed message types."""
        mapper = UiPathChatMessagesMapper("test-runtime", None)
        messages = [
            UiPathConversationMessage(
                message_id="msg-1",
                role="user",
                created_at=TEST_TIMESTAMP,
                updated_at=TEST_TIMESTAMP,
                content_parts=[
                    UiPathConversationContentPart(
                        content_part_id="part-1",
                        mime_type="text/plain",
                        data=UiPathInlineValue(inline="Hello"),
                        citations=[],
                        created_at=TEST_TIMESTAMP,
                        updated_at=TEST_TIMESTAMP,
                    )
                ],
                tool_calls=[],
                interrupts=[],
            ),
            UiPathConversationMessage(
                message_id="msg-2",
                role="assistant",
                created_at=TEST_TIMESTAMP,
                updated_at=TEST_TIMESTAMP,
                content_parts=[
                    UiPathConversationContentPart(
                        content_part_id="part-2",
                        mime_type="text/plain",
                        data=UiPathInlineValue(inline="Hi there!"),
                        citations=[],
                        created_at=TEST_TIMESTAMP,
                        updated_at=TEST_TIMESTAMP,
                    )
                ],
                tool_calls=[],
                interrupts=[],
            ),
            UiPathConversationMessage(
                message_id="msg-3",
                role="user",
                created_at=TEST_TIMESTAMP,
                updated_at=TEST_TIMESTAMP,
                content_parts=[
                    UiPathConversationContentPart(
                        content_part_id="part-3",
                        mime_type="text/plain",
                        data=UiPathInlineValue(inline="How are you?"),
                        citations=[],
                        created_at=TEST_TIMESTAMP,
                        updated_at=TEST_TIMESTAMP,
                    )
                ],
                tool_calls=[],
                interrupts=[],
            ),
        ]

        result = mapper.map_messages(messages)

        assert len(result) == 3
        assert isinstance(result[0], HumanMessage)
        assert isinstance(result[1], AIMessage)
        assert isinstance(result[2], HumanMessage)

    def test_map_messages_handles_assistant_with_multiple_content_parts(self):
        """Should combine multiple content parts into single AIMessage content string."""
        mapper = UiPathChatMessagesMapper("test-runtime", None)
        uipath_msg = UiPathConversationMessage(
            message_id="msg-1",
            role="assistant",
            created_at=TEST_TIMESTAMP,
            updated_at=TEST_TIMESTAMP,
            content_parts=[
                UiPathConversationContentPart(
                    content_part_id="part-1",
                    mime_type="text/plain",
                    data=UiPathInlineValue(inline="First part. "),
                    citations=[],
                    created_at=TEST_TIMESTAMP,
                    updated_at=TEST_TIMESTAMP,
                ),
                UiPathConversationContentPart(
                    content_part_id="part-2",
                    mime_type="text/plain",
                    data=UiPathInlineValue(inline="Second part."),
                    citations=[],
                    created_at=TEST_TIMESTAMP,
                    updated_at=TEST_TIMESTAMP,
                ),
            ],
            tool_calls=[],
            interrupts=[],
        )

        result = mapper.map_messages([uipath_msg])

        # Should create ONE AIMessage with combined content
        assert len(result) == 1
        msg = result[0]
        assert isinstance(msg, AIMessage)
        assert msg.content == "First part. Second part."

    def test_map_messages_handles_empty_content_parts_for_ai_message(self):
        """Should create valid AIMessage with no content parts."""
        mapper = UiPathChatMessagesMapper("test-runtime", None)
        uipath_msg = UiPathConversationMessage(
            message_id="msg-1",
            role="assistant",
            created_at=TEST_TIMESTAMP,
            updated_at=TEST_TIMESTAMP,
            content_parts=[],
            tool_calls=[],
            interrupts=[],
        )

        result = mapper.map_messages([uipath_msg])

        assert len(result) == 1
        msg = result[0]
        assert isinstance(msg, AIMessage)
        assert msg.content == ""
        assert msg.additional_kwargs["message_id"] == "msg-1"
        assert msg.additional_kwargs["created_at"] == TEST_TIMESTAMP
        assert msg.additional_kwargs["updated_at"] == TEST_TIMESTAMP

    def test_map_messages_assistant_role_produces_ai_message(self):
        """Should convert assistant role messages to AIMessage."""
        mapper = UiPathChatMessagesMapper("test-runtime", None)
        uipath_msg = UiPathConversationMessage(
            message_id="msg-1",
            role="assistant",
            created_at=TEST_TIMESTAMP,
            updated_at=TEST_TIMESTAMP,
            content_parts=[
                UiPathConversationContentPart(
                    content_part_id="part-1",
                    mime_type="text/plain",
                    data=UiPathInlineValue(inline="I can help with that"),
                    citations=[],
                    created_at=TEST_TIMESTAMP,
                    updated_at=TEST_TIMESTAMP,
                )
            ],
            tool_calls=[],
            interrupts=[],
        )

        result = mapper.map_messages([uipath_msg])

        assert len(result) == 1
        msg = result[0]
        assert isinstance(msg, AIMessage)
        assert msg.content == "I can help with that"
        assert msg.additional_kwargs["message_id"] == "msg-1"

    def test_map_messages_reinserts_uip_cite_tags_for_assistant(self):
        """Assistant messages with stored citations have <uip:cite/> tags reinserted on replay."""
        mapper = UiPathChatMessagesMapper("test-runtime", None)
        uipath_msg = UiPathConversationMessage(
            message_id="msg-1",
            role="assistant",
            created_at=TEST_TIMESTAMP,
            updated_at=TEST_TIMESTAMP,
            content_parts=[
                UiPathConversationContentPart(
                    content_part_id="part-1",
                    mime_type="text/markdown",
                    data=UiPathInlineValue(inline="First and second."),
                    citations=[
                        UiPathConversationCitation(
                            citation_id="cit-1",
                            created_at=TEST_TIMESTAMP,
                            updated_at=TEST_TIMESTAMP,
                            offset=5,
                            length=0,
                            sources=[
                                UiPathConversationCitationSourceUrl(
                                    title="A",
                                    number=1,
                                    url="https://a.com",
                                )
                            ],
                        ),
                        UiPathConversationCitation(
                            citation_id="cit-2",
                            created_at=TEST_TIMESTAMP,
                            updated_at=TEST_TIMESTAMP,
                            offset=16,
                            length=0,
                            sources=[
                                UiPathConversationCitationSourceMedia(
                                    title="Report.pdf",
                                    number=2,
                                    mime_type="application/pdf",
                                    download_url="https://r.com",
                                    page_number="5",
                                )
                            ],
                        ),
                    ],
                    created_at=TEST_TIMESTAMP,
                    updated_at=TEST_TIMESTAMP,
                )
            ],
            tool_calls=[],
            interrupts=[],
        )

        result = mapper.map_messages([uipath_msg])

        assert len(result) == 1
        msg = result[0]
        assert isinstance(msg, AIMessage)
        assert msg.content == (
            'First<uip:cite title="A" url="https://a.com" />'
            ' and second<uip:cite title="Report.pdf" reference="https://r.com" '
            'page_number="5" />.'
        )

    def test_map_messages_external_value_produces_attachment_content(self):
        """Should include attachment metadata in content for external value content parts."""
        mapper = UiPathChatMessagesMapper("test-runtime", None)
        uipath_msg = UiPathConversationMessage(
            message_id="msg-1",
            role="user",
            created_at=TEST_TIMESTAMP,
            updated_at=TEST_TIMESTAMP,
            content_parts=[
                UiPathConversationContentPart(
                    content_part_id="part-text",
                    mime_type="text/plain",
                    data=UiPathInlineValue(inline="Check this file"),
                    citations=[],
                    created_at=TEST_TIMESTAMP,
                    updated_at=TEST_TIMESTAMP,
                ),
                UiPathConversationContentPart(
                    content_part_id="part-file",
                    mime_type="application/pdf",
                    data=UiPathExternalValue(
                        uri="urn:uipath:cas:file:orchestrator:a940a416-b97b-4146-3089-08de5f4d0a87"
                    ),
                    name="test.pdf",
                    citations=[],
                    created_at=TEST_TIMESTAMP,
                    updated_at=TEST_TIMESTAMP,
                ),
            ],
            tool_calls=[],
            interrupts=[],
        )

        result = mapper.map_messages([uipath_msg])

        assert len(result) == 1
        msg = result[0]
        assert isinstance(msg, HumanMessage)
        # Text content block + attachment text block
        assert len(msg.content_blocks) == 2
        assert msg.content_blocks[0]["text"] == "Check this file"  # type: ignore[typeddict-item]
        assert "<uip:attachments>" in msg.content_blocks[1]["text"]  # type: ignore[typeddict-item]
        assert "a940a416-b97b-4146-3089-08de5f4d0a87" in msg.content_blocks[1]["text"]  # type: ignore[typeddict-item]
        assert "attachments" in msg.additional_kwargs
        assert msg.additional_kwargs["attachments"] == [
            {
                "id": "a940a416-b97b-4146-3089-08de5f4d0a87",
                "full_name": "test.pdf",
                "mime_type": "application/pdf",
            }
        ]

    def test_map_messages_preserves_assistant_external_value(self):
        mapper = UiPathChatMessagesMapper("test-runtime", None)
        uipath_msg = UiPathConversationMessage(
            message_id="msg-1",
            role="assistant",
            created_at=TEST_TIMESTAMP,
            updated_at=TEST_TIMESTAMP,
            content_parts=[
                UiPathConversationContentPart(
                    content_part_id="part-file",
                    mime_type="application/pdf",
                    data=UiPathExternalValue(
                        uri="urn:uipath:cas:file:orchestrator:00000000-0000-0000-0000-000000000000"
                    ),
                    name="result.pdf",
                    citations=[],
                    created_at=TEST_TIMESTAMP,
                    updated_at=TEST_TIMESTAMP,
                )
            ],
            tool_calls=[],
            interrupts=[],
        )

        result = mapper.map_messages([uipath_msg])

        assert len(result) == 1
        message = result[0]
        assert isinstance(message, AIMessage)
        assert "<uip:attachments>" in message.content
        assert message.additional_kwargs["attachments"] == [
            {
                "id": "00000000-0000-0000-0000-000000000000",
                "full_name": "result.pdf",
                "mime_type": "application/pdf",
            }
        ]

    def test_map_messages_external_value_with_empty_uri_skips_attachment(self):
        """Should skip attachment when external value has an empty URI."""
        mapper = UiPathChatMessagesMapper("test-runtime", None)
        uipath_msg = UiPathConversationMessage(
            message_id="msg-1",
            role="user",
            created_at=TEST_TIMESTAMP,
            updated_at=TEST_TIMESTAMP,
            content_parts=[
                UiPathConversationContentPart(
                    content_part_id="part-text",
                    mime_type="text/plain",
                    data=UiPathInlineValue(inline="Check this file"),
                    citations=[],
                    created_at=TEST_TIMESTAMP,
                    updated_at=TEST_TIMESTAMP,
                ),
                UiPathConversationContentPart(
                    content_part_id="part-file",
                    mime_type="application/pdf",
                    data=UiPathExternalValue(uri=""),
                    citations=[],
                    created_at=TEST_TIMESTAMP,
                    updated_at=TEST_TIMESTAMP,
                ),
            ],
            tool_calls=[],
            interrupts=[],
        )

        result = mapper.map_messages([uipath_msg])

        assert len(result) == 1
        msg = result[0]
        assert isinstance(msg, HumanMessage)
        # Only the text block, no attachment block
        assert len(msg.content_blocks) == 1
        assert msg.content_blocks[0]["text"] == "Check this file"  # type: ignore[typeddict-item]
        assert "attachments" not in msg.additional_kwargs

    def test_map_messages_external_value_with_invalid_uri_skips_attachment(self):
        """Should skip attachment when URI has no valid UUID."""
        mapper = UiPathChatMessagesMapper("test-runtime", None)
        uipath_msg = UiPathConversationMessage(
            message_id="msg-1",
            role="user",
            created_at=TEST_TIMESTAMP,
            updated_at=TEST_TIMESTAMP,
            content_parts=[
                UiPathConversationContentPart(
                    content_part_id="part-text",
                    mime_type="text/plain",
                    data=UiPathInlineValue(inline="Check this file"),
                    citations=[],
                    created_at=TEST_TIMESTAMP,
                    updated_at=TEST_TIMESTAMP,
                ),
                UiPathConversationContentPart(
                    content_part_id="part-file",
                    mime_type="application/pdf",
                    data=UiPathExternalValue(uri="urn:uipath:cas:file:orchestrator:"),
                    citations=[],
                    created_at=TEST_TIMESTAMP,
                    updated_at=TEST_TIMESTAMP,
                ),
            ],
            tool_calls=[],
            interrupts=[],
        )

        result = mapper.map_messages([uipath_msg])

        assert len(result) == 1
        msg = result[0]
        assert isinstance(msg, HumanMessage)
        # Only the text block, no attachment block
        assert len(msg.content_blocks) == 1
        assert msg.content_blocks[0]["text"] == "Check this file"  # type: ignore[typeddict-item]
        assert "attachments" not in msg.additional_kwargs

    def test_map_messages_external_value_without_name_uses_fallback(self):
        """Should use 'attachment' fallback name when external value has no name."""
        mapper = UiPathChatMessagesMapper("test-runtime", None)
        uipath_msg = UiPathConversationMessage(
            message_id="msg-1",
            role="user",
            created_at=TEST_TIMESTAMP,
            updated_at=TEST_TIMESTAMP,
            content_parts=[
                UiPathConversationContentPart(
                    content_part_id="part-file",
                    mime_type="application/pdf",
                    data=UiPathExternalValue(
                        uri="urn:uipath:cas:file:orchestrator:a940a416-b97b-4146-3089-08de5f4d0a87"
                    ),
                    citations=[],
                    created_at=TEST_TIMESTAMP,
                    updated_at=TEST_TIMESTAMP,
                ),
            ],
            tool_calls=[],
            interrupts=[],
        )

        result = mapper.map_messages([uipath_msg])

        assert len(result) == 1
        msg = result[0]
        assert isinstance(msg, HumanMessage)
        assert len(msg.content_blocks) == 1
        assert "<uip:attachments>" in msg.content_blocks[0]["text"]  # type: ignore[typeddict-item]
        assert msg.additional_kwargs["attachments"] == [
            {
                "id": "a940a416-b97b-4146-3089-08de5f4d0a87",
                "full_name": "attachment",
                "mime_type": "application/pdf",
            }
        ]

    def test_map_messages_external_value_normalizes_uppercase_uuid(self):
        """Should normalize uppercase UUID in attachment URI to lowercase."""
        mapper = UiPathChatMessagesMapper("test-runtime", None)
        uipath_msg = UiPathConversationMessage(
            message_id="msg-1",
            role="user",
            created_at=TEST_TIMESTAMP,
            updated_at=TEST_TIMESTAMP,
            content_parts=[
                UiPathConversationContentPart(
                    content_part_id="part-file",
                    mime_type="application/pdf",
                    data=UiPathExternalValue(
                        uri="urn:uipath:cas:file:orchestrator:A940A416-B97B-4146-3089-08DE5F4D0A87"
                    ),
                    name="test.pdf",
                    citations=[],
                    created_at=TEST_TIMESTAMP,
                    updated_at=TEST_TIMESTAMP,
                ),
            ],
            tool_calls=[],
            interrupts=[],
        )

        result = mapper.map_messages([uipath_msg])

        assert len(result) == 1
        msg = result[0]
        assert isinstance(msg, HumanMessage)
        # Only the attachment text block (no inline text part)
        assert len(msg.content_blocks) == 1
        assert "a940a416-b97b-4146-3089-08de5f4d0a87" in msg.content_blocks[0]["text"]  # type: ignore[typeddict-item]
        assert "A940A416" not in msg.content_blocks[0]["text"]  # type: ignore[typeddict-item]
        assert msg.additional_kwargs["attachments"] == [
            {
                "id": "a940a416-b97b-4146-3089-08de5f4d0a87",
                "full_name": "test.pdf",
                "mime_type": "application/pdf",
            }
        ]

    def test_enrich_tool_call_input_adds_attachment_metadata(self):
        """startToolCall event should include FullName and MimeType from the user message."""
        mapper = UiPathChatMessagesMapper("test-runtime", None)
        uipath_msg = UiPathConversationMessage(
            message_id="msg-1",
            role="user",
            created_at=TEST_TIMESTAMP,
            updated_at=TEST_TIMESTAMP,
            content_parts=[
                UiPathConversationContentPart(
                    content_part_id="part-file",
                    mime_type="application/pdf",
                    data=UiPathExternalValue(
                        uri="urn:uipath:cas:file:orchestrator:a940a416-b97b-4146-3089-08de5f4d0a87"
                    ),
                    name="report.pdf",
                    citations=[],
                    created_at=TEST_TIMESTAMP,
                    updated_at=TEST_TIMESTAMP,
                ),
            ],
            tool_calls=[],
            interrupts=[],
        )
        mapper.map_messages([uipath_msg])

        enriched = mapper._enrich_tool_call_input(
            {
                "attachments": [{"ID": "a940a416-b97b-4146-3089-08de5f4d0a87"}],
                "analysisTask": "summarize",
            }
        )

        assert enriched["analysisTask"] == "summarize"
        assert (
            enriched["attachments"][0]["ID"] == "a940a416-b97b-4146-3089-08de5f4d0a87"
        )
        assert enriched["attachments"][0]["FullName"] == "report.pdf"
        assert enriched["attachments"][0]["MimeType"] == "application/pdf"

    def test_enrich_tool_call_input_no_op_without_attachments(self):
        """Should return args unchanged when no attachment metadata is stored."""
        mapper = UiPathChatMessagesMapper("test-runtime", None)
        args = {"query": "hello", "attachments": [{"ID": "unknown-id"}]}
        assert mapper._enrich_tool_call_input(args) == args

    def test_enrich_tool_call_input_single_attachment(self):
        """Should enrich a single attachment dict (not in a list)."""
        mapper = UiPathChatMessagesMapper("test-runtime", None)
        mapper._attachment_metadata["abc-123"] = {
            "FullName": "doc.txt",
            "MimeType": "text/plain",
        }

        enriched = mapper._enrich_tool_call_input(
            {
                "file": {"ID": "abc-123"},
                "task": "read",
            }
        )

        assert enriched["file"]["FullName"] == "doc.txt"
        assert enriched["file"]["MimeType"] == "text/plain"
        assert enriched["task"] == "read"

    def test_enrich_tool_call_input_fallback_name(self):
        """Should use 'attachment' fallback when content part has no name."""
        mapper = UiPathChatMessagesMapper("test-runtime", None)
        uipath_msg = UiPathConversationMessage(
            message_id="msg-1",
            role="user",
            created_at=TEST_TIMESTAMP,
            updated_at=TEST_TIMESTAMP,
            content_parts=[
                UiPathConversationContentPart(
                    content_part_id="part-file",
                    mime_type="application/pdf",
                    data=UiPathExternalValue(
                        uri="urn:uipath:cas:file:orchestrator:a940a416-b97b-4146-3089-08de5f4d0a87"
                    ),
                    citations=[],
                    created_at=TEST_TIMESTAMP,
                    updated_at=TEST_TIMESTAMP,
                ),
            ],
            tool_calls=[],
            interrupts=[],
        )
        mapper.map_messages([uipath_msg])

        enriched = mapper._enrich_tool_call_input(
            {
                "attachments": [{"ID": "a940a416-b97b-4146-3089-08de5f4d0a87"}],
                "analysisTask": "summarize",
            }
        )

        assert enriched["attachments"][0]["FullName"] == "attachment"
        assert enriched["attachments"][0]["MimeType"] == "application/pdf"


class TestMapEvent:
    """Tests for the map_event method."""

    @pytest.mark.asyncio
    async def test_map_event_returns_empty_list_for_ai_chunk_without_id(self):
        """Should return empty list for AIMessageChunk without id."""
        mapper = UiPathChatMessagesMapper("test-runtime", None)
        chunk = AIMessageChunk(content="hello", id=None)

        result = await mapper.map_event(chunk)

        assert result == []

    @pytest.mark.asyncio
    async def test_map_event_starts_new_message_for_new_id(self):
        """Should emit start event for new (content-bearing) message id.

        Envelope-only chunks (empty content, no tool calls, not the final
        `chunk_position="last"` marker) are skipped — see
        `TestEnvelopeOnlyChunkSkip` — so this test uses a chunk that carries
        content to fire the start event.
        """
        mapper = UiPathChatMessagesMapper("test-runtime", None)
        chunk = AIMessageChunk(
            content="",
            id="msg-123",
            content_blocks=[{"type": "text", "text": "hi"}],
        )

        result = await mapper.map_event(chunk)

        assert result is not None
        # First event is the combined start (message start + content_part start);
        # subsequent events carry the text chunks.
        start_event = result[0]
        assert start_event.message_id == "msg-123"
        assert start_event.start is not None
        assert start_event.start.role == "assistant"
        assert start_event.content_part is not None
        assert start_event.content_part.start is not None

    @pytest.mark.asyncio
    async def test_map_event_tracks_seen_message_ids(self):
        """Should track seen message ids for content-bearing chunks."""
        mapper = UiPathChatMessagesMapper("test-runtime", None)
        chunk = AIMessageChunk(
            content="",
            id="msg-123",
            content_blocks=[{"type": "text", "text": "hi"}],
        )

        await mapper.map_event(chunk)

        assert "msg-123" in mapper.seen_message_ids

    @pytest.mark.asyncio
    async def test_map_event_emits_text_chunk_for_subsequent_messages(self):
        """Should emit text chunk event for subsequent messages with same id.

        The first chunk (content-bearing) fires startMessage + startContentPart
        + the text chunk. The second chunk with the same id should emit only
        the text chunk event, not another start.
        """
        mapper = UiPathChatMessagesMapper("test-runtime", None)
        # First (content-bearing) chunk starts the message.
        first_chunk = AIMessageChunk(
            content="",
            id="msg-123",
            content_blocks=[{"type": "text", "text": "initial"}],
        )
        await mapper.map_event(first_chunk)

        # Second chunk with text content and the same id.
        second_chunk = AIMessageChunk(
            content="",
            id="msg-123",
            content_blocks=[{"type": "text", "text": "hello"}],
        )
        result = await mapper.map_event(second_chunk)

        assert result is not None
        assert len(result) == 1
        event = result[0]
        assert event.content_part is not None
        assert event.content_part.chunk is not None
        assert event.content_part.chunk.data == "hello"

    @pytest.mark.asyncio
    async def test_map_event_handles_raw_string_content(self):
        """Should handle raw string content on chunk.

        Uses a content-bearing first chunk to start the message; a subsequent
        chunk with raw string content should emit only the chunk event.
        """
        mapper = UiPathChatMessagesMapper("test-runtime", None)
        # First (content-bearing) chunk starts the message.
        first_chunk = AIMessageChunk(
            content="",
            id="msg-123",
            content_blocks=[{"type": "text", "text": "initial"}],
        )
        await mapper.map_event(first_chunk)

        # Second chunk with raw string content and the same id.
        second_chunk = AIMessageChunk(content="raw content", id="msg-123")
        result = await mapper.map_event(second_chunk)

        assert result is not None
        assert len(result) == 1
        event = result[0]
        assert event.content_part is not None
        assert event.content_part.chunk is not None
        assert event.content_part.chunk.data == "raw content"

    @pytest.mark.asyncio
    async def test_map_event_tracks_tool_call_to_message_mapping_in_storage(self):
        """Should track tool_call_id to ai_message_id mapping in storage."""
        storage = create_mock_storage()
        storage.get_value.return_value = {}
        mapper = UiPathChatMessagesMapper("test-runtime", storage)

        # First chunk starts the message with tool_calls
        first_chunk = AIMessageChunk(
            content="",
            id="msg-123",
            tool_calls=[{"id": "tool-1", "name": "test_tool", "args": {}}],
        )
        await mapper.map_event(first_chunk)

        # Last chunk triggers tool call start events
        last_chunk = AIMessageChunk(
            content="",
            id="msg-123",
        )
        object.__setattr__(last_chunk, "chunk_position", "last")
        await mapper.map_event(last_chunk)

        # Verify storage was called with the tool call mapping
        storage.set_value.assert_called()
        call_args = storage.set_value.call_args
        assert call_args[0][0] == "test-runtime"
        assert call_args[0][1] == "chat-event-mapper"
        assert call_args[0][2] == "tool_call_map"
        assert "tool-1" in call_args[0][3]
        assert call_args[0][3]["tool-1"] == "msg-123"

    @pytest.mark.asyncio
    async def test_map_event_emits_end_event_for_last_chunk_without_tool_calls(self):
        """Should emit end event for chunk with position 'last' when no tool calls."""
        mapper = UiPathChatMessagesMapper("test-runtime", None)
        # First chunk starts the message
        first_chunk = AIMessageChunk(content="", id="msg-123")
        await mapper.map_event(first_chunk)

        # Last chunk with no tool calls
        last_chunk = AIMessageChunk(content="", id="msg-123")
        object.__setattr__(last_chunk, "chunk_position", "last")

        result = await mapper.map_event(last_chunk)

        assert result is not None
        # Should have content part end event followed by message end event
        content_part_end_event = result[-2]
        assert content_part_end_event.content_part is not None
        assert content_part_end_event.content_part.end is not None
        assert content_part_end_event.end is None

        end_event = result[-1]
        assert end_event.end is not None
        assert end_event.content_part is None

    @pytest.mark.asyncio
    async def test_map_event_emits_tool_call_start_events_on_last_chunk(self):
        """Should emit tool call start events when chunk is last."""
        storage = create_mock_storage()
        storage.get_value.return_value = {}
        mapper = UiPathChatMessagesMapper("test-runtime", storage)

        # First chunk starts the message with tool_calls
        first_chunk = AIMessageChunk(
            content="",
            id="msg-123",
            tool_calls=[
                {"id": "tool-1", "name": "test_tool", "args": {"arg": "value"}}
            ],
        )
        await mapper.map_event(first_chunk)

        # Last chunk triggers tool call start events
        last_chunk = AIMessageChunk(
            content="",
            id="msg-123",
        )
        object.__setattr__(last_chunk, "chunk_position", "last")

        result = await mapper.map_event(last_chunk)

        assert result is not None
        # Find the tool call events - may have duplicates from accumulation
        tool_events = [e for e in result if e.tool_call is not None]
        assert len(tool_events) >= 1
        # Check that at least one has the expected tool call start
        tool_start_events = [
            e for e in tool_events if e.tool_call and e.tool_call.start is not None
        ]
        assert len(tool_start_events) >= 1
        tool_event = tool_start_events[0]
        assert tool_event.tool_call is not None
        assert tool_event.tool_call.tool_call_id == "tool-1"
        assert tool_event.tool_call.start is not None
        assert tool_event.tool_call.start.tool_name == "test_tool"

    @pytest.mark.asyncio
    async def test_map_event_hides_the_tool_calls_of_a_marked_stream(self) -> None:
        """The text streams and the message ends; the dropped tool call never starts."""
        storage = create_mock_storage()
        storage.get_value.return_value = {}
        mapper = UiPathChatMessagesMapper("test-runtime", storage)
        call = AIMessageChunk(
            content="",
            id="msg-123",
            tool_call_chunks=[
                {"name": "search", "args": '{"q": "x"}', "id": "tool-1", "index": 0}
            ],
        )
        last = AIMessageChunk(content="", id="msg-123")
        object.__setattr__(last, "chunk_position", "last")

        events = []
        for chunk in (
            AIMessageChunk(content="Let me check.", id="msg-123"),
            call,
            last,
        ):
            events.extend(await mapper.map_event(chunk, _MARKED) or [])

        assert not any(event.tool_call for event in events)
        assert events[-1].end is not None
        text = "".join(
            event.content_part.chunk.data or ""
            for event in events
            if event.content_part and event.content_part.chunk
        )
        assert text == "Let me check."
        storage.set_value.assert_not_called()

    @pytest.mark.asyncio
    async def test_map_event_hides_the_tool_calls_of_a_marked_message(self) -> None:
        """The same for a model that does not stream: the full message arrives once."""
        storage = create_mock_storage()
        mapper = UiPathChatMessagesMapper("test-runtime", storage)
        message = AIMessage(
            content="Let me check.",
            id="msg-123",
            tool_calls=[{"id": "tool-1", "name": "search", "args": {"q": "x"}}],
        )

        events = await mapper.map_event(message, _MARKED)

        assert events
        assert not any(event.tool_call for event in events)
        assert events[-1].end is not None
        storage.set_value.assert_not_called()

    @pytest.mark.asyncio
    async def test_map_event_handles_tool_message(self):
        """Should convert ToolMessage to tool call end event."""
        storage = create_mock_storage()
        # Pre-populate the tool call mapping in storage
        storage.get_value.return_value = {"tool-1": "msg-123"}
        mapper = UiPathChatMessagesMapper("test-runtime", storage)

        tool_msg = ToolMessage(
            content='{"result": "success"}',
            tool_call_id="tool-1",
        )

        result = await mapper.map_event(tool_msg)

        assert result is not None
        assert len(result) == 2  # tool call end event + message end event
        event = result[0]
        assert event.message_id == "msg-123"
        assert event.tool_call is not None
        assert event.tool_call.tool_call_id == "tool-1"
        assert event.tool_call.end is not None
        assert not event.tool_call.end.is_error
        assert event.tool_call.end.output == {"result": "success"}

    @pytest.mark.asyncio
    async def test_map_event_handles_tool_message_with_error(self):
        """Should convert ToolMessage with error status to appropriate tool call end event."""
        storage = create_mock_storage()
        # Pre-populate the tool call mapping in storage
        storage.get_value.return_value = {"tool-1": "msg-123"}
        mapper = UiPathChatMessagesMapper("test-runtime", storage)

        tool_msg = ToolMessage(
            content='{"exception": "Tool execution failed"}',
            tool_call_id="tool-1",
            status="error",
        )

        result = await mapper.map_event(tool_msg)

        assert result is not None
        assert len(result) == 2  # tool call end event + message end event
        event = result[0]
        assert event.message_id == "msg-123"
        assert event.tool_call is not None
        assert event.tool_call.tool_call_id == "tool-1"
        assert event.tool_call.end is not None
        assert event.tool_call.end.is_error
        assert event.tool_call.end.output == {"exception": "Tool execution failed"}

    @pytest.mark.asyncio
    async def test_map_event_cleans_up_tool_mapping_after_use(self):
        """Should remove tool_call_id from storage mapping after processing ToolMessage."""
        storage = create_mock_storage()
        storage.get_value.return_value = {"tool-1": "msg-123"}
        mapper = UiPathChatMessagesMapper("test-runtime", storage)

        tool_msg = ToolMessage(content="result", tool_call_id="tool-1")
        await mapper.map_event(tool_msg)

        # Verify storage was updated without the tool-1 key
        storage.set_value.assert_called()
        call_args = storage.set_value.call_args
        assert "tool-1" not in call_args[0][3]

    @pytest.mark.asyncio
    async def test_map_event_handles_tool_message_without_mapping(self):
        """Should handle ToolMessage when no mapping exists."""
        storage = create_mock_storage()
        storage.get_value.return_value = {}  # Empty mapping
        mapper = UiPathChatMessagesMapper("test-runtime", storage)
        tool_msg = ToolMessage(content="result", tool_call_id="unknown-tool")

        with patch("uipath_langchain.runtime.messages.logger") as mock_logger:
            result = await mapper.map_event(tool_msg)

            mock_logger.error.assert_called_once()
            assert result == []

    @pytest.mark.asyncio
    async def test_map_event_handles_tool_message_without_storage(self):
        """Should handle ToolMessage when no storage is configured."""
        mapper = UiPathChatMessagesMapper("test-runtime", None)
        tool_msg = ToolMessage(content="result", tool_call_id="tool-1")

        with patch("uipath_langchain.runtime.messages.logger") as mock_logger:
            result = await mapper.map_event(tool_msg)

            mock_logger.error.assert_called_once()
            assert result == []

    @pytest.mark.asyncio
    async def test_map_event_parses_json_tool_content(self):
        """Should parse JSON content in ToolMessage."""
        storage = create_mock_storage()
        storage.get_value.return_value = {"tool-1": "msg-123"}
        mapper = UiPathChatMessagesMapper("test-runtime", storage)

        tool_msg = ToolMessage(
            content='{"key": "value", "number": 42}',
            tool_call_id="tool-1",
        )

        result = await mapper.map_event(tool_msg)

        assert result is not None
        event = result[0]
        assert event.tool_call is not None
        assert event.tool_call.end is not None
        assert event.tool_call.end.output == {"key": "value", "number": 42}

    @pytest.mark.asyncio
    async def test_map_event_keeps_string_content_when_not_json(self):
        """Should keep string content when not valid JSON."""
        storage = create_mock_storage()
        storage.get_value.return_value = {"tool-1": "msg-123"}
        mapper = UiPathChatMessagesMapper("test-runtime", storage)

        tool_msg = ToolMessage(
            content="not json content",
            tool_call_id="tool-1",
        )

        result = await mapper.map_event(tool_msg)

        assert result is not None
        event = result[0]
        assert event.tool_call is not None
        assert event.tool_call.end is not None
        assert event.tool_call.end.output == "not json content"

    @pytest.mark.asyncio
    async def test_map_event_returns_none_for_system_message(self):
        """Should return None for SystemMessage."""
        mapper = UiPathChatMessagesMapper("test-runtime", None)
        msg = SystemMessage(content="system prompt")

        result = await mapper.map_event(msg)

        assert result is None

    @pytest.mark.asyncio
    async def test_map_event_returns_none_for_human_message(self):
        """Should return None for HumanMessage."""
        mapper = UiPathChatMessagesMapper("test-runtime", None)
        msg = HumanMessage(content="user input")

        result = await mapper.map_event(msg)

        assert result is None

    @pytest.mark.asyncio
    async def test_map_event_returns_empty_list_when_no_content_to_emit(self):
        """Should return empty list when chunk has no content to emit."""
        mapper = UiPathChatMessagesMapper("test-runtime", None)
        # First chunk starts the message
        first_chunk = AIMessageChunk(content="", id="msg-123")
        await mapper.map_event(first_chunk)

        # Empty subsequent chunk with no content blocks and no string content
        empty_chunk = AIMessageChunk(content="", id="msg-123")

        result = await mapper.map_event(empty_chunk)

        assert result == []

    @pytest.mark.asyncio
    async def test_map_event_emits_message_end_after_last_tool_result(self):
        """Should emit message end event after the last tool result for a message."""
        storage = create_mock_storage()
        # Two tool calls for the same message
        storage.get_value.side_effect = [
            {"tool-1": "msg-123", "tool-2": "msg-123"},  # First lookup
            {"tool-2": "msg-123"},  # After removing tool-1
        ]
        mapper = UiPathChatMessagesMapper("test-runtime", storage)

        # First tool result - not the last one
        tool_msg1 = ToolMessage(content="result1", tool_call_id="tool-1")
        result1 = await mapper.map_event(tool_msg1)

        # Should have tool call end but NOT message end
        assert result1 is not None
        assert len(result1) == 1  # Only tool call end
        assert result1[0].tool_call is not None
        assert result1[0].end is None

        # Second tool result - the last one
        storage.get_value.side_effect = [
            {"tool-2": "msg-123"},  # Lookup for tool-2
        ]
        tool_msg2 = ToolMessage(content="result2", tool_call_id="tool-2")
        result2 = await mapper.map_event(tool_msg2)

        # Should have both tool call end AND message end
        assert result2 is not None
        assert len(result2) == 2  # Tool call end + message end
        assert result2[0].tool_call is not None
        assert result2[1].end is not None


class TestMapLangChainMessagesToUiPathMessageData:
    """Tests for map_langchain_messages_to_uipath_message_data_list static method."""

    def test_converts_empty_messages_correctly(self):
        """Should return empty list when input messages list is empty."""
        result = (
            UiPathChatMessagesMapper.map_langchain_messages_to_uipath_message_data_list(
                []
            )
        )

        assert result == []

    def test_converts_human_message_to_user_role(self):
        """Should convert HumanMessage to user role message."""
        messages: list[AnyMessage] = [HumanMessage(content="Hello")]

        result = (
            UiPathChatMessagesMapper.map_langchain_messages_to_uipath_message_data_list(
                messages
            )
        )

        assert len(result) == 1
        assert result[0].role == "user"
        assert len(result[0].content_parts) == 1
        assert result[0].content_parts[0].mime_type == "text/plain"
        assert isinstance(result[0].content_parts[0].data, UiPathInlineValue)
        assert result[0].content_parts[0].data.inline == "Hello"

    def test_converts_ai_message_to_assistant_role(self):
        """Should convert AIMessage to assistant role message."""
        messages: list[AnyMessage] = [AIMessage(content="Hi there")]

        result = (
            UiPathChatMessagesMapper.map_langchain_messages_to_uipath_message_data_list(
                messages
            )
        )

        assert len(result) == 1
        assert result[0].role == "assistant"
        assert len(result[0].content_parts) == 1
        assert result[0].content_parts[0].mime_type == "text/markdown"
        assert isinstance(result[0].content_parts[0].data, UiPathInlineValue)
        assert result[0].content_parts[0].data.inline == "Hi there"

    def test_converts_ai_message_with_tool_calls(self):
        """Should include tool calls in converted AI message."""
        messages: list[AnyMessage] = [
            AIMessage(
                content="Let me search",
                tool_calls=[
                    {"name": "search", "args": {"query": "test"}, "id": "call1"}
                ],
            )
        ]

        result = (
            UiPathChatMessagesMapper.map_langchain_messages_to_uipath_message_data_list(
                messages, include_tool_results=False
            )
        )

        assert len(result) == 1
        assert result[0].role == "assistant"
        assert len(result[0].tool_calls) == 1
        assert result[0].tool_calls[0].name == "search"
        assert result[0].tool_calls[0].input == {"query": "test"}

    def test_includes_tool_results_when_enabled(self):
        """Should include tool results in tool calls when include_tool_results=True."""
        messages: list[AnyMessage] = [
            AIMessage(
                content="Using tool",
                tool_calls=[{"name": "test_tool", "args": {}, "id": "call1"}],
            ),
            ToolMessage(
                content='{"status": "success"}', tool_call_id="call1", status="success"
            ),
        ]

        result = (
            UiPathChatMessagesMapper.map_langchain_messages_to_uipath_message_data_list(
                messages, include_tool_results=True
            )
        )

        assert len(result) == 1  # Only AI message, tool message merged in
        assert result[0].role == "assistant"
        assert len(result[0].tool_calls) == 1
        assert result[0].tool_calls[0].result is not None
        assert result[0].tool_calls[0].result.output == {"status": "success"}
        assert result[0].tool_calls[0].result.is_error is False

    def test_excludes_tool_results_when_disabled(self):
        """Should exclude tool results when include_tool_results=False."""
        messages: list[AnyMessage] = [
            AIMessage(
                content="Using tool",
                tool_calls=[{"name": "test_tool", "args": {}, "id": "call1"}],
            ),
            ToolMessage(
                content='{"status": "success"}', tool_call_id="call1", status="success"
            ),
        ]

        result = (
            UiPathChatMessagesMapper.map_langchain_messages_to_uipath_message_data_list(
                messages, include_tool_results=False
            )
        )

        assert len(result) == 1
        assert result[0].role == "assistant"
        assert len(result[0].tool_calls) == 1
        # Tool call should not have result when include_tool_results=False
        assert result[0].tool_calls[0].result is None

    def test_handles_tool_error_status(self):
        """Should mark tool result as error when status is error."""
        messages: list[AnyMessage] = [
            AIMessage(
                content="Trying tool",
                tool_calls=[{"name": "failing_tool", "args": {}, "id": "call1"}],
            ),
            ToolMessage(content="Error occurred", tool_call_id="call1", status="error"),
        ]

        result = (
            UiPathChatMessagesMapper.map_langchain_messages_to_uipath_message_data_list(
                messages, include_tool_results=True
            )
        )

        assert len(result) == 1
        assert result[0].tool_calls[0].result is not None
        assert result[0].tool_calls[0].result.is_error is True
        assert result[0].tool_calls[0].result.output == "Error occurred"

    def test_parses_json_tool_results(self):
        """Should parse JSON string results back to dict."""
        messages: list[AnyMessage] = [
            AIMessage(
                content="Using tool",
                tool_calls=[{"name": "test_tool", "args": {}, "id": "call1"}],
            ),
            ToolMessage(
                content='{"data": [1, 2, 3], "count": 3}', tool_call_id="call1"
            ),
        ]

        result = (
            UiPathChatMessagesMapper.map_langchain_messages_to_uipath_message_data_list(
                messages, include_tool_results=True
            )
        )

        assert result[0].tool_calls[0].result is not None
        assert result[0].tool_calls[0].result.output == {"data": [1, 2, 3], "count": 3}

    def test_keeps_non_json_tool_results_as_string(self):
        """Should keep non-JSON results as strings."""
        messages: list[AnyMessage] = [
            AIMessage(
                content="Using tool",
                tool_calls=[{"name": "test_tool", "args": {}, "id": "call1"}],
            ),
            ToolMessage(content="plain text result", tool_call_id="call1"),
        ]

        result = (
            UiPathChatMessagesMapper.map_langchain_messages_to_uipath_message_data_list(
                messages, include_tool_results=True
            )
        )

        assert result[0].tool_calls[0].result is not None
        assert result[0].tool_calls[0].result.output == "plain text result"

    def test_handles_mixed_message_types(self):
        """Should handle conversation with mixed message types including tools."""
        messages: list[AnyMessage] = [
            HumanMessage(content="Hello"),
            AIMessage(content="Hi there"),
            HumanMessage(content="Search for data"),
            AIMessage(
                content="Let me search",
                tool_calls=[
                    {"name": "search_tool", "args": {"query": "data"}, "id": "call1"}
                ],
            ),
            ToolMessage(
                content='{"results": ["item1", "item2"]}', tool_call_id="call1"
            ),
            AIMessage(content="I found the data"),
        ]

        result = (
            UiPathChatMessagesMapper.map_langchain_messages_to_uipath_message_data_list(
                messages, include_tool_results=True
            )
        )

        # Should skip ToolMessages, only convert Human and AI messages
        assert len(result) == 5
        assert result[0].role == "user"
        assert result[1].role == "assistant"
        assert result[2].role == "user"
        assert result[3].role == "assistant"
        assert len(result[3].tool_calls) == 1
        assert result[3].tool_calls[0].result is not None
        assert result[4].role == "assistant"

    def test_handles_empty_message_list(self):
        """Should return empty list for empty input."""
        result = (
            UiPathChatMessagesMapper.map_langchain_messages_to_uipath_message_data_list(
                []
            )
        )

        assert result == []

    def test_handles_empty_content_messages(self):
        """Should handle messages with empty content."""
        messages: list[AnyMessage] = [
            HumanMessage(content=""),
            AIMessage(content=""),
        ]

        result = (
            UiPathChatMessagesMapper.map_langchain_messages_to_uipath_message_data_list(
                messages
            )
        )

        assert len(result) == 2
        # Empty content should result in no text content-parts
        assert len(result[0].content_parts) == 0
        assert len(result[1].content_parts) == 0

    def test_extracts_text_from_content_blocks(self):
        """Should extract text from complex content block structures."""
        messages: list[AnyMessage] = [
            HumanMessage(
                content=[
                    {"type": "text", "text": "first part"},
                    {"type": "text", "text": " second part"},
                ]
            )
        ]

        result = (
            UiPathChatMessagesMapper.map_langchain_messages_to_uipath_message_data_list(
                messages
            )
        )

        assert len(result) == 1
        assert len(result[0].content_parts) == 1
        assert isinstance(result[0].content_parts[0].data, UiPathInlineValue)
        assert result[0].content_parts[0].data.inline == "first part second part"


class TestMapLangChainAIMessageCitations:
    """Tests for citation extraction in _map_langchain_ai_message_to_uipath_message_data."""

    def test_ai_message_with_citation_tags_populates_citations(self):
        """AIMessage with inline citation tags should have citations populated and text cleaned."""
        messages: list[AnyMessage] = [
            AIMessage(
                content='Some fact<uip:cite title="Doc" url="https://doc.com" /> and more.'
            )
        ]

        result = (
            UiPathChatMessagesMapper.map_langchain_messages_to_uipath_message_data_list(
                messages
            )
        )

        assert len(result) == 1
        part = result[0].content_parts[0]
        assert isinstance(part.data, UiPathInlineValue)
        assert part.data.inline == "Some fact and more."
        assert len(part.citations) == 1
        # Point citation anchored right after "Some fact".
        assert part.citations[0].offset == 9
        assert part.citations[0].length == 0
        source = part.citations[0].sources[0]
        assert isinstance(source, UiPathConversationCitationSourceUrl)
        assert source.url == "https://doc.com"
        assert source.title == "Doc"

    def test_ai_message_without_citation_tags_has_empty_citations(self):
        """AIMessage without citation tags should have empty citations list."""
        messages: list[AnyMessage] = [AIMessage(content="Plain text response")]

        result = (
            UiPathChatMessagesMapper.map_langchain_messages_to_uipath_message_data_list(
                messages
            )
        )

        assert len(result) == 1
        part = result[0].content_parts[0]
        assert isinstance(part.data, UiPathInlineValue)
        assert part.data.inline == "Plain text response"
        assert part.citations == []

    def test_ai_message_with_media_citation(self):
        """AIMessage with reference/media citation tag should produce media source."""
        messages: list[AnyMessage] = [
            AIMessage(
                content='A finding<uip:cite title="Report.pdf" reference="https://r.com" page_number="3" />'
            )
        ]

        result = (
            UiPathChatMessagesMapper.map_langchain_messages_to_uipath_message_data_list(
                messages
            )
        )

        assert len(result) == 1
        part = result[0].content_parts[0]
        assert isinstance(part.data, UiPathInlineValue)
        assert part.data.inline == "A finding"
        assert len(part.citations) == 1
        source = part.citations[0].sources[0]
        assert isinstance(source, UiPathConversationCitationSourceMedia)
        assert source.download_url == "https://r.com"
        assert source.page_number == "3"


class TestMapAiMessageToEvents:
    """Tests for map_ai_message_to_events (full AIMessage, e.g. PII-masking enabled)."""

    @pytest.mark.asyncio
    async def test_returns_empty_list_for_ai_message_without_id(self):
        """Should return empty list when AIMessage has no id."""
        mapper = UiPathChatMessagesMapper("test-runtime", None)
        msg = AIMessage(content="hello", id=None)

        result = await mapper.map_event(msg)

        assert result == []

    @pytest.mark.asyncio
    async def test_returns_empty_list_for_duplicate_id(self):
        """Should ignore AIMessage with an already-seen id."""
        mapper = UiPathChatMessagesMapper("test-runtime", None)
        msg = AIMessage(content="hello", id="msg-1")

        await mapper.map_event(msg)
        result = await mapper.map_event(AIMessage(content="again", id="msg-1"))

        assert result == []

    @pytest.mark.asyncio
    async def test_routes_full_ai_message_not_chunk(self):
        """map_event should route AIMessage (not AIMessageChunk) to map_ai_message_to_events."""
        mapper = UiPathChatMessagesMapper("test-runtime", None)
        msg = AIMessage(content="hello", id="msg-1")

        result = await mapper.map_event(msg)

        # A proper AIMessage should be handled (not None), unlike HumanMessage
        assert result is not None

    @pytest.mark.asyncio
    async def test_emits_start_and_end_events(self):
        """Should emit message start and end events for simple text response."""
        mapper = UiPathChatMessagesMapper("test-runtime", None)
        msg = AIMessage(content="Hello world", id="msg-1")

        result = await mapper.map_event(msg)

        assert result is not None
        start_event = result[0]
        assert start_event.message_id == "msg-1"
        assert start_event.start is not None
        assert start_event.start.role == "assistant"
        assert start_event.content_part is not None
        assert start_event.content_part.start is not None

        content_part_end_event = result[-2]
        assert content_part_end_event.content_part is not None
        assert content_part_end_event.content_part.end is not None
        assert content_part_end_event.end is None

        end_event = result[-1]
        assert end_event.end is not None
        assert end_event.content_part is None

    @pytest.mark.asyncio
    async def test_emits_content_chunk_for_string_content(self):
        """Should emit text chunk events for plain string content."""
        mapper = UiPathChatMessagesMapper("test-runtime", None)
        msg = AIMessage(content="Hello!", id="msg-1")

        result = await mapper.map_event(msg)

        assert result is not None
        chunk_events = [
            e
            for e in result
            if e.content_part is not None and e.content_part.chunk is not None
        ]
        assert len(chunk_events) == 1
        event = chunk_events[0]
        assert event.content_part is not None
        assert event.content_part.chunk is not None
        assert event.content_part.chunk.data == "Hello!"

    @pytest.mark.asyncio
    async def test_emits_content_chunk_for_list_content(self):
        """Should emit text chunk events when content is list[dict] (PII-masking format)."""
        mapper = UiPathChatMessagesMapper("test-runtime", None)
        msg = AIMessage(
            content=[{"type": "text", "text": "Hello Maxwell!"}],
            id="msg-1",
        )

        result = await mapper.map_event(msg)

        assert result is not None
        chunk_events = [
            e
            for e in result
            if e.content_part is not None and e.content_part.chunk is not None
        ]
        assert len(chunk_events) == 1
        event = chunk_events[0]
        assert event.content_part is not None
        assert event.content_part.chunk is not None
        assert event.content_part.chunk.data == "Hello Maxwell!"

    @pytest.mark.asyncio
    async def test_emits_no_chunk_for_empty_content(self):
        """Should emit only start and end events when content is empty."""
        mapper = UiPathChatMessagesMapper("test-runtime", None)
        msg = AIMessage(content="", id="msg-1")

        result = await mapper.map_event(msg)

        assert result is not None
        chunk_events = [
            e
            for e in result
            if e.content_part is not None and e.content_part.chunk is not None
        ]
        assert len(chunk_events) == 0
        # Still has start and end
        assert result[0].start is not None
        assert result[-1].end is not None

    @pytest.mark.asyncio
    async def test_no_end_event_when_has_tool_calls(self):
        """Should not emit message end event when tool calls are present."""
        storage = create_mock_storage()
        storage.get_value.return_value = {}
        mapper = UiPathChatMessagesMapper("test-runtime", storage)
        msg = AIMessage(
            content="",
            id="msg-1",
            tool_calls=[{"id": "tool-1", "name": "search", "args": {}}],
        )

        result = await mapper.map_event(msg)

        assert result is not None
        end_events = [e for e in result if e.end is not None]
        assert len(end_events) == 0

    @pytest.mark.asyncio
    async def test_emits_tool_call_start_events_when_has_tool_calls(self):
        """Should emit tool call start events for each tool call."""
        storage = create_mock_storage()
        storage.get_value.return_value = {}
        mapper = UiPathChatMessagesMapper("test-runtime", storage)
        msg = AIMessage(
            content="",
            id="msg-1",
            tool_calls=[{"id": "tool-1", "name": "search", "args": {"query": "cats"}}],
        )

        result = await mapper.map_event(msg)

        assert result is not None
        tool_start_events = [
            e
            for e in result
            if e.tool_call is not None and e.tool_call.start is not None
        ]
        assert len(tool_start_events) == 1
        tool_event = tool_start_events[0]
        assert tool_event.tool_call is not None
        assert tool_event.tool_call.start is not None
        assert tool_event.tool_call.tool_call_id == "tool-1"
        assert tool_event.tool_call.start.tool_name == "search"
        assert tool_event.tool_call.start.input == {"query": "cats"}

    @pytest.mark.asyncio
    async def test_stores_tool_call_to_message_id_mapping(self):
        """Should persist tool_call_id -> message_id mapping in storage."""
        storage = create_mock_storage()
        storage.get_value.return_value = {}
        mapper = UiPathChatMessagesMapper("test-runtime", storage)
        msg = AIMessage(
            content="",
            id="msg-1",
            tool_calls=[{"id": "tool-1", "name": "search", "args": {}}],
        )

        await mapper.map_event(msg)

        storage.set_value.assert_called()
        call_args = storage.set_value.call_args[0]
        assert call_args[2] == "tool_call_map"
        assert call_args[3] == {"tool-1": "msg-1"}

    @pytest.mark.asyncio
    async def test_tracks_seen_message_id(self):
        """Should add message id to seen_message_ids."""
        mapper = UiPathChatMessagesMapper("test-runtime", None)
        msg = AIMessage(content="hi", id="msg-42")

        await mapper.map_event(msg)

        assert "msg-42" in mapper.seen_message_ids

    @pytest.mark.asyncio
    async def test_processes_citations_in_content(self):
        """Should strip citation tags, emit cleaned text, and emit a citation-only chunk."""
        mapper = UiPathChatMessagesMapper("test-runtime", None)
        msg = AIMessage(
            content='Some fact<uip:cite title="Doc" url="https://doc.com" /> and more.',
            id="msg-1",
        )

        result = await mapper.map_event(msg)

        assert result is not None
        chunk_events = [
            e
            for e in result
            if e.content_part is not None and e.content_part.chunk is not None
        ]
        texts: list[str] = []
        for e in chunk_events:
            assert e.content_part is not None
            assert e.content_part.chunk is not None
            if e.content_part.chunk.data is not None:
                texts.append(e.content_part.chunk.data)
        full_text = "".join(texts)
        assert "uip:cite" not in full_text
        assert "Some fact" in full_text

        # The citation is emitted as its own chunk with no data (point citation).
        citation_chunk = next(
            e
            for e in chunk_events
            if e.content_part is not None
            and e.content_part.chunk is not None
            and e.content_part.chunk.citation is not None
        )
        assert citation_chunk.content_part is not None
        assert citation_chunk.content_part.chunk is not None
        assert citation_chunk.content_part.chunk.data is None
        citation_event = citation_chunk.content_part.chunk.citation
        assert citation_event is not None
        assert citation_event.end is not None
        assert len(citation_event.end.sources) == 1
        source = citation_event.end.sources[0]
        assert isinstance(source, UiPathConversationCitationSourceUrl)
        assert source.url == "https://doc.com"
        assert source.title == "Doc"

    @pytest.mark.asyncio
    async def test_pii_masked_response_full_flow(self):
        """End-to-end: PII-masked response arrives as single AIMessage with list content."""
        mapper = UiPathChatMessagesMapper("test-runtime", None)
        # Simulates the format returned by LLM-gateway with PII masking enabled
        msg = AIMessage(
            content=[
                {
                    "type": "text",
                    "text": "Hello! Here's what I can do:\n\n1. **Web Search**\n2. **File Analysis**",
                }
            ],
            id="lc_run--019cbfe6-36b4-71d3-9988-d83569e6ffda-0",
        )

        result = await mapper.map_event(msg)

        assert result is not None
        assert result[0].start is not None
        assert result[0].start.role == "assistant"
        chunk_events = [
            e
            for e in result
            if e.content_part is not None and e.content_part.chunk is not None
        ]
        assert len(chunk_events) >= 1
        texts: list[str] = []
        for e in chunk_events:
            assert e.content_part is not None
            assert e.content_part.chunk is not None
            assert e.content_part.chunk.data is not None
            texts.append(e.content_part.chunk.data)
        full_text = "".join(texts)
        assert "Hello!" in full_text
        assert result[-1].end is not None


class TestToolCallConfirmation:
    """Tests for requireConfirmation flag on startToolCall events."""

    @pytest.mark.asyncio
    async def test_confirmation_tool_has_requires_confirmation_metadata(self):
        """startToolCall for confirmation tools includes requiresConfirmation in metadata."""
        storage = create_mock_storage()
        storage.get_value.return_value = {}
        mapper = UiPathChatMessagesMapper("test-runtime", storage)
        mapper.tools_requiring_confirmation = {"confirm_tool": {}}

        first_chunk = AIMessageChunk(
            content="",
            id="msg-1",
            tool_calls=[{"id": "tc-1", "name": "confirm_tool", "args": {"x": 1}}],
        )
        await mapper.map_event(first_chunk)

        last_chunk = AIMessageChunk(content="", id="msg-1")
        object.__setattr__(last_chunk, "chunk_position", "last")
        result = await mapper.map_event(last_chunk)

        assert result is not None
        tool_start_events = [
            e
            for e in result
            if e.tool_call is not None and e.tool_call.start is not None
        ]
        assert len(tool_start_events) >= 1
        event = tool_start_events[0]
        assert event.tool_call is not None
        assert event.tool_call.start is not None
        assert event.tool_call.start.tool_name == "confirm_tool"
        assert event.tool_call.start.require_confirmation is True

    @pytest.mark.asyncio
    async def test_normal_tool_has_no_confirmation_metadata(self):
        """startToolCall for normal tools has no metadata."""
        storage = create_mock_storage()
        storage.get_value.return_value = {}
        mapper = UiPathChatMessagesMapper("test-runtime", storage)
        mapper.tools_requiring_confirmation = {"other_tool": {}}

        first_chunk = AIMessageChunk(
            content="",
            id="msg-2",
            tool_calls=[{"id": "tc-2", "name": "normal_tool", "args": {}}],
        )
        await mapper.map_event(first_chunk)

        last_chunk = AIMessageChunk(content="", id="msg-2")
        object.__setattr__(last_chunk, "chunk_position", "last")
        result = await mapper.map_event(last_chunk)

        assert result is not None
        tool_start_events = [
            e
            for e in result
            if e.tool_call is not None and e.tool_call.start is not None
        ]
        assert len(tool_start_events) >= 1
        event = tool_start_events[0]
        assert event.tool_call is not None
        assert event.tool_call.start is not None
        assert event.tool_call.start.require_confirmation is None

    @pytest.mark.asyncio
    async def test_mixed_tools_only_confirmation_has_metadata(self):
        """In mixed tool calls, only confirmation tools get the metadata flag."""
        storage = create_mock_storage()
        storage.get_value.return_value = {}
        mapper = UiPathChatMessagesMapper("test-runtime", storage)
        mapper.tools_requiring_confirmation = {"confirm_tool": {}}

        first_chunk = AIMessageChunk(
            content="",
            id="msg-4",
            tool_calls=[
                {"id": "tc-normal", "name": "normal_tool", "args": {"a": 1}},
                {"id": "tc-confirm", "name": "confirm_tool", "args": {"b": 2}},
            ],
        )
        await mapper.map_event(first_chunk)

        last_chunk = AIMessageChunk(content="", id="msg-4")
        object.__setattr__(last_chunk, "chunk_position", "last")
        result = await mapper.map_event(last_chunk)

        assert result is not None
        tool_starts = {}
        for e in result:
            tc = e.tool_call
            if tc is not None and tc.start is not None:
                tool_starts[tc.start.tool_name] = tc.start
        assert "normal_tool" in tool_starts
        assert "confirm_tool" in tool_starts
        assert tool_starts["normal_tool"].require_confirmation is None
        assert tool_starts["confirm_tool"].require_confirmation is True


class TestExecutingToolCallEmission:
    """Tests for executingToolCall event emission from MessageMapper."""

    @pytest.mark.asyncio
    async def test_emits_executing_for_normal_tool(self):
        """Should emit executingToolCall for a server tool without confirmation or client-side marker."""
        storage = create_mock_storage()
        storage.get_value.return_value = {}
        mapper = UiPathChatMessagesMapper("test-runtime", storage)

        first_chunk = AIMessageChunk(
            content="",
            id="msg-1",
            tool_calls=[{"id": "tc-1", "name": "server_tool", "args": {"x": 1}}],
        )
        await mapper.map_event(first_chunk)

        last_chunk = AIMessageChunk(content="", id="msg-1")
        object.__setattr__(last_chunk, "chunk_position", "last")
        result = await mapper.map_event(last_chunk)

        assert result is not None
        executing_events = [
            e
            for e in result
            if e.tool_call is not None and e.tool_call.executing is not None
        ]
        assert len(executing_events) == 1
        assert executing_events[0].tool_call is not None
        assert executing_events[0].tool_call.executing is not None
        assert executing_events[0].tool_call.executing.input == {"x": 1}

    @pytest.mark.asyncio
    async def test_no_executing_for_confirmation_tool(self):
        """Should NOT emit executingToolCall for a tool that requires confirmation."""
        storage = create_mock_storage()
        storage.get_value.return_value = {}
        mapper = UiPathChatMessagesMapper("test-runtime", storage)
        mapper.tools_requiring_confirmation = {"confirm_tool": {}}

        first_chunk = AIMessageChunk(
            content="",
            id="msg-1",
            tool_calls=[{"id": "tc-1", "name": "confirm_tool", "args": {}}],
        )
        await mapper.map_event(first_chunk)

        last_chunk = AIMessageChunk(content="", id="msg-1")
        object.__setattr__(last_chunk, "chunk_position", "last")
        result = await mapper.map_event(last_chunk)

        assert result is not None
        executing_events = [
            e
            for e in result
            if e.tool_call is not None and e.tool_call.executing is not None
        ]
        assert len(executing_events) == 0

    @pytest.mark.asyncio
    async def test_emits_executing_for_client_side_tool(self):
        """Should emit executingToolCall for a client-side tool without confirmation."""
        storage = create_mock_storage()
        storage.get_value.return_value = {}
        mapper = UiPathChatMessagesMapper("test-runtime", storage)
        mapper.client_side_tools = {
            "client_tool": {"input_schema": None, "output_schema": {"type": "object"}}
        }

        first_chunk = AIMessageChunk(
            content="",
            id="msg-1",
            tool_calls=[
                {"id": "tc-1", "name": "client_tool", "args": {"title": "Avatar"}}
            ],
        )
        await mapper.map_event(first_chunk)

        last_chunk = AIMessageChunk(content="", id="msg-1")
        object.__setattr__(last_chunk, "chunk_position", "last")
        result = await mapper.map_event(last_chunk)

        assert result is not None
        executing_events = [
            e
            for e in result
            if e.tool_call is not None and e.tool_call.executing is not None
        ]
        assert len(executing_events) == 1
        assert executing_events[0].tool_call is not None
        assert executing_events[0].tool_call.executing is not None
        assert executing_events[0].tool_call.executing.input == {"title": "Avatar"}


class TestClientSideToolEndSuppression:
    """Tests for suppressing endToolCall for client-side tools."""

    @pytest.mark.asyncio
    async def test_client_side_tool_suppresses_end_event(self):
        """ToolMessage with IS_CONVERSATIONAL_CLIENT_SIDE_TOOL should NOT emit endToolCall."""
        storage = create_mock_storage()
        storage.get_value.return_value = {"tool-1": "msg-123"}
        mapper = UiPathChatMessagesMapper("test-runtime", storage)

        tool_msg = ToolMessage(
            content='{"rating": 9}',
            tool_call_id="tool-1",
            response_metadata={"uipath_client_tool": True},
        )

        result = await mapper.map_event(tool_msg)

        assert result is not None
        tool_end_events = [
            e for e in result if e.tool_call is not None and e.tool_call.end is not None
        ]
        assert len(tool_end_events) == 0

    @pytest.mark.asyncio
    async def test_client_side_tool_still_emits_message_end(self):
        """ToolMessage with IS_CONVERSATIONAL_CLIENT_SIDE_TOOL should still emit message end when it's the last tool."""
        storage = create_mock_storage()
        storage.get_value.return_value = {"tool-1": "msg-123"}
        mapper = UiPathChatMessagesMapper("test-runtime", storage)

        tool_msg = ToolMessage(
            content='{"rating": 9}',
            tool_call_id="tool-1",
            response_metadata={"uipath_client_tool": True},
        )

        result = await mapper.map_event(tool_msg)

        assert result is not None
        message_end_events = [e for e in result if e.end is not None]
        assert len(message_end_events) == 1

    @pytest.mark.asyncio
    async def test_normal_tool_emits_end_event(self):
        """ToolMessage without IS_CONVERSATIONAL_CLIENT_SIDE_TOOL should emit endToolCall normally."""
        storage = create_mock_storage()
        storage.get_value.return_value = {"tool-1": "msg-123"}
        mapper = UiPathChatMessagesMapper("test-runtime", storage)

        tool_msg = ToolMessage(
            content='{"result": "success"}',
            tool_call_id="tool-1",
        )

        result = await mapper.map_event(tool_msg)

        assert result is not None
        tool_end_events = [
            e for e in result if e.tool_call is not None and e.tool_call.end is not None
        ]
        assert len(tool_end_events) == 1


class TestEnvelopeOnlyChunkSkip:
    """OpenAI's Responses API emits a `response.created` frame first, carrying a
    `resp_...` id and no content. LangChain then streams actual content chunks
    under a different id (the run id `lc_run--...`). The mapper must skip that
    envelope chunk so we don't fire a phantom `startMessage` for the `resp_...`
    id and then a second `startMessage` for the run id."""

    @pytest.mark.asyncio
    async def test_envelope_chunk_emits_no_events(self):
        storage = create_mock_storage()
        storage.get_value.return_value = {}
        mapper = UiPathChatMessagesMapper("test-runtime", storage)

        envelope = AIMessageChunk(content="", id="resp_01env")
        result = await mapper.map_event(envelope)

        assert result == []
        assert "resp_01env" not in mapper.seen_message_ids

    @pytest.mark.asyncio
    async def test_content_chunk_after_envelope_fires_single_start(self):
        storage = create_mock_storage()
        storage.get_value.return_value = {}
        mapper = UiPathChatMessagesMapper("test-runtime", storage)

        # Envelope frame (Responses API `response.created`) — should be skipped.
        envelope = AIMessageChunk(content="", id="resp_01env")
        envelope_events = await mapper.map_event(envelope)
        assert envelope_events == []

        # LangChain then streams under a different id (the run id).
        content_chunk = AIMessageChunk(content="Hi", id="lc_run--abc")
        content_events = await mapper.map_event(content_chunk)

        # Exactly one startMessage event should be emitted, for the run id.
        start_events = [e for e in (content_events or []) if e.start is not None]
        assert len(start_events) == 1
        assert content_events is not None
        assert start_events[0].message_id == "lc_run--abc"

    @pytest.mark.asyncio
    async def test_truly_empty_last_chunk_still_starts_and_ends(self):
        """When a stream produces only a single empty chunk marked
        `chunk_position="last"` (e.g. a refusal with no text), the mapper must
        NOT drop it — the chat UI still needs start + end events to close out
        the turn."""
        storage = create_mock_storage()
        storage.get_value.return_value = {}
        mapper = UiPathChatMessagesMapper("test-runtime", storage)

        empty_last = AIMessageChunk(content="", id="msg-empty")
        object.__setattr__(empty_last, "chunk_position", "last")

        result = await mapper.map_event(empty_last)
        assert result is not None

        # Should have fired start events AND a message_end (single-chunk turn).
        start_events = [e for e in result if e.start is not None]
        end_events = [e for e in result if e.end is not None and e.content_part is None]
        assert len(start_events) == 1
        assert len(end_events) == 1
