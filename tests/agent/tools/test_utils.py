"""Tests for tools/utils.py module."""

import re

import pytest
from langchain_core.runnables.config import RunnableConfig
from langgraph.constants import TAG_NOSTREAM
from pydantic import BaseModel

from uipath_langchain.agent.tools.utils import (
    config_without_streaming,
    sanitize_dict_for_serialization,
    sanitize_tool_name,
    to_replayable_tool_name,
    unknown_tool_message,
)


def test_unknown_tool_message_does_not_list_tools() -> None:
    message = unknown_tool_message("foo", "c1")

    assert message.content == (
        "Error: foo is not a valid tool. Call only the tools you were given."
    )
    assert (message.tool_call_id, message.name, message.status) == (
        "c1",
        "foo",
        "error",
    )


class MockEnumLike:
    """Mock class that simulates an enum-like object with a value attribute."""

    def __init__(self, value):
        self.value = value

    def __repr__(self):
        return f"<Send as.KEY_0: '{self.value}'>"


class MockPydanticModel(BaseModel):
    """Mock Pydantic model for testing."""

    name: str
    value: int


class TestSanitizeToolName:
    """Test cases for sanitize_tool_name function."""

    def test_basic_sanitization(self):
        """Test basic tool name sanitization."""
        result = sanitize_tool_name("test_tool")
        assert result == "test_tool"

    def test_whitespace_replacement(self):
        """Test that whitespaces are replaced with underscores."""
        result = sanitize_tool_name("test tool name")
        assert result == "test_tool_name"

    def test_special_character_removal(self):
        """Test that special characters are removed."""
        result = sanitize_tool_name("test@tool#name!")
        assert result == "testtoolname"

    def test_length_truncation(self):
        """Test that long names are truncated to 64 characters."""
        long_name = "a" * 100
        result = sanitize_tool_name(long_name)
        assert len(result) == 64
        assert result == "a" * 64

    @pytest.mark.parametrize(
        "name,expected",
        [
            ("2nd Salesforce Lookup", "_2nd_Salesforce_Lookup"),
            ("-lookup", "_-lookup"),
            ("!2nd lookup", "_2nd_lookup"),
            ("Search-by-id", "Search-by-id"),
            ("_2nd_Salesforce_Lookup", "_2nd_Salesforce_Lookup"),
            ("!", ""),
        ],
    )
    def test_leading_character(self, name: str, expected: str) -> None:
        sanitized = sanitize_tool_name(name)
        assert sanitized == expected
        assert sanitize_tool_name(sanitized) == sanitized

    def test_prefix_counts_toward_length_cap(self) -> None:
        assert sanitize_tool_name("2" + "a" * 63) == "_2" + "a" * 62


class TestSanitizeDictForSerialization:
    """Test cases for sanitize_dict_for_serialization function."""

    def test_regular_values_unchanged(self):
        """Test that regular values pass through unchanged."""
        input_dict = {
            "string": "test",
            "int": 42,
            "float": 3.14,
            "bool": True,
            "none": None,
        }
        result = sanitize_dict_for_serialization(input_dict)
        assert result == input_dict

    def test_pydantic_model_conversion(self):
        """Test that Pydantic models are converted to dicts."""
        model = MockPydanticModel(name="test", value=42)
        input_dict = {"model": model}

        result = sanitize_dict_for_serialization(input_dict)

        assert result["model"] == {"name": "test", "value": 42}

    def test_enum_like_object_conversion(self):
        """Test that enum-like objects with value attribute are converted."""
        enum_obj = MockEnumLike("bot")
        input_dict = {"enum": enum_obj}

        result = sanitize_dict_for_serialization(input_dict)

        assert result["enum"] == "bot"

    def test_list_with_pydantic_models(self):
        """Test that lists containing Pydantic models are handled."""
        models = [
            MockPydanticModel(name="first", value=1),
            MockPydanticModel(name="second", value=2),
        ]
        input_dict = {"models": models}

        result = sanitize_dict_for_serialization(input_dict)

        expected = [
            {"name": "first", "value": 1},
            {"name": "second", "value": 2},
        ]
        assert result["models"] == expected

    def test_list_with_enum_like_objects(self):
        """Test that lists with enum-like objects are handled."""
        enum_objects = [MockEnumLike("bot"), MockEnumLike("user")]
        input_dict = {"enums": enum_objects}

        result = sanitize_dict_for_serialization(input_dict)

        assert result["enums"] == ["bot", "user"]

    def test_object_without_value_attribute(self):
        """Test that objects without value attribute pass through unchanged."""

        class NoValueObject:
            def __init__(self):
                self.other_attr = "test"

        obj = NoValueObject()
        input_dict = {"obj": obj}

        result = sanitize_dict_for_serialization(input_dict)

        assert result["obj"] is obj


class TestConfigWithoutStreaming:
    """Ensures TAG_NOSTREAM is injected into the runnable config so LangGraph
    skips the LLM call's tokens in the messages stream."""

    def test_adds_nostream_tag_to_empty_config(self) -> None:
        result = config_without_streaming(None)
        assert TAG_NOSTREAM in result["tags"]

    def test_adds_nostream_tag_to_existing_config(self) -> None:
        config: RunnableConfig = {"tags": ["existing_tag"]}
        result = config_without_streaming(config)
        assert "existing_tag" in result["tags"]
        assert TAG_NOSTREAM in result["tags"]

    def test_preserves_other_config_keys(self) -> None:
        config: RunnableConfig = {"metadata": {"key": "value"}, "tags": ["t"]}
        result = config_without_streaming(config)
        assert result["metadata"] == {"key": "value"}
        assert TAG_NOSTREAM in result["tags"]

    def test_handles_config_without_tags(self) -> None:
        config: RunnableConfig = {"metadata": {"key": "value"}}
        result = config_without_streaming(config)
        assert result["tags"] == [TAG_NOSTREAM]


class TestToReplayableToolName:
    """Test cases for to_replayable_tool_name function."""

    @pytest.mark.parametrize(
        "name,expected",
        [
            ("\u691c\u7d22", "unknown_tool"),
            ("!!!", "unknown_tool"),
            ("", "unknown_tool"),
            ("Slack Notifier", "Slack_Notifier"),
            ("ok_name", "ok_name"),
            ("2nd lookup", "_2nd_lookup"),
        ],
    )
    def test_to_replayable_tool_name(self, name: str, expected: str) -> None:
        assert to_replayable_tool_name(name) == expected

    @pytest.mark.parametrize(
        "name,avoid,expected",
        [
            ("get weather", frozenset({"get_weather"}), "unknown_tool"),
            ("\u691c\u7d22", frozenset({"unknown_tool"}), "unknown_tool_2"),
            (
                "get weather",
                frozenset({"get_weather", "unknown_tool", "unknown_tool_2"}),
                "unknown_tool_3",
            ),
            ("Slack Notifier", frozenset({"get_weather"}), "Slack_Notifier"),
        ],
    )
    def test_avoids_given_names(
        self, name: str, avoid: frozenset[str], expected: str
    ) -> None:
        result = to_replayable_tool_name(name, avoid)

        assert result == expected
        assert re.fullmatch(r"[a-zA-Z_][a-zA-Z0-9_-]{0,63}", result)
