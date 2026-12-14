from collections.abc import Sequence
from typing import Any

from langchain.messages import AIMessage, ToolCall
from langchain_core.messages.content import ContentBlock, create_tool_call

GEMINI_ORIGINAL_ARGS = "__uipath_gemini_original_args__"


def has_gemini_call_signature(message: AIMessage) -> bool:
    """Check both signature formats supported by the Gemini adapter."""
    if message.additional_kwargs.get("__gemini_function_call_thought_signatures__"):
        return True
    return isinstance(message.content, list) and any(
        isinstance(block, dict) and block.get("type") == "function_call_signature"
        for block in message.content
    )


def json_values_equal(left: object, right: object) -> bool:
    """Compare nested JSON values without treating true as 1 or false as 0."""
    if left is right:
        return True
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(
            json_values_equal(value, right[key]) for key, value in left.items()
        )
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(
            json_values_equal(a, b) for a, b in zip(left, right, strict=True)
        )
    if isinstance(left, bool) != isinstance(right, bool):
        return False
    return left == right


def review_values_equal(message: AIMessage | None, left: object, right: object) -> bool:
    """Preserve JSON types for Gemini replay while keeping other reviews unchanged."""
    if message is not None and (
        GEMINI_ORIGINAL_ARGS in message.additional_kwargs
        or has_gemini_call_signature(message)
    ):
        return json_values_equal(left, right)
    return left == right


def tool_call_metadata(
    message: AIMessage, tool_calls: Sequence[ToolCall]
) -> dict[str, Any]:
    """Keep replay arguments only for calls left untouched by a guardrail edit."""
    kwargs = dict(message.additional_kwargs)
    # Gemini keeps a raw copy of the last call even without static bindings.
    if "function_call" in kwargs and not review_values_equal(
        message, list(tool_calls), message.tool_calls
    ):
        kwargs.pop("function_call")
    originals = kwargs.pop(GEMINI_ORIGINAL_ARGS, None)
    if originals:
        previous = {call["id"]: call for call in message.tool_calls}
        unchanged = {
            call["id"]: originals[call["id"]]
            for call in tool_calls
            if call["id"] in originals
            and json_values_equal(call, previous.get(call["id"]))
        }
        if unchanged:
            kwargs[GEMINI_ORIGINAL_ARGS] = unchanged
    return kwargs


def replace_tool_calls(message: AIMessage, tool_calls: list[ToolCall]) -> AIMessage:
    """Replace tool calls in an AIMessage with new tool calls. This overwrites the entire list of tool calls.

    Args:
        message: The original AIMessage containing tool calls.
        tool_calls: The new list of ToolCall objects to replace the existing ones.

    Returns:
        A new AIMessage with the updated tool calls.
    """

    response_metadata = {
        **(message.response_metadata or {}),
        "output_version": "v1",  # we have to set this otherwise anthropic clients do not denormalize
    }

    # AIMessage rejects a tool call whose args is not a dict. A call with no
    # arguments can reach us as None, so treat that as "no arguments".
    tool_calls = [
        tool_call if tool_call["args"] is not None else {**tool_call, "args": {}}
        for tool_call in tool_calls
    ]

    # ToolCall from langchain.messages is not the same type as ToolCall from langchain_core.messages.content
    # they are both TypedDicts with the same fields, so it would be possible to just cast, but it's safer to map
    tool_call_blocks = [
        create_tool_call(
            name=tool_call["name"], args=tool_call["args"], id=tool_call["id"]
        )
        for tool_call in tool_calls
    ]

    content_blocks: list[ContentBlock] = [
        block for block in message.content_blocks if block["type"] != "tool_call"
    ]

    content_blocks.extend(tool_call_blocks)

    return AIMessage(
        content_blocks=content_blocks,
        tool_calls=tool_calls,
        additional_kwargs=tool_call_metadata(message, tool_calls),
        response_metadata=response_metadata,
        usage_metadata=message.usage_metadata,
        id=message.id,
    )
