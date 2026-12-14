from langchain.messages import AIMessage, ToolCall
from langchain_core.messages.content import ContentBlock, create_tool_call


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
        # Keep the calls whose arguments could not be parsed: the provider
        # integrations replay them, and the graph answers them with a tool error.
        invalid_tool_calls=list(message.invalid_tool_calls),
        additional_kwargs=dict(message.additional_kwargs),
        response_metadata=response_metadata,
        usage_metadata=message.usage_metadata,
        id=message.id,
    )
