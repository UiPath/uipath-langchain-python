"""Shared utilities for guardrail middlewares."""

import difflib
import re
from copy import deepcopy
from typing import Any

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langgraph.prebuilt.tool_node import ToolCallRequest
from langgraph.types import Command
from uipath.platform.guardrails.decorators._exceptions import GuardrailBlockException
from uipath.runtime.errors import UiPathErrorCategory

from uipath_langchain.agent.exceptions import AgentRuntimeError, AgentRuntimeErrorCode


def convert_block_exception(exc: GuardrailBlockException) -> AgentRuntimeError:
    """Convert a :class:`GuardrailBlockException` to :class:`AgentRuntimeError`."""
    return AgentRuntimeError(
        code=AgentRuntimeErrorCode.TERMINATION_GUARDRAIL_VIOLATION,
        title=exc.title,
        detail=exc.detail,
        category=UiPathErrorCategory.USER,
    )


def sanitize_tool_name(name: str) -> str:
    """Sanitize tool name for LLM compatibility (alphanumeric, underscore, hyphen only, max 64 chars)."""
    trim_whitespaces = "_".join(name.split())
    sanitized_tool_name = re.sub(r"[^a-zA-Z0-9_-]", "", trim_whitespaces)
    sanitized_tool_name = sanitized_tool_name[:64]
    return sanitized_tool_name


def create_modified_tool_request(
    request: ToolCallRequest,
    modified_args: str | dict[str, Any],
) -> ToolCallRequest:
    """Create a new ToolCallRequest with modified args."""
    from dataclasses import replace

    modified_tool_call = deepcopy(request.tool_call)
    modified_tool_call["args"] = modified_args  # type: ignore[typeddict-item]

    try:
        return replace(request, tool_call=modified_tool_call)
    except (TypeError, AttributeError):
        return ToolCallRequest(
            tool_call=modified_tool_call,
            tool=request.tool,
            state=request.state,
            runtime=request.runtime,
        )


def create_modified_tool_result(
    result: ToolMessage | Command[Any],
    modified_output: dict[str, Any] | str,
) -> ToolMessage | Command[Any]:
    """Create a new ToolMessage or Command with modified output."""
    import json

    original_content = None
    if isinstance(result, Command):
        update = result.update if hasattr(result, "update") else {}
        messages = update.get("messages", []) if isinstance(update, dict) else []
        if messages and isinstance(messages[0], ToolMessage):
            original_content = messages[0].content
    elif isinstance(result, ToolMessage):
        original_content = result.content

    if isinstance(modified_output, dict):
        if (
            isinstance(original_content, str)
            and len(modified_output) == 1
            and "output" in modified_output
            and isinstance(modified_output["output"], str)
        ):
            formatted_output = modified_output["output"]
        else:
            formatted_output = json.dumps(modified_output)
    else:
        formatted_output = modified_output

    if isinstance(result, Command):
        update = result.update if hasattr(result, "update") else {}
        messages = update.get("messages", []) if isinstance(update, dict) else []
        if messages and isinstance(messages[0], ToolMessage):
            modified_message = deepcopy(messages[0])
            modified_message.content = formatted_output
            new_update: dict[str, Any] = (
                dict(deepcopy(update)) if isinstance(update, dict) else {}
            )
            new_update["messages"] = [modified_message]
            return Command(update=new_update)
        return result
    elif isinstance(result, ToolMessage):
        modified_message = deepcopy(result)
        modified_message.content = formatted_output
        return modified_message
    else:
        return result


def message_text_parts(msg: BaseMessage) -> list[str]:
    """The texts a guardrail reads in ``msg``: its content or its text blocks."""
    if not isinstance(msg, (HumanMessage, AIMessage)):
        return []
    if isinstance(msg.content, str):
        return [msg.content]
    return [
        part.get("text", "")
        for part in msg.content
        if isinstance(part, dict) and part.get("type") == "text"
    ]


def extract_text_from_messages(messages: list[BaseMessage]) -> str:
    """Extract text content from messages."""
    return "\n".join(part for msg in messages for part in message_text_parts(msg))


def with_text_parts(msg: BaseMessage, parts: list[str]) -> None:
    """Put ``parts`` back into ``msg``, in the places ``message_text_parts`` read."""
    if isinstance(msg.content, str):
        msg.content = parts[0]
        return
    texts = iter(parts)
    msg.content = [
        {**part, "text": next(texts)}
        if isinstance(part, dict) and part.get("type") == "text"
        else part
        for part in msg.content
    ]


def split_edit(parts: list[str], edited: str, separator: str = "\n") -> list[str]:
    """Split ``edited``, an edit of ``separator.join(parts)``, back into parts.

    Unchanged text stays in its part; a changed span goes to the part it starts
    in, so a span over a boundary empties the later parts' share of it.
    """
    if len(parts) == 1:
        return [edited]
    original = separator.join(parts)
    owner: list[int] = []
    boundary: set[int] = set()
    for index, part in enumerate(parts):
        owner.extend([index] * len(part))
        if index < len(parts) - 1:
            boundary.update(range(len(owner), len(owner) + len(separator)))
            owner.extend([index] * len(separator))
    out = [""] * len(parts)
    matcher = difflib.SequenceMatcher(None, original, edited, autojunk=False)
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            for position in range(i1, i2):
                if position not in boundary:
                    out[owner[position]] += original[position]
            continue
        target = owner[i1] if i1 < len(owner) else len(parts) - 1
        out[target] += edited[j1:j2]
    return out
