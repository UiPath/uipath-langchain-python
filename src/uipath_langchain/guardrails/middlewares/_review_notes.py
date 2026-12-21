"""Tell the model which tool calls a reviewer edited before they ran.

The model's own call is rewritten with the reviewed arguments, so without a
note it reads the change as its own mistake and may call the tool again to undo
it. The note names the fields only: the values are in the rewritten call, and
repeating them would have LLM input checks review the approved text again.
"""

from collections.abc import Callable, Mapping
from typing import Any

from langchain.agents.middleware import ModelRequest
from langchain_core.messages import AnyMessage, ToolMessage

from ._verdicts import _OUTPUT_ACTIONS_KEY

EDITED_CALLS_KEY = "edited_tool_calls"

_ABSENT = object()


def edited_fields(args: Any, modified: Mapping[str, Any]) -> list[str]:
    """The top-level fields ``modified`` added, removed or changed."""
    original: Mapping[str, Any] = args if isinstance(args, Mapping) else {}
    return sorted(
        key
        for key in {*original, *modified}
        if original.get(key, _ABSENT) != modified.get(key, _ABSENT)
    )


def edit_record(
    tool_name: str, fields: list[str], earlier: Mapping[str, Any] | None
) -> dict[str, Any]:
    """A call's edit, merged with an earlier guardrail's edit of the same call."""
    merged = {*(earlier or {}).get("fields", []), *fields}
    return {"tool": tool_name, "fields": sorted(merged)}


def review_note(fields: list[str]) -> str:
    """The note on the result of a call whose ``fields`` a reviewer changed."""
    return (
        "Note: a person reviewed this call before it ran and changed its "
        f"arguments ({', '.join(fields)}). It ran with the arguments shown in your "
        "call. Keep those values; do not call the tool again to undo them."
    )


def _noted(message: ToolMessage, note: str) -> ToolMessage:
    content = message.content
    if isinstance(content, str):
        if content.endswith(note):
            return message
        noted: Any = f"{content}\n\n{note}" if content else note
    else:
        block = {"type": "text", "text": note}
        if content and content[-1] == block:
            return message
        noted = [*content, block]
    return message.model_copy(update={"content": noted})


def _unnoted(message: ToolMessage, note: str) -> ToolMessage:
    content = message.content
    if isinstance(content, str):
        if content == note:
            unnoted: Any = ""
        elif content.endswith(f"\n\n{note}"):
            unnoted = content[: -len(note) - 2]
        else:
            return message
    elif content and content[-1] == {"type": "text", "text": note}:
        unnoted = content[:-1]
    else:
        return message
    return message.model_copy(update={"content": unnoted})


def _each_edited_result(
    request: ModelRequest, change: Callable[[ToolMessage, str], ToolMessage]
) -> list[AnyMessage] | None:
    """The request's messages with ``change`` applied to the result of each call a
    reviewer edited, and its note; None when nothing changed.
    """
    state: Mapping[str, Any] = request.state or {}
    record: Mapping[str, Any] = (state.get(_OUTPUT_ACTIONS_KEY) or {}).get(
        EDITED_CALLS_KEY
    ) or {}
    if not record:
        return None
    messages: list[AnyMessage] = []
    changed = False
    for message in request.messages:
        edit = (
            record.get(message.tool_call_id)
            if isinstance(message, ToolMessage)
            else None
        )
        if isinstance(message, ToolMessage) and edit:
            updated = change(message, review_note(edit["fields"]))
            changed = changed or updated is not message
            messages.append(updated)
        else:
            messages.append(message)
    return messages if changed else None


def with_review_notes(request: ModelRequest) -> ModelRequest:
    """``request`` with a note on the result of each call a reviewer edited."""
    messages = _each_edited_result(request, _noted)
    return request if messages is None else request.override(messages=messages)


def without_review_notes(request: ModelRequest) -> list[AnyMessage]:
    """The messages of ``request`` without the review notes, as checks read them."""
    messages = _each_edited_result(request, _unnoted)
    return list(request.messages) if messages is None else messages
