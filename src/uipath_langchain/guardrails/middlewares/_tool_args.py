"""Per-call keys and reviewed arguments for the tool calls a guardrail checks."""

import hashlib
import json
from collections.abc import Mapping
from typing import Any

from langchain_core.messages import AIMessage, ToolCall

from uipath_langchain.agent.messages.guardrail_payloads import with_tool_calls


def _tool_input(tool_call: Mapping[str, Any]) -> str | dict[str, Any]:
    args = tool_call.get("args", {})
    return args if isinstance(args, dict) else str(args)


def _call_key(call: Mapping[str, Any], position: int) -> str:
    """Where a tool call's verdict and reviewed arguments are kept.

    Its id, or its position in the model's answer when it has none, so two calls
    without an id are reviewed apart.
    """
    call_id = call.get("id")
    return str(call_id) if call_id is not None else f"#{position}"


def _cleared_key(action_name: str) -> str:
    """Where the tool calls an action node cleared are kept, with their arguments."""
    return f"cleared:{action_name}"


def _cleared_call(call: Mapping[str, Any], payload: Any = None) -> dict[str, Any]:
    """A cleared call: its name, arguments, and a digest of the payload its check
    read when that wasn't the arguments (the text of a file they name).
    """
    cleared = {"name": call.get("name", ""), "args": call.get("args")}
    if payload is not None and payload != _tool_input(call):
        cleared["checked"] = hashlib.sha256(
            json.dumps(payload, sort_keys=True, default=str).encode()
        ).hexdigest()
    return cleared


def _was_cleared(
    record: Mapping[str, Any] | None, call: Mapping[str, Any], payload: Any = None
) -> bool:
    """Whether ``call`` is one ``record`` cleared, with these arguments and payload.

    A call without an id matches a cleared call without one that has the same name
    and arguments.
    """
    cleared = (record or {}).get("calls") or {}
    expected = _cleared_call(call, payload)
    call_id = call.get("id")
    if call_id is not None:
        return cleared.get(str(call_id)) == expected
    return any(
        key.startswith("#") and value == expected for key, value in cleared.items()
    )


def without_line_breaks(text: str) -> str:
    return text.replace("\r", "").replace("\n", "")


def same_text(reviewed: Any, shown: Any) -> bool:
    """Whether a reviewer returned ``shown`` unchanged.

    The escalation app drops the line breaks of a field it shows.
    """
    if isinstance(reviewed, str) and isinstance(shown, str):
        return reviewed == shown or reviewed == without_line_breaks(shown)
    return bool(reviewed == shown)


def with_line_breaks_kept(args: Any, reviewed: dict[str, Any]) -> dict[str, Any]:
    """``reviewed`` with each argument it returned unchanged but for line breaks
    back as the model sent it.
    """
    if not isinstance(args, Mapping):
        return reviewed
    return {
        key: args[key] if key in args and same_text(value, args[key]) else value
        for key, value in reviewed.items()
    }


def _with_tool_args(answer: AIMessage, args: Mapping[str, dict[str, Any]]) -> AIMessage:
    """``answer`` with the reviewed arguments of its tool calls, under the same id.

    Also in the provider forms the next model call may be sent (see
    ``with_tool_calls``).
    """
    tool_calls: list[ToolCall] = [
        {**call, "args": args[_call_key(call, position)]}
        if _call_key(call, position) in args
        else call
        for position, call in enumerate(answer.tool_calls)
    ]
    return with_tool_calls(answer, tool_calls)
