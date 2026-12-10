"""Per-call keys and reviewed arguments for the tool calls a guardrail checks."""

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


def _cleared_call(call: Mapping[str, Any]) -> dict[str, Any]:
    return {"name": call.get("name", ""), "args": call.get("args")}


def _was_cleared(record: Mapping[str, Any] | None, call: Mapping[str, Any]) -> bool:
    """Whether ``call`` is one ``record`` cleared, with these arguments.

    A call without an id matches a cleared call without one that has the same name
    and arguments.
    """
    cleared = (record or {}).get("calls") or {}
    expected = _cleared_call(call)
    call_id = call.get("id")
    if call_id is not None:
        return cleared.get(str(call_id)) == expected
    return any(
        key.startswith("#") and value == expected for key, value in cleared.items()
    )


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
