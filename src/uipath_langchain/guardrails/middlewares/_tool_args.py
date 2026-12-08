"""Per-call keys and reviewed arguments for the tool calls a guardrail checks."""

import json
from collections.abc import Mapping
from typing import Any

from langchain_core.messages import AIMessage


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


def _reviewed_args(
    args: Mapping[str, dict[str, Any]], call_id: Any
) -> dict[str, Any] | None:
    return args.get(str(call_id)) if call_id is not None else None


def _block_with_tool_args(block: Any, args: Mapping[str, dict[str, Any]]) -> Any:
    """A content block with the reviewed arguments of its tool call, if any."""
    if not isinstance(block, dict):
        return block
    if block.get("type") == "tool_use":
        edit = _reviewed_args(args, block.get("id"))
        return {**block, "input": edit} if edit is not None else block
    if block.get("type") == "function_call":
        edit = _reviewed_args(args, block.get("call_id") or block.get("id"))
        return {**block, "arguments": json.dumps(edit)} if edit is not None else block
    return block


def _raw_call_with_tool_args(raw: Any, args: Mapping[str, dict[str, Any]]) -> Any:
    """An OpenAI chat tool call with its reviewed arguments, if any."""
    if not isinstance(raw, dict):
        return raw
    edit = _reviewed_args(args, raw.get("id"))
    if edit is None or not isinstance(raw.get("function"), dict):
        return raw
    return {
        **raw,
        "function": {**raw.get("function", {}), "arguments": json.dumps(edit)},
    }


def _with_tool_args(answer: AIMessage, args: Mapping[str, dict[str, Any]]) -> AIMessage:
    """``answer`` with the reviewed arguments of its tool calls, under the same id.

    Also in the provider forms the next model call may be sent: Anthropic
    ``tool_use`` and OpenAI Responses ``function_call`` content blocks, and OpenAI
    chat ``tool_calls`` in ``additional_kwargs``.
    """
    tool_calls = [
        {**call, "args": args[_call_key(call, position)]}
        if _call_key(call, position) in args
        else call
        for position, call in enumerate(answer.tool_calls)
    ]
    content: Any = answer.content
    if isinstance(content, list):
        content = [_block_with_tool_args(block, args) for block in content]
    kwargs = dict(answer.additional_kwargs)
    raw_calls = kwargs.get("tool_calls")
    if isinstance(raw_calls, list):
        kwargs["tool_calls"] = [
            _raw_call_with_tool_args(raw, args) for raw in raw_calls
        ]
    return answer.model_copy(
        update={
            "tool_calls": tool_calls,
            "content": content,
            "additional_kwargs": kwargs,
        }
    )
