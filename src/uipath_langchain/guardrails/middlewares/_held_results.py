"""Tool results held back from the model until a guardrail review is decided."""

import logging
from collections.abc import Mapping
from contextvars import ContextVar
from typing import Any, NamedTuple, Sequence

from langchain_core.messages import (
    BaseMessage,
    ToolMessage,
    convert_to_messages,
)
from langgraph.types import Command
from uipath.runtime.errors import UiPathErrorCategory

from uipath_langchain.agent.exceptions import (
    AgentRuntimeError,
    AgentRuntimeErrorCode,
)

from ._utils import create_modified_tool_result
from ._verdicts import _OUTPUT_ACTIONS_KEY

logger = logging.getLogger(__name__)

_REVIEW_PENDING = "This tool result is waiting for a guardrail review."


_REVIEW_UNFINISHED = (
    "This tool result was removed: its guardrail review did not finish."
)


# The guardrails that checked the result of one tool call in its task, by call id:
# action node -> version of the result it checked. Set by the outermost guardrail.
_tool_checks: ContextVar[dict[str, dict[str, int]] | None] = ContextVar(
    "uipath_guardrail_tool_checks", default=None
)


_HELD_PREFIX = "held:"


def _held_key(call_id: str) -> str:
    """Where a tool result waiting for review is kept, out of the messages."""
    return f"{_HELD_PREFIX}{call_id}"


def _held_in(result: ToolMessage | Command[Any], call_id: str) -> dict[str, Any] | None:
    """The held result a guardrail inside this one left in the tool's result."""
    if isinstance(result, Command) and isinstance(result.update, dict):
        return (result.update.get(_OUTPUT_ACTIONS_KEY) or {}).get(_held_key(call_id))
    return None


def _hold(
    result: ToolMessage | Command[Any],
    call_id: str,
    held: dict[str, Any],
    verdicts: Mapping[str, Any],
) -> Command[Any] | None:
    """``result`` held for review whole, with a placeholder message in its place.

    The content, the artifact, the other messages and the other state writes of
    the result wait in ``held`` until no review is left. ``None`` if the result
    can't be held: a ``Command`` whose update isn't a dict, that routes the run,
    or that carries no message for the call.
    """
    if isinstance(result, ToolMessage):
        messages: list[BaseMessage] = [result]
        writes: dict[str, Any] = {}
    elif (
        isinstance(result, Command)
        and isinstance(result.update, dict)
        and result.graph is None
        and not result.goto
        and result.resume is None
    ):
        writes = dict(result.update)
        messages = convert_to_messages(writes.pop("messages", None) or [])
    else:
        return None
    message = next(
        (
            m
            for m in messages
            if isinstance(m, ToolMessage) and m.tool_call_id == call_id
        ),
        None,
    )
    if message is None:
        return None
    actions = dict(writes.pop(_OUTPUT_ACTIONS_KEY, None) or {})
    if "writes" not in held:
        held = {
            **held,
            "artifact": message.artifact,
            "messages": [m for m in messages if m is not message],
            "writes": list(writes.items()),
        }
    placeholder = message.model_copy(
        update={"content": _REVIEW_PENDING, "artifact": None}
    )
    return Command(
        update={
            "messages": [placeholder],
            _OUTPUT_ACTIONS_KEY: {**actions, _held_key(call_id): held, **verdicts},
        }
    )


def _content_after(content: Any, modified: str | dict[str, Any], call_id: str) -> Any:
    """A tool result's content once an action changed it."""
    edited = create_modified_tool_result(
        ToolMessage(content=content, tool_call_id=call_id), modified
    )
    return edited.content if isinstance(edited, ToolMessage) else content


def _with_output_edit(
    tool_result: ToolMessage | Command[Any],
    call_id: str,
    held: dict[str, Any] | None,
    modified: str | dict[str, Any] | None,
    guardrail_name: str,
) -> ToolMessage | Command[Any]:
    """``tool_result`` once an action that doesn't pause changed it, if it did.

    A held result gets the change in its held content, as a new version. One
    that can't be held again ends the run: it would be released unchanged.
    """
    if modified is None:
        return tool_result
    if held is None:
        passed = (_tool_checks.get() or {}).get(call_id) or {}
        for node in passed:
            passed[node] = -1  # they checked the result before this change
        return create_modified_tool_result(tool_result, modified)
    edited = {
        **held,
        "content": _content_after(held["content"], modified, call_id),
        "version": held["version"] + 1,
    }
    holding = _hold(tool_result, call_id, edited, {})
    if holding is not None:
        return holding
    raise AgentRuntimeError(
        code=AgentRuntimeErrorCode.TERMINATION_GUARDRAIL_VIOLATION,
        title="Guardrail edit could not be applied",
        detail=(
            f"Guardrail '{guardrail_name}' changed the result of tool call "
            f"'{call_id}', which is held for review but can no longer be held: "
            "a Command that routes the run, whose update isn't a dict, or that "
            "has no message for the call."
        ),
        category=UiPathErrorCategory.USER,
    )


def _tool_message(messages: Sequence[BaseMessage], call_id: str) -> ToolMessage | None:
    return next(
        (
            m
            for m in reversed(messages)
            if isinstance(m, ToolMessage) and m.tool_call_id == call_id
        ),
        None,
    )


def _review_waits(
    actions: Mapping[str, Any], call_id: str, held: Mapping[str, Any]
) -> bool:
    """Whether a review still waits for the held result of ``call_id``."""
    return any(
        name.endswith(f":{call_id}") and not name.startswith(_HELD_PREFIX) and verdict
        for name, verdict in actions.items()
    ) or any(
        version < held["version"] and node not in held["visited"]
        for node, version in held["seen"].items()
    )


def _released(
    state: Mapping[str, Any], actions: Mapping[str, Any], update: dict[str, Any]
) -> dict[str, Any] | Command[Any] | None:
    """``update``, with each held result no review waits for written as the tool
    returned it: its content into its message, then its other messages and writes.

    A review waits while a guardrail has a verdict on the result, or while one that
    checked an older version of it hasn't had its turn to check it again. A result
    whose message is no longer in the messages still writes the rest of its state.
    """
    messages = state.get("messages", [])
    released: list[BaseMessage] = []
    writes: list[tuple[str, Any]] = []
    for key, held in actions.items():
        if not key.startswith(_HELD_PREFIX) or not held:
            continue
        call_id = key.removeprefix(_HELD_PREFIX)
        if _review_waits(actions, call_id, held):
            continue
        message = _tool_message(messages, call_id)
        update[key] = None
        writes.extend((name, value) for name, value in held.get("writes") or [])
        if message is None:
            logger.warning(
                "The result of tool call '%s' was approved, but its message is no "
                "longer in the messages; its content and messages were not released.",
                call_id,
            )
            continue
        released.append(
            message.model_copy(
                update={
                    "content": held["content"],
                    "artifact": held.get("artifact"),
                }
            )
        )
        released.extend(held.get("messages") or [])
    if not update and not released and not writes:
        return None
    result: dict[str, Any] = {_OUTPUT_ACTIONS_KEY: update}
    if released:
        result["messages"] = released
    if writes:
        return Command(update=[*result.items(), *writes])
    return result


class _Viewed(NamedTuple):
    """A message as the model will read it once the held results are released.

    A held one names its result's call, and its place among the result's other
    messages if it is one of them.
    """

    message: BaseMessage
    held: bool = False
    call_id: str | None = None
    extra: int | None = None


def _held_results(state: Mapping[str, Any] | None) -> dict[str, dict[str, Any]]:
    """The tool results held for review, by call id."""
    actions = (state or {}).get(_OUTPUT_ACTIONS_KEY) or {}
    return {
        key.removeprefix(_HELD_PREFIX): held
        for key, held in actions.items()
        if key.startswith(_HELD_PREFIX) and held
    }


def _as_released(state: Mapping[str, Any] | None) -> list[_Viewed]:
    """The messages as the model will read them once the held results are released.

    A guardrail listed before the one reviewing a result checks the model's input
    before the release, so it checks this.
    """
    messages = list((state or {}).get("messages") or [])
    held = _held_results(state)
    if not held:
        return [_Viewed(message) for message in messages]
    viewed: list[_Viewed] = []
    extras: list[_Viewed] = []
    for message in messages:
        call_id = message.tool_call_id if isinstance(message, ToolMessage) else None
        record = held.get(call_id) if call_id is not None else None
        if call_id is None or record is None:
            viewed.append(_Viewed(message))
            continue
        content = {"content": record["content"], "artifact": record.get("artifact")}
        viewed.append(
            _Viewed(message.model_copy(update=content), held=True, call_id=call_id)
        )
        extras.extend(
            _Viewed(extra, held=True, call_id=call_id, extra=position)
            for position, extra in enumerate(record.get("messages") or [])
        )
    return [*viewed, *extras]


def _held_after_edits(
    state: Mapping[str, Any] | None, edits: Sequence[tuple[_Viewed, BaseMessage]]
) -> dict[str, dict[str, Any]]:
    """The held results a check changed, by key, each as a new version.

    The guardrails that reviewed an older version check it again before it is
    released, as they do after an edit of its review.
    """
    held = _held_results(state)
    changed: dict[str, dict[str, Any]] = {}
    for view, edited in edits:
        if view.call_id is None or view.call_id not in held:
            continue
        record = changed.get(view.call_id)
        if record is None:
            record = held[view.call_id]
            record = {**record, "version": record["version"] + 1}
        if view.extra is None:
            record = {**record, "content": edited.content}
        else:
            messages = list(record.get("messages") or [])
            messages[view.extra] = edited
            record = {**record, "messages": messages}
        changed[view.call_id] = record
    return {_held_key(call_id): record for call_id, record in changed.items()}


def _with_held_results(state: Mapping[str, Any] | None) -> Mapping[str, Any] | None:
    """``state`` with its messages as the model will read them."""
    if state is None or not _held_results(state):
        return state
    return {**state, "messages": [viewed.message for viewed in _as_released(state)]}
