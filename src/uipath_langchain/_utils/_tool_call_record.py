"""The tool calls a run reached and started, for a host that needs to know.

The tool nodes write the record the host opened around the run. Each change also
goes to the graph's custom stream, so the host learns of it while the tool runs.
"""

import contextvars
from collections.abc import Iterable, Iterator
from contextlib import contextmanager, suppress
from copy import deepcopy
from dataclasses import dataclass
from typing import Any

from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.messages.tool import ToolCall
from langchain_core.tools import BaseTool
from langgraph.config import get_stream_writer

TOOL_CALLS_CHANGED = "uipath_tool_calls_changed"


@dataclass
class ToolCallEntry:
    """A call whose input checks passed; ``executing`` once the tool is invoked.

    ``guarded`` when the tool has guardrails of its own. ``returned`` is what it
    answered before they ran, which may change the message in place.
    ``confirmation_requested`` when a guardrail wants the user to confirm the call.
    """

    call_id: str
    args: dict[str, Any]
    message: AIMessage
    tool: BaseTool
    guarded: bool = False
    executing: bool = False
    returned: Any = None
    confirmation_requested: bool = False


class ToolCallRecord:
    def __init__(self) -> None:
        self.entries: dict[str, ToolCallEntry] = {}


_record: contextvars.ContextVar[ToolCallRecord | None] = contextvars.ContextVar(
    "uipath_tool_call_record", default=None
)
_inside_tool: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "uipath_inside_tool_call", default=False
)


def start_recording() -> tuple[ToolCallRecord, contextvars.Token[Any]]:
    record = ToolCallRecord()
    return record, _record.set(record)


def stop_recording(token: contextvars.Token[Any]) -> None:
    # A stream left unfinished is closed later, in another context.
    with suppress(ValueError):
        _record.reset(token)


def record_reached(
    call: ToolCall,
    message: AIMessage,
    tool: BaseTool,
    guarded: bool = False,
    confirmation_requested: bool = False,
) -> None:
    """Record a call before the tool asks for confirmation or runs."""
    record = _record.get()
    # A graph a tool runs has tool calls of its own, which aren't the run's.
    if record is None or _inside_tool.get() or call["id"] is None:
        return
    record.entries[call["id"]] = ToolCallEntry(
        call["id"],
        deepcopy(call["args"]),
        message,
        tool,
        guarded,
        confirmation_requested=confirmation_requested,
    )
    _changed()


def record_returned(call: ToolCall, messages: Iterable[Any]) -> None:
    """Record what the tool answered, before its output checks."""
    entry = _entry(call)
    if entry is None:
        return
    for message in messages:
        if isinstance(message, ToolMessage) and message.tool_call_id == call["id"]:
            entry.returned = deepcopy(message.content)


def _entry(call: ToolCall) -> ToolCallEntry | None:
    record = _record.get()
    if record is None or _inside_tool.get():
        return None
    return record.entries.get(call["id"] or "")


@contextmanager
def executing_tool_call(call: ToolCall) -> Iterator[None]:
    """Mark the reached call as invoked, with the arguments the tool gets."""
    entry = _entry(call)
    if entry is not None:
        entry.args = deepcopy(call["args"])
        entry.executing = True
        _changed()
    token = _inside_tool.set(True)
    try:
        yield
    finally:
        _inside_tool.reset(token)


def _changed() -> None:
    try:
        writer = get_stream_writer()
    except RuntimeError:
        return
    writer(TOOL_CALLS_CHANGED)
