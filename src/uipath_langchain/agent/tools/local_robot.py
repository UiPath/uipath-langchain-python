"""Running RPA process tools on the user's local robot through the conversational client.

CAS passes two job inputs when the user's client reached a local robot (UiPath Assistant):
``uipath__local_robot_processes`` lists the process tools that may run there, and
``uipath__local_robot_available`` confirms the robot. For those tools the process tool sends the
call to the client, the same way client-side tools do, instead of starting a server job. The client
runs the process with Robot.js and replies with its output, or with a fallback when it couldn't start
it, in which case the tool starts the server job as usual.

The extra fields travel in the existing event metadata:
- startToolCall ``metaData.localExecution``: the process the client should run.
- client tool-call meta event ``{ localExecution: { fallback: true, reason } }``: the client didn't start
  it; CAS forwards this to URT as an endToolCall so the tool starts the server job.
"""

import json
import logging
import uuid as _uuid
from collections.abc import Mapping
from contextvars import ContextVar
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, TypedDict

from langchain_core.messages import ToolMessage
from langchain_core.messages.tool import ToolCall
from langchain_core.tools import BaseTool
from langgraph.types import Command

from uipath_langchain.chat.hitl import IS_CONVERSATIONAL_CLIENT_SIDE_TOOL

from .utils import sanitize_tool_name

if TYPE_CHECKING:
    from .tool_node import AsyncToolWrapperWithState

logger = logging.getLogger(__name__)

UIPATH_LOCAL_ROBOT_PROCESSES_INPUT_KEY = "uipath__local_robot_processes"
UIPATH_LOCAL_ROBOT_AVAILABLE_INPUT_KEY = "uipath__local_robot_available"
LOCAL_EXECUTION_METADATA_KEY = "localExecution"

# Tool metadata flag: this process tool belongs to a conversational low-code agent and may run on
# the user's local robot. The runtime only turns on local robot handling when a graph has one, so
# autonomous and coded agents run the original code.
LOCAL_ROBOT_CAPABLE = "uipath_local_robot_capable"


class LocalRobotProcess(TypedDict):
    """A process tool that may run on the user's local robot, as CAS sends it."""

    toolName: str
    processName: str
    releaseKey: str
    folderKey: str | None
    folderPath: str | None


@dataclass
class LocalExecutionContext:
    """Per tool call: which tools may run locally, and what happened when this one did."""

    processes: Mapping[str, LocalRobotProcess]
    tool_call_id: str | None = None
    executed_locally: bool = False
    is_error: bool = False


current_local_execution: ContextVar[LocalExecutionContext | None] = ContextVar(
    "current_local_execution", default=None
)

# This exchange's local robot tools, set by the runtime before the graph runs: from the job input
# at job start, and from the chat mapper's storage on resume. Job inputs that the agent's input
# schema doesn't declare don't reach graph state, so the process tool reads them from here, which
# also leaves every agent's state model unchanged.
exchange_local_robot_processes: ContextVar[dict[str, LocalRobotProcess] | None] = (
    ContextVar("exchange_local_robot_processes", default=None)
)


def parse_local_robot_inputs(
    values: Mapping[str, Any] | Any,
) -> dict[str, LocalRobotProcess]:
    """Read the local robot job inputs, keyed by sanitized tool name.

    Returns an empty dict unless the client reported a robot and the process list is valid.
    Accepts a job input dict or a graph state object.
    """
    if isinstance(values, Mapping):
        available = values.get(UIPATH_LOCAL_ROBOT_AVAILABLE_INPUT_KEY)
        processes = values.get(UIPATH_LOCAL_ROBOT_PROCESSES_INPUT_KEY)
    else:
        available = getattr(values, UIPATH_LOCAL_ROBOT_AVAILABLE_INPUT_KEY, None)
        processes = getattr(values, UIPATH_LOCAL_ROBOT_PROCESSES_INPUT_KEY, None)

    if available is not True or not isinstance(processes, list):
        if available is not None or processes is not None:
            logger.info(
                "[local-robot] Ignoring local robot inputs: available=%r, processes type=%s",
                available,
                type(processes).__name__,
            )
        return {}

    result: dict[str, LocalRobotProcess] = {}
    for entry in processes:
        if not isinstance(entry, Mapping):
            continue
        tool_name = entry.get("toolName")
        release_key = entry.get("releaseKey")
        if not isinstance(tool_name, str) or not tool_name:
            logger.warning("[local-robot] Skipping entry without toolName: %r", entry)
            continue
        if not isinstance(release_key, str) or not release_key:
            logger.warning("[local-robot] Skipping entry without releaseKey: %r", entry)
            continue
        try:
            _uuid.UUID(release_key)
        except ValueError:
            logger.warning(
                "[local-robot] Skipping entry with invalid releaseKey (not a GUID): %r",
                entry,
            )
            continue
        result[sanitize_tool_name(tool_name)] = LocalRobotProcess(
            toolName=tool_name,
            processName=str(entry.get("processName") or ""),
            releaseKey=release_key,
            folderKey=_optional_str(entry.get("folderKey")),
            folderPath=_optional_str(entry.get("folderPath")),
        )
    return result


def local_execution_metadata(process: LocalRobotProcess) -> dict[str, Any]:
    """The startToolCall ``metaData`` telling the client which process to run."""
    return {
        LOCAL_EXECUTION_METADATA_KEY: {
            "releaseKey": process["releaseKey"],
            "processName": process["processName"],
            "folderKey": process["folderKey"],
            "folderPath": process["folderPath"],
        }
    }


def is_local_execution_fallback(resume_value: Any) -> bool:
    """Whether the CAS-forwarded endToolCall indicates the client couldn't start the job locally."""
    if not isinstance(resume_value, Mapping):
        return False
    metadata = resume_value.get("metadata") or resume_value.get("metaData")
    if not isinstance(metadata, Mapping):
        return False
    local_execution = metadata.get(LOCAL_EXECUTION_METADATA_KEY)
    return (
        isinstance(local_execution, Mapping) and local_execution.get("fallback") is True
    )


def _optional_str(value: Any) -> str | None:
    return value if isinstance(value, str) and value else None


# Returned by read_local_robot_reply when the call should run on the server instead.
NOT_RUN_LOCALLY = object()


def local_robot_request(
    tool_name: str, input_arguments: dict[str, Any]
) -> dict[str, Any] | None:
    """The request to send the client if this call should run on the user's local robot, else None.

    The process tool pauses with this value, the same way client-side tools do. The decision
    comes from the exchange's list, which the runtime restores from storage when the job
    resumes, so a resumed job replays the same path and the tool's durable interrupts stay in
    order.
    """
    local_execution = current_local_execution.get()
    if local_execution is None:
        logger.info(
            "[local-robot] %s: no local robot context (not called from the agent tool node); running on the server",
            tool_name,
        )
        return None

    local_process = local_execution.processes.get(tool_name)
    if local_process is None:
        logger.info(
            "[local-robot] %s: not in the local robot list %s; running on the server",
            tool_name,
            list(local_execution.processes),
        )
        return None
    if not local_execution.tool_call_id:
        logger.warning(
            "[local-robot] %s: listed for the local robot but the tool call has no id; running on the server",
            tool_name,
        )
        return None

    logger.info(
        "[local-robot] %s: sending tool call %s to the client for the local robot (release %s) and waiting",
        tool_name,
        local_execution.tool_call_id,
        local_process["releaseKey"],
    )
    return {
        "tool_call_id": local_execution.tool_call_id,
        "tool_name": tool_name,
        "input": input_arguments,
        "local_execution": local_process,
    }


def read_local_robot_reply(tool_name: str, reply: Any) -> Any:
    """The tool output from the client's reply, or NOT_RUN_LOCALLY if it couldn't run it there."""
    if is_local_execution_fallback(reply):
        logger.info(
            "[local-robot] %s: client couldn't run it locally (%s); starting the server job",
            tool_name,
            _fallback_reason(reply),
        )
        return NOT_RUN_LOCALLY

    local_execution = current_local_execution.get()
    if local_execution is None:
        return reply
    local_execution.executed_locally = True
    output = _read_local_result(reply, local_execution)
    logger.info(
        "[local-robot] %s: client returned the local robot result (is_error=%s)",
        tool_name,
        local_execution.is_error,
    )
    return output


def with_local_robot_execution(
    wrapper: "AsyncToolWrapperWithState",
) -> "AsyncToolWrapperWithState":
    """Expose the exchange's local robot tools to the process tool, and mark local results.

    A result that came from the client is tagged as a client-side tool result, so the runtime
    doesn't send the client a second endToolCall for it.
    """
    # The tool node reads the state parameter's type to build the state it passes in, so it must
    # be a model, not Any. Imported here to avoid a circular import with the react package.
    from uipath_langchain.agent.react.types import AgentGraphState

    async def local_robot_wrapper(
        tool: BaseTool, call: ToolCall, state: AgentGraphState
    ) -> Any:
        processes = exchange_local_robot_processes.get() or {}
        local_execution = LocalExecutionContext(
            processes=processes, tool_call_id=call.get("id")
        )
        token = current_local_execution.set(local_execution)
        try:
            result = await wrapper(tool, call, state)
        finally:
            current_local_execution.reset(token)

        if local_execution.executed_locally:
            _mark_local_result(result, local_execution.is_error)
            logger.info(
                "[local-robot] %s: marked tool call %s as a client-side result (no duplicate endToolCall)",
                tool.name,
                call.get("id"),
            )
        return result

    return local_robot_wrapper


def _fallback_reason(result: Any) -> str:
    metadata = (
        (result.get("metadata") or result.get("metaData") or {})
        if isinstance(result, Mapping)
        else {}
    )
    local_execution = (
        metadata.get(LOCAL_EXECUTION_METADATA_KEY)
        if isinstance(metadata, Mapping)
        else None
    )
    reason = (
        local_execution.get("reason") if isinstance(local_execution, Mapping) else None
    )
    return str(reason or "no reason given")


def _read_local_result(result: Any, local_execution: LocalExecutionContext) -> Any:
    """Turn the CAS-forwarded endToolCall into the tool output, as a server job's output would be."""
    if not isinstance(result, Mapping):
        return result

    if result.get("cancelled"):
        local_execution.is_error = True
        return "The user cancelled the process on their local robot."

    local_execution.is_error = bool(
        result.get("is_error", result.get("isError", False))
    )
    output = result.get("output")
    if isinstance(output, str):
        try:
            return json.loads(output)
        except (json.JSONDecodeError, TypeError):
            return output
    return output


def _mark_local_result(result: Any, is_error: bool) -> None:
    messages: list[Any] = []
    if isinstance(result, Command) and isinstance(result.update, dict):
        messages = result.update.get("messages") or []
    elif isinstance(result, dict):
        messages = result.get("messages") or []

    for message in messages:
        if isinstance(message, ToolMessage):
            message.response_metadata[IS_CONVERSATIONAL_CLIENT_SIDE_TOOL] = True
            if is_error:
                message.status = "error"
