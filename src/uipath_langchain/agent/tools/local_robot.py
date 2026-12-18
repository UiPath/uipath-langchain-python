"""Running RPA process tools on the user's local robot through the conversational client.

CAS passes two job inputs when the user's client reached a local robot (UiPath Assistant):
``uipath__local_robot_processes`` lists the process tools that may run there, and
``uipath__local_robot_available`` confirms the robot. For those tools the process tool sends the
call to the client, the same way client-side tools do, instead of starting a server job. The client
runs the process with Robot.js and replies with its output, or with a fallback when it couldn't start
it, in which case the tool starts the server job as usual.

Each tool call the client and CAS see is one run:
- Call A, the local run: startToolCall has ``isClientSideTool: true`` and the ``localExecution``
  field (``releaseKey``, ``processName``, ``folderKey``, ``folderPath``: the process the client
  should run). The client ends it like any client-side tool, and that end is final, unless the
  client reports that the local robot was unavailable with the endToolCall field
  ``localExecutionUnavailable: true`` (sent when it couldn't start the process locally, with
  output ``{ code, reason }`` and ``isError`` for display only). A cancelled end is always final.
- Call B, the server run, only after that report: the runtime starts it with id ``<A>_server``
  and the tool's server result ends it. The graph still sees one tool call, so the tool's in-tool
  fallback is unchanged. The tool message the LLM sees gets a short note saying the process ran
  on an unattended robot and why, so the reply can mention it; call B's end carries the clean
  job output.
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
from uipath.core.chat import UiPathConversationLocalExecution

from uipath_langchain.chat.hitl import IS_CONVERSATIONAL_CLIENT_SIDE_TOOL

from .utils import sanitize_tool_name

if TYPE_CHECKING:
    from .tool_node import AsyncToolWrapperWithState

logger = logging.getLogger(__name__)

UIPATH_LOCAL_ROBOT_PROCESSES_INPUT_KEY = "uipath__local_robot_processes"
UIPATH_LOCAL_ROBOT_AVAILABLE_INPUT_KEY = "uipath__local_robot_available"

# The client's endToolCall reports localExecutionUnavailable: true when it couldn't start the
# process locally, and only then does the call run on the server. Any other end is final,
# including errors (the process ran locally and failed, so it must not run again) and
# cancellations. The chat bridges pass the end on as a snake_case dict (by_alias=False).
LOCAL_EXECUTION_UNAVAILABLE_KEY = "local_execution_unavailable"
SERVER_FALLBACK_TOOL_CALL_SUFFIX = "_server"

# ToolMessage response_metadata key: the server job's output without the fallback note, for the
# server call's endToolCall. Only set on tool messages of calls that fell back to the server.
LOCAL_ROBOT_SERVER_OUTPUT = "uipath_local_robot_server_output"

# Plain phrases for the client's fallback reasons, for the note the LLM sees.
_FALLBACK_REASON_PHRASES = {
    "robot-unavailable": "UiPath Assistant wasn't available to run it",
    "consent-not-given": "the user didn't approve UiPath Assistant for this site",
    "process-not-visible": "the process isn't available on the user's robot",
    "assistant-disconnected": "UiPath Assistant disconnected",
}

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
    # Set when the client couldn't run the call locally and it ran on the server instead.
    server_fallback_reason: str | None = None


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
        # Log the tool name and release key only: folder paths name the user's personal workspace.
        if not isinstance(tool_name, str) or not tool_name:
            logger.warning(
                "[local-robot] Skipping entry without toolName (releaseKey %r)",
                release_key,
            )
            continue
        if not isinstance(release_key, str) or not release_key:
            logger.warning(
                "[local-robot] Skipping entry without releaseKey: %s", tool_name
            )
            continue
        try:
            _uuid.UUID(release_key)
        except ValueError:
            logger.warning(
                "[local-robot] Skipping entry with invalid releaseKey (not a GUID): %s, %r",
                tool_name,
                release_key,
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


def local_execution_details(
    process: LocalRobotProcess,
) -> UiPathConversationLocalExecution:
    """The startToolCall ``localExecution`` field telling the client which process to run."""
    return UiPathConversationLocalExecution(
        release_key=process["releaseKey"],
        process_name=process["processName"],
        folder_key=process["folderKey"],
        folder_path=process["folderPath"],
    )


def server_fallback_tool_call_id(local_tool_call_id: str) -> str:
    """The id of the server call that follows a local call the client couldn't start."""
    return f"{local_tool_call_id}{SERVER_FALLBACK_TOOL_CALL_SUFFIX}"


def is_local_execution_fallback(resume_value: Any) -> bool:
    """Whether the client's endToolCall reports that the local robot couldn't run the call.

    Only an exact ``True`` in ``local_execution_unavailable`` counts, and a cancelled end is
    always final: the user stopped the call, so it must not start on the server.
    """
    if not isinstance(resume_value, Mapping):
        return False
    if resume_value.get("cancelled"):
        return False
    return resume_value.get(LOCAL_EXECUTION_UNAVAILABLE_KEY) is True


def matches_configured_process(
    process: LocalRobotProcess, process_name: str | None, folder_path: str | None
) -> bool:
    """Whether a local robot entry names the tool's configured process and folder.

    Fails closed, so a tampered job input can't redirect the call to a different process: the
    process name must match exactly, and both folder paths must be set and match ignoring case
    (Orchestrator folder paths are case-insensitive).
    """
    entry_folder = process["folderPath"]
    if not (process_name and folder_path and entry_folder):
        return False
    return (
        process["processName"] == process_name
        and entry_folder.casefold() == folder_path.casefold()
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
        logger.log(
            logging.INFO if local_execution.processes else logging.DEBUG,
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

    return {
        "tool_call_id": local_execution.tool_call_id,
        "tool_name": tool_name,
        "input": input_arguments,
        "local_execution": local_process,
    }


def read_local_robot_reply(tool_name: str, reply: Any) -> Any:
    """The tool output from the client's reply, or NOT_RUN_LOCALLY if it couldn't run it there."""
    if is_local_execution_fallback(reply):
        reason = _fallback_reason(reply)
        # Logged at INFO by log_server_fallback_start, once: a resumed job replays this reply.
        logger.debug(
            "[local-robot] %s: client couldn't run it locally (%s)",
            tool_name,
            reason or "no reason given",
        )
        local_execution = current_local_execution.get()
        if local_execution is not None:
            local_execution.server_fallback_reason = reason or ""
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


def log_local_robot_request(tool_name: str, request: Mapping[str, Any]) -> None:
    """Log that the call goes to the client. Call it where the request is first sent, not replayed."""
    logger.info(
        "[local-robot] %s: sending tool call %s to the client for the local robot (release %s) and waiting",
        tool_name,
        request["tool_call_id"],
        request["local_execution"]["releaseKey"],
    )


def log_server_fallback_start(tool_name: str) -> None:
    """Log that the server job starts after the client couldn't run the call locally.

    Call it where the job is first started, not replayed. The client's reason is logged as
    sent; the LLM only sees a known phrase for it (see server_fallback_note).
    """
    local_execution = current_local_execution.get()
    reason = local_execution.server_fallback_reason if local_execution else None
    logger.info(
        "[local-robot] %s: client couldn't run it locally (%s); starting the server job",
        tool_name,
        reason or "no reason given",
    )


def with_local_robot_execution(
    wrapper: "AsyncToolWrapperWithState",
) -> "AsyncToolWrapperWithState":
    """Expose the exchange's local robot tools to the process tool, and mark local results.

    A result that came from the client is tagged as a client-side tool result, so the runtime
    doesn't send the client a second endToolCall for it. A result from the server after the
    client couldn't run the call locally gets a note for the LLM.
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
        elif local_execution.server_fallback_reason is not None:
            _add_server_fallback_note(result, local_execution.server_fallback_reason)
            logger.info(
                "[local-robot] %s: added the server fallback note to tool call %s",
                tool.name,
                call.get("id"),
            )
        return result

    return local_robot_wrapper


def server_fallback_note(reason: str) -> str:
    """The note telling the LLM the call ran on an unattended robot, and why.

    Only known reasons are named; the client's own text never reaches the LLM.
    """
    because = _FALLBACK_REASON_PHRASES.get(
        reason, "the user's robot couldn't start the process"
    )
    return (
        "Note: this ran on an unattended robot instead of the user's own robot "
        f"because {because}."
    )


def _fallback_reason(result: Any) -> str | None:
    """The client's reason, from the display output ``{ code, reason }``."""
    output = result.get("output") if isinstance(result, Mapping) else None
    if isinstance(output, str):
        try:
            output = json.loads(output)
        except (json.JSONDecodeError, TypeError):
            output = None
    reason = output.get("reason") if isinstance(output, Mapping) else None
    return str(reason) if reason else None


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


def _tool_messages(result: Any) -> list[ToolMessage]:
    messages: list[Any] = []
    if isinstance(result, Command) and isinstance(result.update, dict):
        messages = result.update.get("messages") or []
    elif isinstance(result, dict):
        messages = result.get("messages") or []
    return [message for message in messages if isinstance(message, ToolMessage)]


def _mark_local_result(result: Any, is_error: bool) -> None:
    for message in _tool_messages(result):
        message.response_metadata[IS_CONVERSATIONAL_CLIENT_SIDE_TOOL] = True
        if is_error:
            message.status = "error"


def _add_server_fallback_note(result: Any, reason: str) -> None:
    """Append the fallback note to the content the LLM sees, keeping the job output for the UI."""
    note = server_fallback_note(reason)
    for message in _tool_messages(result):
        original = message.content
        message.response_metadata[LOCAL_ROBOT_SERVER_OUTPUT] = original
        if isinstance(original, str):
            message.content = f"{original}\n\n{note}" if original else note
        else:
            message.content = [*original, note]
