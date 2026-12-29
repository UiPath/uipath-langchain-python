"""Conversational agent tool — call a UiPath conversational agent over A2A.

A conversational agent is a published Orchestrator release. It is resolved by
process name in the execution folder, like a process tool, and reached through
AgentHub's ``a2a/{folderKey}/{releaseId}`` endpoint. Unlike a Remote A2A agent
(``a2a_tool``) it is not looked up in the Remote A2A registry.

The tool's ``settings.conversationMode`` picks how the model deals with
conversations. In ``single`` mode (the default) the model passes only a message
and every call continues the tool's one conversation. In ``multiple`` mode the
model addresses conversations by a ``conversation_id`` it passes back.

In the ReAct graph the conversations are kept in ``tools_storage``. Each chat
message is a new job with empty tool state, but the earlier turns are replayed in
the messages, so a call that finds no current conversation rebuilds it from this
tool's last result there. Where tools run without a wrapper (advanced mode)
nothing is stored: the tool gets the graph's messages injected and reads the
conversation from them. Client lifecycle is managed by the caller via
``ConversationalAgentA2aClient.dispose()`` or the
``open_conversational_agent_tools`` async context manager.
"""

import asyncio
import json
import os
from contextlib import AsyncExitStack, asynccontextmanager
from logging import getLogger
from typing import (
    Annotated,
    Any,
    AsyncGenerator,
    Awaitable,
    Callable,
    Literal,
    Sequence,
)

import httpx
from a2a.client import Client
from a2a.helpers import new_text_message
from a2a.types import (
    AgentCard,
    AgentInterface,
    Role,
)
from a2a.utils.errors import InvalidRequestError, TaskNotFoundError
from google.protobuf.json_format import ParseDict
from langchain_core.messages import AIMessage, AnyMessage, ToolCall, ToolMessage
from langchain_core.tools import BaseTool
from langgraph.errors import GraphBubbleUp
from langgraph.prebuilt import InjectedState
from langgraph.types import Command
from opentelemetry import trace as otel_trace
from pydantic import BaseModel, Field
from uipath._utils import resource_override
from uipath._utils._ssl_context import get_httpx_client_kwargs
from uipath.agent.models.agent import AgentConversationalAgentToolResourceConfig
from uipath.core.tracing.span_utils import UiPathSpanUtils
from uipath.platform.common import (
    header_folder,
    inject_routing_headers,
    resolve_service_url,
)
from uipath.platform.errors import FolderNotFoundException

from uipath_langchain._utils import get_execution_folder_path
from uipath_langchain._utils.durable_interrupt import SUSPENDS_RUN
from uipath_langchain.agent.react.types import AgentGraphState
from uipath_langchain.agent.tools.tool_node import ToolWrapperReturnType
from uipath_langchain.agent.tools.utils import sanitize_tool_name, stamp_resource_id
from uipath_langchain.chat.hitl import REQUIRE_CONVERSATIONAL_CONFIRMATION

from ._agent_card import select_protocol_version
from ._simulation import simulate_call
from ._tracing import trace_tool_call
from .a2a_tool import (
    _TERMINAL_TASK_STATES,
    A2aStructuredToolWithWrapper,
    _build_description,
    _read_outcome,
)
from .long_running import A2aPollSettings, send_and_wait

logger = getLogger(__name__)

_MAX_CONVERSATIONS = 20

_CONVERSATION_HINT = (
    "Each reply includes a conversation_id. Pass it to continue that conversation. "
    "Set new_conversation=true to start a separate one for an unrelated topic or "
    "for parallel work. If you pass neither, the most recent open conversation may "
    "continue or a new one starts, so pass conversation_id whenever you mean to "
    "continue a specific conversation."
)

_SINGLE_CONVERSATION_HINT = (
    "Each call continues one ongoing conversation with this agent. "
    "Make one call at a time."
)

_NOTE_NOT_FOUND = (
    "The previous conversation was not found; a new conversation was started."
)
_NOTE_ENDED = "The previous conversation had ended; a new conversation was started."
_NOTE_NO_MEMORY = (
    "The agent has no memory of earlier messages; if your message depends on earlier "
    "context, send it again with that context."
)
_HANDLE_ARGUMENTS = ("conversation_id", "new_conversation")


class A2aConversationInput(BaseModel):
    """Input schema for a conversational agent tool."""

    message: str = Field(description="The message to send to the agent.")
    conversation_id: str | None = Field(
        default=None,
        description="Continue the conversation with this id, taken from an earlier reply.",
    )
    new_conversation: bool | None = Field(
        default=False,
        description="Start a separate conversation. Do not combine with conversation_id.",
    )


class A2aSingleConversationInput(BaseModel):
    """Input schema for a conversational agent tool in single mode.

    Carries only the message: every call continues the tool's one conversation.
    """

    message: str = Field(description="The message to send to the agent.")


@resource_override(resource_type="process", resource_identifier="process_name")
async def _resolve_conversational_a2a_url(
    sdk: Any, process_name: str, folder_path: str | None
) -> tuple[str, bool]:
    """Resolve the AgentHub A2A URL of a conversational agent's Orchestrator release.

    As for process tools, the release is looked up by process name in the
    execution folder (``folder_path``); ``properties.folderPath`` is not used. A
    solution ``process.<name>`` binding takes precedence: ``resource_override``
    replaces both the name and the folder. Without a path, ``UIPATH_FOLDER_KEY``
    supplies the folder key, as for Remote A2A. The URL is
    ``{agenthub}/a2a/{folderKey}/{releaseId}``. Returns the URL and whether it
    uses a service override, which requires explicit tenant/account headers.
    """
    if folder_path is not None:
        try:
            folder_key = await sdk.folders.retrieve_folder_key_async(folder_path)
        except FolderNotFoundException as e:
            raise ValueError(
                f"Conversational agent '{process_name}': folder '{folder_path}' not found"
            ) from e
    else:
        folder_key = os.getenv("UIPATH_FOLDER_KEY")

    if not folder_key:
        raise ValueError(
            f"Conversational agent '{process_name}' has no folder: "
            "no execution folder path or key is set"
        )

    escaped_name = process_name.replace("'", "''")
    response = await sdk.api_client.request_async(
        "GET",
        "/orchestrator_/odata/Releases",
        params={
            "$filter": f"Name eq '{escaped_name}'",
            "$select": "Id,Name,ProcessType,IsConversational",
        },
        headers=header_folder(folder_key, None),
    )
    release = next(
        (
            r
            for r in response.json().get("value", [])
            if r.get("ProcessType") == "Agent" and r.get("IsConversational") is True
        ),
        None,
    )
    if release is None:
        raise ValueError(
            f"'{process_name}' in folder '{folder_path or folder_key}' is not a published "
            "conversational agent"
        )

    path = f"agenthub_/a2a/{folder_key}/{release['Id']}"
    override_url = resolve_service_url(path)
    if override_url:
        return override_url, True
    return f"{sdk._config.base_url.rstrip('/')}/{path}", False


class ConversationalAgentA2aClient:
    """Wraps an A2A client and its httpx.AsyncClient for a conversational agent.

    Same lifecycle as ``A2aClient``: the A2A client is created lazily on the
    first ``get()`` call, and the caller must call ``dispose()`` to close the
    HTTP connection pool when done. The URL comes from the agent's Orchestrator
    release instead of the Remote A2A registry.
    """

    def __init__(
        self,
        agent_card: AgentCard,
        resource_name: str,
        process_name: str | None,
        protocol_version: str,
    ) -> None:
        self._agent_card = agent_card
        self._resource_name = resource_name
        self._process_name = process_name
        self._protocol_version = protocol_version
        self._lock = asyncio.Lock()
        self._client: Client | None = None
        self._http_client: httpx.AsyncClient | None = None

    async def get(self) -> Client:
        """Get (or lazily create) the A2A client."""
        if self._client is not None:
            return self._client

        async with self._lock:
            if self._client is not None:
                return self._client

            from a2a.client import ClientConfig, ClientFactory
            from uipath.platform import UiPath

            sdk = UiPath()
            if not self._process_name:
                raise ValueError(
                    f"conversational agent tool '{self._resource_name}' "
                    "has no processName"
                )
            a2a_url, is_service_override = await _resolve_conversational_a2a_url(
                sdk, self._process_name, get_execution_folder_path()
            )

            runtime_card = AgentCard()
            runtime_card.CopyFrom(self._agent_card)
            runtime_card.ClearField("supported_interfaces")
            runtime_card.supported_interfaces.append(
                AgentInterface(
                    url=a2a_url,
                    protocol_binding="JSONRPC",
                    protocol_version=self._protocol_version,
                )
            )
            headers = {"Authorization": f"Bearer {sdk._config.secret}"}
            if is_service_override:
                inject_routing_headers(headers)
            client_kwargs = get_httpx_client_kwargs(headers=headers)
            client_kwargs["timeout"] = httpx.Timeout(300.0, connect=10.0)
            self._http_client = httpx.AsyncClient(**client_kwargs)
            self._client = ClientFactory(
                ClientConfig(
                    httpx_client=self._http_client,
                    streaming=False,
                    accepted_output_modes=list(runtime_card.default_output_modes),
                )
            ).create(runtime_card)
            return self._client

    async def dispose(self) -> None:
        """Close the underlying HTTP client and release the A2A client."""
        if self._http_client is not None:
            try:
                await self._http_client.aclose()
            except Exception:
                logger.warning("Failed to close A2A httpx client", exc_info=True)
            finally:
                self._http_client = None
                self._client = None


class _A2aRequestError(Exception):
    """A request to the agent failed, including resolving the client."""


_ConversationSend = Callable[
    [str, str | None, str | None, int],
    Awaitable[tuple[str, str, str | None, str | None]],
]


async def _send_message(
    client: Client,
    *,
    message: str,
    task_id: str | None,
    context_id: str | None,
    poll_settings: A2aPollSettings | None = None,
) -> tuple[str, str, str | None, str | None]:
    """Send a message to a conversational agent and return the response.

    A reply that is a plain message instead of a task is AgentHub's
    conversational reply shape: the conversation is still open, so it is
    reported as ``input_required``. A task the agent is still working on is
    waited for, suspending the run between polls (see ``long_running``).
    Request errors propagate.

    Returns:
        Tuple of (response_text, task_state, new_task_id, new_context_id).
    """
    a2a_message = new_text_message(
        message,
        role=Role.ROLE_USER,
        task_id=task_id,
        context_id=context_id,
    )

    outcome = await send_and_wait(client, a2a_message, poll_settings)
    return _read_outcome(
        outcome,
        task_id=task_id,
        context_id=context_id,
        message_state="input_required",
    )


def _conversation_error(error: str, conversation_id: str | None, message: str) -> str:
    return json.dumps(
        {"error": error, "conversation_id": conversation_id, "message": message}
    )


def _last_used(conversation_state: dict[str, Any]) -> int:
    conversations = conversation_state["conversations"].values()
    return max((c["last_used"] for c in conversations), default=0)


def _record_conversation(
    conversation_state: dict[str, Any],
    conversation_id: str,
    task_id: str | None,
    *,
    closed: bool,
    make_current: bool,
    keep_closed_current: bool = False,
) -> dict[str, Any]:
    """Return a copy of the state with the conversation recorded as just used.

    A closed conversation stops being the current one unless
    ``keep_closed_current`` (single mode, which has no other conversation to
    point at and starts a new one on the next call). ``last_used`` is a counter
    derived from the stored entries, so the state is deterministic. Beyond
    ``_MAX_CONVERSATIONS`` the least recently used conversation is evicted,
    closed ones first.
    """
    conversations = {
        key: dict(value) for key, value in conversation_state["conversations"].items()
    }
    last_used = _last_used(conversation_state) + 1
    conversations[conversation_id] = {
        "task_id": task_id,
        "state": "closed" if closed else "open",
        "last_used": last_used,
    }
    current = conversation_id if make_current else conversation_state["current"]
    if closed and not keep_closed_current and current == conversation_id:
        current = None
    while len(conversations) > _MAX_CONVERSATIONS:
        evicted = min(
            (cid for cid in conversations if cid != conversation_id),
            key=lambda cid: (
                conversations[cid]["state"] != "closed",
                conversations[cid]["last_used"],
            ),
        )
        del conversations[evicted]
        if current == evicted:
            current = None
    return {"current": current, "conversations": conversations}


def _is_terminal_state_error(error: _A2aRequestError) -> bool:
    return isinstance(error.__cause__, InvalidRequestError) and (
        "terminal state" in str(error).lower()
    )


def _load_conversation_state(stored: dict[str, Any]) -> dict[str, Any]:
    """Read a ``tools_storage`` entry, migrating the earlier single-conversation shape."""
    if "conversations" not in stored and stored.get("context_id"):
        context_id = stored["context_id"]
        return {
            "current": context_id,
            "conversations": {
                context_id: {
                    "task_id": stored.get("task_id"),
                    "state": "open",
                    "last_used": 1,
                }
            },
        }
    return {
        "current": stored.get("current"),
        "conversations": dict(stored.get("conversations") or {}),
    }


def _unavailable_reason(
    error: _A2aRequestError,
) -> Literal["not_found", "ended"] | None:
    """Tell a conversation AgentHub no longer has (or has ended) from other errors."""
    if isinstance(error.__cause__, TaskNotFoundError):
        return "not_found"
    if _is_terminal_state_error(error):
        return "ended"
    return None


def _empty_conversation_state() -> dict[str, Any]:
    return {"current": None, "conversations": {}}


def _message_text(content: str | list[str | dict[str, Any]]) -> str:
    if isinstance(content, str):
        return content
    return "".join(
        block if isinstance(block, str) else str(block.get("text", ""))
        for block in content
        if isinstance(block, str) or block.get("type") == "text"
    )


def _read_result(message: ToolMessage) -> tuple[str | None, bool]:
    """Read the conversation of one of this tool's earlier results, and whether it ended.

    A result without a conversation, such as an error, a cancelled confirmation or
    an interrupted call, gives ``None``. A failed request still names its
    conversation, which is alive.
    """
    if message.status == "error":
        return None, False
    try:
        payload = json.loads(_message_text(message.content))
    except ValueError:
        return None, False
    # A call whose arguments the user edited is wrapped with the executed arguments.
    if (
        isinstance(payload, dict)
        and "meta" in payload
        and isinstance(payload.get("result"), dict)
    ):
        payload = payload["result"]
    if not isinstance(payload, dict):
        return None, False
    conversation_id = payload.get("conversation_id")
    if not isinstance(conversation_id, str) or not conversation_id:
        return None, False
    ended = (
        payload.get("error") == "conversation_closed"
        or payload.get("task_state") in _TERMINAL_TASK_STATES
    )
    return conversation_id, ended


def _called_tool_name(
    messages: Sequence[AnyMessage], before: int, tool_call_id: str
) -> str | None:
    """Name of the tool that the nearest earlier assistant message called with this id."""
    for index in range(before - 1, -1, -1):
        message = messages[index]
        if isinstance(message, AIMessage):
            for tool_call in message.tool_calls:
                if tool_call["id"] == tool_call_id:
                    return tool_call["name"]
    return None


def _conversation_id_from_history(
    messages: Sequence[AnyMessage], tool_name: str
) -> str | None:
    """Return the newest conversation in this tool's results in the history that is open.

    Walks backwards over the tool's results, skipping those without a conversation
    and the conversations that a later result shows as ended. A result is this
    tool's when the assistant tool call it answers names the tool;
    ``ToolMessage.name`` is only the fallback, because replayed messages may not
    carry it.
    """
    ended: set[str] = set()
    for index in range(len(messages) - 1, -1, -1):
        message = messages[index]
        if not isinstance(message, ToolMessage):
            continue
        called = (
            _called_tool_name(messages, index, message.tool_call_id) or message.name
        )
        if called != tool_name:
            continue
        conversation_id, has_ended = _read_result(message)
        if conversation_id is None:
            continue
        if has_ended:
            ended.add(conversation_id)
        elif conversation_id not in ended:
            return conversation_id
    return None


def _seed_from_history(
    conversation_state: dict[str, Any],
    messages: Sequence[AnyMessage],
    tool_name: str,
) -> dict[str, Any]:
    """Adopt the conversation of the tool's last result, if the state has none.

    Each chat message is a new job whose tool state is empty, while the replayed
    messages still hold the earlier results. A conversation the state already
    knows, such as one that has ended, is never reopened this way.
    """
    if conversation_state["current"] is not None:
        return conversation_state
    conversation_id = _conversation_id_from_history(messages, tool_name)
    if (
        conversation_id is None
        or conversation_id in conversation_state["conversations"]
    ):
        return conversation_state
    return _record_conversation(
        conversation_state,
        conversation_id,
        None,
        closed=False,
        make_current=True,
    )


def _record_reply(
    conversation_state: dict[str, Any],
    conversation_id: str | None,
    task_id: str | None,
    reply: tuple[str, str, str | None, str | None],
    *,
    keep_closed_current: bool = False,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Record the conversation a reply belongs to and return the result with the state.

    ``conversation_id`` and ``task_id`` are those the message was sent with.
    """
    text, task_state, new_task_id, new_context_id = reply
    response_conversation_id = new_context_id or new_task_id or conversation_id
    if response_conversation_id:
        conversation_state = _record_conversation(
            conversation_state,
            response_conversation_id,
            new_task_id or task_id,
            closed=task_state in _TERMINAL_TASK_STATES,
            make_current=response_conversation_id != conversation_id
            or conversation_state["current"] is None,
            keep_closed_current=keep_closed_current,
        )
    result = {
        "agent_response": text,
        "conversation_id": response_conversation_id,
        "task_state": task_state,
    }
    return result, conversation_state


async def _converse(
    args: A2aConversationInput,
    conversation_state: dict[str, Any],
    send: _ConversationSend,
) -> tuple[str, dict[str, Any]]:
    """Send one message and return the JSON result and updated conversation state.

    The conversation is ``new_conversation`` (no IDs), an explicit
    ``conversation_id`` (sent as the context even when unknown, e.g. from
    replayed history), or the state's ``current`` one.
    Callers are responsible for ordering messages to the same conversation.
    """
    if args.conversation_id and args.new_conversation:
        return (
            _conversation_error(
                "invalid_arguments",
                None,
                "Pass either conversation_id or new_conversation=true, not both.",
            ),
            conversation_state,
        )

    conversation_id = args.conversation_id or conversation_state["current"]
    if args.new_conversation:
        conversation_id = None

    known_conversation = (
        conversation_state["conversations"].get(conversation_id)
        if conversation_id
        else None
    )
    if known_conversation and known_conversation["state"] == "closed":
        return (
            _conversation_error(
                "conversation_closed",
                conversation_id,
                "This conversation has ended. Start a new one with new_conversation=true.",
            ),
            conversation_state,
        )
    task_id = known_conversation["task_id"] if known_conversation else None

    earlier_calls = _last_used(conversation_state)
    try:
        reply = await send(args.message, task_id, conversation_id, earlier_calls)
    except _A2aRequestError as e:
        reason = _unavailable_reason(e) if conversation_id else None
        if conversation_id and reason:
            logger.info("A2A conversation %s is unavailable: %s", conversation_id, e)
            conversation_state = _record_conversation(
                conversation_state,
                conversation_id,
                task_id,
                closed=True,
                make_current=False,
            )
            message = (
                "This conversation is no longer available. "
                if reason == "not_found"
                else "This conversation has ended. "
            )
            return (
                _conversation_error(
                    "conversation_closed",
                    conversation_id,
                    message + "Start a new one with new_conversation=true.",
                ),
                conversation_state,
            )
        logger.exception("A2A conversation request failed")
        return (
            _conversation_error("request_failed", conversation_id, f"Error: {e}"),
            conversation_state,
        )

    result, conversation_state = _record_reply(
        conversation_state, conversation_id, task_id, reply
    )
    if conversation_id and result["conversation_id"] != conversation_id:
        result["note"] = _NOTE_NOT_FOUND
    return json.dumps(result), conversation_state


async def _converse_single(
    message: str,
    conversation_state: dict[str, Any],
    send: _ConversationSend,
) -> tuple[str, dict[str, Any]]:
    """Send one message to the state's ``current`` conversation.

    When it has ended, or AgentHub no longer has it, a new one is started and the
    result says so in ``note``: the model cannot start one itself. A message
    that hit such a conversation is sent again, since AgentHub did not act on it.
    """
    conversation_id = conversation_state["current"]
    known_conversation = (
        conversation_state["conversations"].get(conversation_id)
        if conversation_id
        else None
    )
    note: str | None = None
    if known_conversation and known_conversation["state"] == "closed":
        conversation_id, known_conversation, note = None, None, _NOTE_ENDED
    task_id = known_conversation["task_id"] if known_conversation else None

    earlier_calls = _last_used(conversation_state)
    try:
        reply = await send(message, task_id, conversation_id, earlier_calls)
    except _A2aRequestError as e:
        reason = _unavailable_reason(e) if conversation_id else None
        if conversation_id is None or reason is None:
            logger.exception("A2A conversation request failed")
            return (
                _conversation_error("request_failed", conversation_id, f"Error: {e}"),
                conversation_state,
            )
        logger.info("A2A conversation %s is unavailable: %s", conversation_id, e)
        conversation_state = _record_conversation(
            conversation_state,
            conversation_id,
            task_id,
            closed=True,
            make_current=False,
            keep_closed_current=True,
        )
        note = _NOTE_NOT_FOUND if reason == "not_found" else _NOTE_ENDED
        conversation_id, task_id = None, None
        try:
            reply = await send(message, None, None, earlier_calls)
        except _A2aRequestError as retry_error:
            logger.exception("A2A conversation request failed")
            return (
                _conversation_error("request_failed", None, f"Error: {retry_error}"),
                conversation_state,
            )

    result, conversation_state = _record_reply(
        conversation_state,
        conversation_id,
        task_id,
        reply,
        keep_closed_current=True,
    )
    if conversation_id and result["conversation_id"] != conversation_id:
        note = _NOTE_NOT_FOUND
    if note:
        result["note"] = f"{note} {_NOTE_NO_MEMORY}"
    return json.dumps(result), conversation_state


def _create_conversation_tool(
    name: str,
    description: str,
    metadata: dict[str, Any],
    send: _ConversationSend,
    mode: Literal["single", "multiple"],
) -> BaseTool:
    """Create the LLM-facing tool for a conversational agent.

    The ReAct wrapper keeps the conversations in ``tools_storage``. Where tools
    run without a wrapper (advanced mode) nothing is stored, because tool
    instances outlive a run: the graph's messages are injected instead and the
    conversation is read from them, as a new job does. Called outside a graph,
    every call without a ``conversation_id`` starts a new conversation.
    """

    async def _send_single(
        *,
        message: str,
        messages: Annotated[Sequence[AnyMessage], InjectedState("messages")] = (),
    ) -> str:
        result, _ = await _converse_single(
            message,
            _seed_from_history(_empty_conversation_state(), messages, name),
            send,
        )
        return result

    async def _send_multiple(
        *,
        message: str,
        conversation_id: str | None = None,
        new_conversation: bool | None = False,
        messages: Annotated[Sequence[AnyMessage], InjectedState("messages")] = (),
    ) -> str:
        result, _ = await _converse(
            A2aConversationInput(
                message=message,
                conversation_id=conversation_id,
                new_conversation=new_conversation,
            ),
            _seed_from_history(_empty_conversation_state(), messages, name),
            send,
        )
        return result

    async def _conversation_wrapper(
        tool: BaseTool,
        call: ToolCall,
        state: AgentGraphState,
    ) -> ToolWrapperReturnType:
        conversation_state = _seed_from_history(
            _load_conversation_state(
                state.inner_state.tools_storage.get(tool.name) or {}
            ),
            state.messages,
            tool.name,
        )

        if mode == "single":
            ignored = [arg for arg in _HANDLE_ARGUMENTS if arg in call["args"]]
            if ignored:
                logger.info(
                    "Ignoring %s: conversational agent tool '%s' is in single mode",
                    ", ".join(ignored),
                    tool.name,
                )
        with trace_tool_call(tool, call) as record_result:
            if mode == "single":
                result, updated_state = await _converse_single(
                    A2aSingleConversationInput.model_validate(call["args"]).message,
                    conversation_state,
                    send,
                )
            else:
                result, updated_state = await _converse(
                    A2aConversationInput.model_validate(call["args"]),
                    conversation_state,
                    send,
                )
            record_result(result)

        return Command(
            update={
                "messages": [
                    ToolMessage(
                        content=result,
                        name=call["name"],
                        tool_call_id=call["id"],
                    )
                ],
                "inner_state": {"tools_storage": {tool.name: updated_state}},
            }
        )

    if mode == "single":
        tool = A2aStructuredToolWithWrapper(
            name=name,
            description=f"{description} {_SINGLE_CONVERSATION_HINT}",
            coroutine=_send_single,
            args_schema=A2aSingleConversationInput,
            metadata=metadata,
        )
    else:
        tool = A2aStructuredToolWithWrapper(
            name=name,
            description=f"{description} {_CONVERSATION_HINT}",
            coroutine=_send_multiple,
            args_schema=A2aConversationInput,
            metadata=metadata,
        )
    tool.set_tool_wrappers(awrapper=_conversation_wrapper)
    return tool


def _build_agent_card(config: AgentConversationalAgentToolResourceConfig) -> AgentCard:
    """Build v1 card metadata without retaining cached transport endpoints.

    Mirrors ``a2a_tool._build_metadata_card``, which reads the cached card from
    the Remote A2A resource instead of ``properties``.
    """
    card = AgentCard()
    if config.properties.cached_agent_card:
        ParseDict(config.properties.cached_agent_card, card, ignore_unknown_fields=True)

    if not card.name:
        card.name = config.name
    if not card.description and config.description:
        card.description = config.description
    if not card.default_input_modes:
        card.default_input_modes.append("text/plain")
    if not card.default_output_modes:
        card.default_output_modes.append("text/plain")

    # Invocation always goes through the AgentHub endpoint resolved at runtime.
    card.ClearField("supported_interfaces")
    return card


def _create_conversational_agent_tool(
    config: AgentConversationalAgentToolResourceConfig,
    a2a_client: ConversationalAgentA2aClient,
    agent_card: AgentCard,
) -> BaseTool:
    """Create the LangChain tool for one conversational agent."""
    display_name = agent_card.name or config.name
    description = _build_description(agent_card)
    metadata = {
        "tool_type": "a2a",
        "display_name": display_name,
        "resource_name": config.name,
        "process_name": config.properties.process_name or "",
        # A task that outlives the in-job wait suspends the run on a timer.
        SUSPENDS_RUN: True,
    }

    async def _invoke(
        message: str, task_id: str | None, context_id: str | None, earlier_calls: int
    ) -> tuple[str, str, str | None, str | None]:
        """Send one message to the agent inside an A2A trace span.

        The span is parented under the active tool-call span (via
        ``UiPathSpanUtils.get_parent_context``) so the call nests under the tool
        in the Execution Trace, and is marked ``uipath.custom_instrumentation``
        so the LLMOps exporter keeps it. The a2a-sdk's own transport spans are
        disabled in this package's __init__, so this is the single node
        representing the call. Failures, including resolving the client, are
        raised as ``_A2aRequestError``.

        A simulated agent is not called, so it gets no such span.
        """
        simulated = await simulate_call(
            config.name,
            description,
            message,
            context_id,
            task_state="input_required",
            earlier_calls=earlier_calls,
        )
        if simulated is not None:
            return simulated

        parent_ctx = UiPathSpanUtils.get_parent_context()
        tracer = otel_trace.get_tracer(__name__)
        with tracer.start_as_current_span(
            display_name,
            context=parent_ctx,
            record_exception=False,
            set_status_on_exception=False,
        ) as span:
            # "openinference.span.kind" drives the SpanType shown in the UI;
            # "toolCall" is the recognized type for a tool invocation.
            span.set_attribute("openinference.span.kind", "toolCall")
            span.set_attribute("type", "toolCall")
            span.set_attribute("span_type", "toolCall")
            span.set_attribute("uipath.custom_instrumentation", True)
            span.set_attribute("tool_type", "a2a")
            span.set_attribute("input", message)
            span.set_attribute("input.value", message)

            try:
                client = await a2a_client.get()
                text, state, new_task_id, new_context_id = await _send_message(
                    client,
                    message=message,
                    task_id=task_id,
                    context_id=context_id,
                )
            except GraphBubbleUp:
                # The run suspends until the next poll; that run gets its own span.
                span.set_attribute("task_state", "suspended")
                raise
            except Exception as e:
                span.record_exception(e)
                span.set_status(otel_trace.StatusCode.ERROR, str(e))
                raise _A2aRequestError(str(e)) from e

            span.set_attribute("output", text)
            span.set_attribute("output.value", text)
            span.set_attribute("task_state", state)
            if new_context_id:
                span.set_attribute("conversation_id", new_context_id)
            return text, state, new_task_id, new_context_id

    return _create_conversation_tool(
        sanitize_tool_name(config.name),
        description,
        metadata,
        _invoke,
        config.settings.conversation_mode or "single",
    )


def create_conversational_agent_tools_and_clients(
    resources: Sequence[AgentConversationalAgentToolResourceConfig],
    *,
    is_conversational: bool,
) -> tuple[list[BaseTool], list[ConversationalAgentA2aClient]]:
    """Create conversational agent tools and their clients from resource configurations.

    Each enabled resource gets a dedicated ``ConversationalAgentA2aClient`` (with
    its own httpx.AsyncClient). The caller is responsible for calling
    ``dispose()`` on each returned client when done.

    For automatic client lifecycle management, prefer
    ``open_conversational_agent_tools``.

    Args:
        resources: List of conversational agent tool resource configurations
            from agent.json.
        is_conversational: Whether the agent itself is conversational; gates
            ``requireConversationalConfirmation`` on the tools.

    Returns:
        Tuple of (tools, clients) where:
        - tools: BaseTool instances, one per enabled resource
        - clients: ConversationalAgentA2aClient instances that need to be
          disposed when done
    """
    tools: list[BaseTool] = []
    clients: list[ConversationalAgentA2aClient] = []

    for resource in resources:
        if resource.is_enabled is False:
            logger.info(
                "Skipping disabled conversational agent resource '%s'", resource.name
            )
            continue

        logger.info(
            "Creating conversational agent tool for resource '%s'", resource.name
        )

        agent_card = _build_agent_card(resource)
        # AgentHub serves conversational agents over both A2A 0.3 and 1.0.
        protocol_version = (
            select_protocol_version(resource.properties.cached_agent_card) or "1.0"
        )
        a2a_client = ConversationalAgentA2aClient(
            agent_card,
            resource.name,
            resource.properties.process_name,
            protocol_version,
        )
        tool = _create_conversational_agent_tool(resource, a2a_client, agent_card)
        stamp_resource_id([tool], resource)
        if (
            is_conversational
            and resource.properties.require_conversational_confirmation
        ):
            tool.metadata = {
                **(tool.metadata or {}),
                REQUIRE_CONVERSATIONAL_CONFIRMATION: True,
            }
        tools.append(tool)
        clients.append(a2a_client)

    return tools, clients


@asynccontextmanager
async def open_conversational_agent_tools(
    resources: Sequence[AgentConversationalAgentToolResourceConfig],
    *,
    is_conversational: bool,
) -> AsyncGenerator[list[BaseTool], None]:
    """Open conversational agent tools with automatic client lifecycle management.

    Wraps ``create_conversational_agent_tools_and_clients`` in an
    ``AsyncExitStack`` so each ``ConversationalAgentA2aClient`` is disposed when
    the context exits.

    Args:
        resources: List of conversational agent tool resource configurations.
        is_conversational: Whether the agent itself is conversational.

    Yields:
        List of BaseTool instances for all enabled resources.
    """
    async with AsyncExitStack() as stack:
        tools, clients = create_conversational_agent_tools_and_clients(
            resources, is_conversational=is_conversational
        )
        for client in clients:
            stack.push_async_callback(client.dispose)
        yield tools
