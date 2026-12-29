"""What a guarded run sends its chat, and when.

Text, tool calls and results are sent once the checks covering them passed. A run a
guardrail ends is reverted when no tool ran and the user's own content was blocked.
Otherwise it is kept, and closed with a note saying what was blocked.
"""

import logging
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from typing import Any, Literal
from uuid import uuid4

from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    ToolMessage,
    messages_from_dict,
    messages_to_dict,
)
from langchain_core.messages.tool import ToolCall
from uipath.core.chat import UiPathConversationMessageEvent
from uipath.platform.guardrails import GuardrailScope
from uipath.runtime import UiPathRuntimeStorageProtocol

from uipath_langchain._utils._tool_call_record import ToolCallEntry, ToolCallRecord
from uipath_langchain.agent.contracts.tool_call_streaming import streams_tool_calls
from uipath_langchain.agent.exceptions import AgentRuntimeError, AgentRuntimeErrorCode
from uipath_langchain.agent.exceptions.guardrail_block import (
    GuardrailBlock,
    get_guardrail_block,
)
from uipath_langchain.agent.messages.chat_exchange import exchange_start, reply
from uipath_langchain.agent.messages.guardrail_payloads import (
    apply_text_edit,
    message_text,
)
from uipath_langchain.agent.tools.local_robot import server_fallback_tool_call_id
from uipath_langchain.chat.hitl import (
    CANCELLED_RESULT,
    IS_CONVERSATIONAL_CLIENT_SIDE_TOOL,
    get_confirmation_schema,
)

from ._block_note import (
    STOPPED_TOOL_CALL,
    UNCHECKED_RESULT,
    closing_note,
    replaces_last_tool_results,
)
from .chat_guardrails import ChatGuardrails, ChatHoldBack
from .hold_back import HeldMessages, messages_in_update
from .messages import UiPathChatMessagesMapper

logger = logging.getLogger(__name__)

_STORAGE_NAMESPACE = "chat-delivery"
_STORAGE_KEY = "state"

ExchangeOutcome = Literal["reverted", "kept"]
Events = list[UiPathConversationMessageEvent]


@dataclass
class _Message:
    """An answer of the exchange, as far as the chat knows it."""

    calls: list[str] = field(default_factory=list)
    opened: bool = False
    text_done: bool = False
    ended: bool = False


@dataclass
class _Call:
    message_id: str
    name: str
    args: dict[str, Any]
    # Whether the tool has checks of its own; not known until it is reached.
    guarded: bool = True
    from_chat: bool = False
    sent: bool = False
    done: bool = False
    ran: bool = False
    # What the result sent to the chat said; it isn't kept after that.
    failed: bool = False
    declined: bool = False


class ChatDelivery:
    """The chat events of one guarded run, across its suspensions."""

    def __init__(
        self,
        guardrails: ChatGuardrails,
        mapper: UiPathChatMessagesMapper,
        runtime_id: str,
        storage: UiPathRuntimeStorageProtocol | None,
        record: ToolCallRecord,
        *,
        model_is_guarded: bool,
    ) -> None:
        self.hold_back = guardrails.hold_back
        # Only the start of a guarded model call releases what is held.
        self.hold_results = guardrails.hold_results and model_is_guarded
        self._mapper = mapper
        self._runtime_id = runtime_id
        self._storage = storage
        self._record = record
        self._held = HeldMessages()
        self._messages: dict[str, _Message] = {}
        self._calls: dict[str, _Call] = {}
        # The server call the chat has instead of one its local robot couldn't run.
        self._server_calls: dict[str, str] = {}
        self._streamed: set[str] = set()
        self._results: dict[str, ToolMessage] = {}
        self._finished: list[str] = []
        self._ran = False
        # A conversation's state still has the count of its last exchange until
        # this one's first step ends.
        self._counted = False

    async def message(
        self,
        message: BaseMessage,
        metadata: Mapping[str, Any] | None,
        namespace: Sequence[str],
    ) -> Events:
        """A message the graph streams."""
        if isinstance(message, ToolMessage):
            self._results[message.tool_call_id] = message
            if call := self._calls.get(message.tool_call_id):
                call.from_chat = _is_from_chat(message)
            return []
        if not isinstance(message, AIMessage) or message.id is None:
            return []
        # A model a tool calls answers the tool, not the user.
        if namespace and self._is_tool(namespace[0].split(":")[0]):
            return []
        if streams_tool_calls(metadata):
            self._streamed.add(message.id)
        if self.hold_back != ChatHoldBack.NONE:
            self._held.hold(message)
            return []
        try:
            events = await self._mapper.map_event(message, metadata) or []
        except Exception as e:
            logger.warning("Error mapping message event: %s", type(e).__name__)
            return []
        self._track(events)
        return events

    def _is_tool(self, node_name: str) -> bool:
        # The mapper doesn't know the tools inside a guardrail subgraph.
        return node_name in self._mapper.registered_tool_names or any(
            entry.tool.name == node_name for entry in self._record.entries.values()
        )

    def update(self, data: Mapping[str, Any], top_level: bool) -> None:
        """The state updates of steps that ended."""
        for update in data.values():
            if top_level and _initial_message_count(update) is not None:
                self._counted = True
            messages = messages_in_update(update)
            self._held.update(messages)
            for message in messages:
                if isinstance(message, AIMessage) and message.id in self._streamed:
                    self._register(message)
                elif top_level and isinstance(message, ToolMessage):
                    self._finish_call(message)

    def _finish_call(self, result: ToolMessage) -> None:
        call_id = result.tool_call_id
        call = self._calls.get(call_id)
        if (call is None and call_id not in self._results) or (call and call.done):
            return
        self._results[call_id] = result
        if call_id not in self._finished:
            self._finished.append(call_id)

    def step(self, task: Mapping[str, Any]) -> Events:
        """A step of the graph itself starting or ending.

        What a step produced is released by the next one that isn't a guardrail's:
        by then the checks inside it and after it have passed.
        """
        from uipath_langchain.guardrails.middlewares._grouping import (
            is_guardrail_node,
        )

        if "result" in task:
            if not task.get("error") and not task.get("interrupts"):
                self._held.step_ended()
            return []
        if "input" not in task or is_guardrail_node(task.get("name", "")):
            return []
        return self._release_ended_steps()

    def nested_step(self, task: Mapping[str, Any], namespace: Sequence[str]) -> Events:
        """A step inside another starting or ending.

        The model being called means its input passed, tool results included.
        """
        from uipath_langchain.agent.react.types import AgentGraphNode

        called = (
            "input" in task
            and task.get("name") == AgentGraphNode.LLM
            and [name.split(":")[0] for name in namespace] == [AgentGraphNode.AGENT]
        )
        return self._release_results() if called else []

    def tool_calls(self) -> Events:
        """Send the calls the tool nodes started or asked to have confirmed."""
        events: Events = []
        for entry in list(self._record.entries.values()):
            events += self._send_recorded(entry)
        return events

    def _send_recorded(self, entry: ToolCallEntry) -> Events:
        self._register(entry.message)
        call = self._calls.get(entry.call_id)
        if call is None:
            return []
        call.guarded = entry.guarded
        call.ran = call.ran or entry.executing
        self._ran = self._ran or entry.executing
        requested = entry.confirmation_requested
        confirmation = get_confirmation_schema(entry.tool, requested)
        if call.sent or not (entry.executing or confirmation is not None):
            return []
        # A tool inside a guardrail subgraph isn't found when the runtime starts.
        if confirmation is not None and not requested:
            self._mapper.tools_requiring_confirmation[call.name] = confirmation
        metadata = entry.tool.metadata or {}
        if metadata.get(IS_CONVERSATIONAL_CLIENT_SIDE_TOOL):
            self._mapper.client_side_tools.setdefault(
                call.name,
                {
                    "input_schema": None,
                    "output_schema": metadata.get("output_schema"),
                },
            )
        call.args = entry.args
        return self._send_call(entry.call_id, call, confirmation)

    def _register(self, message: AIMessage) -> None:
        if message.id is None or not message.tool_calls:
            return
        state = self._messages.setdefault(message.id, _Message())
        for tool_call in message.tool_calls:
            call_id = tool_call["id"]
            if call_id is None or call_id in self._calls:
                continue
            self._calls[call_id] = _Call(
                message.id, tool_call["name"], dict(tool_call["args"])
            )
            state.calls.append(call_id)

    def _open(self, message_id: str) -> Events:
        state = self._messages.setdefault(message_id, _Message())
        if state.opened:
            return []
        state.opened = True
        return [self._mapper.map_to_message_start_event(message_id)]

    def _end_if_complete(self, message_id: str) -> Events:
        state = self._messages[message_id]
        if (
            not state.opened
            or state.ended
            or not state.text_done
            or not all(self._calls[call_id].done for call_id in state.calls)
        ):
            return []
        state.ended = True
        return [self._mapper.map_to_message_end_event(message_id)]

    def _send_call(
        self, call_id: str, call: _Call, confirmation: dict[str, Any] | None = None
    ) -> Events:
        call.sent = True
        tool_call = ToolCall(name=call.name, args=call.args, id=call_id)
        events = self._mapper.map_tool_call_to_events(
            call.message_id, tool_call, confirmation
        )
        for event in events:
            self._hide_unchecked_trace(call, event)
        return self._open(call.message_id) + events

    def _hide_unchecked_trace(
        self, call: _Call, event: UiPathConversationMessageEvent
    ) -> None:
        """The trace has the output before the checks on it ran."""
        if (call.guarded or self.hold_results) and (
            event.tool_call and event.tool_call.start
        ):
            event.tool_call.start.metadata = {"traceHidden": True}

    def server_call(self, event: UiPathConversationMessageEvent) -> None:
        """The server call that starts after the local robot couldn't run one."""
        for call_id, call in self._calls.items():
            server_call_id = server_fallback_tool_call_id(call_id)
            if event.tool_call and event.tool_call.tool_call_id == server_call_id:
                self._server_calls[call_id] = server_call_id
                self._hide_unchecked_trace(call, event)

    def _end_call(
        self,
        call_id: str,
        call: _Call,
        content: Any,
        is_error: bool,
        *,
        replaces: bool,
        hide_trace: bool,
    ) -> UiPathConversationMessageEvent:
        call.done = True
        event = self._mapper.map_tool_result_to_event(
            call.message_id,
            self._server_calls.get(call_id, call_id),
            content,
            is_error,
        )
        # A second end only rewrites the stored result: it isn't for the chat,
        # which may not accept an end with no start.
        marks = {"resultReplaced": replaces, "traceHidden": hide_trace}
        if any(marks.values()) and event.tool_call and event.tool_call.end:
            event.tool_call.end.metadata = {k: True for k, on in marks.items() if on}
        return event

    def _send_result(self, call_id: str) -> Events:
        result = self._results.pop(call_id, None)
        call = self._calls.get(call_id)
        if result is None or call is None or call.done:
            return []
        self._ran = True
        events: Events = []
        if not call.sent:
            # Never started, and an error: it is for the model only, such as a
            # check that failed to run on arguments the chat must not see.
            if result.status == "error":
                call.done = True
                return self._end_if_complete(call.message_id)
            events += self._send_call(call_id, call)
        call.done = True
        call.failed = result.status == "error"
        call.declined = not call.ran and result.content == CANCELLED_RESULT
        from_chat = _is_from_chat(result)
        entry = self._record.entries.get(call_id)
        # The tool's checks may have changed it, and the trace has what the tool
        # returned. That isn't known when the run was paused in between.
        changed = call.guarded and (entry is None or entry.returned != result.content)
        if changed or not from_chat:
            events.append(
                self._end_call(
                    call_id,
                    call,
                    result.content,
                    result.status == "error",
                    replaces=from_chat,
                    hide_trace=changed,
                )
            )
        return events + self._end_if_complete(call.message_id)

    def _release_results(self) -> Events:
        finished, self._finished = self._finished, []
        events: Events = []
        for call_id in finished:
            events += self._send_result(call_id)
        return events

    def _release_text(self, messages: list[BaseMessage]) -> Events:
        events: Events = []
        for message in messages:
            if not isinstance(message, AIMessage) or message.id is None:
                continue
            if message.id in self._streamed:
                self._register(message)
            events += self._open(message.id)
            events += self._mapper.map_text_to_events(
                message.id, self._mapper._extract_text(message.content)
            )
            events.append(self._mapper.map_to_content_part_end_event(message.id))
            self._messages[message.id].text_done = True
            events += self._end_if_complete(message.id)
        return events

    def _release_ended_steps(self) -> Events:
        events: Events = []
        if self.hold_back == ChatHoldBack.TURN:
            events += self._release_text(self._held.release())
        return events if self.hold_results else events + self._release_results()

    def _track(self, events: Events) -> None:
        """Note what the mapper's own events did to their messages."""
        for event in events:
            state = self._messages.setdefault(event.message_id, _Message())
            state.opened = state.opened or event.start is not None
            state.ended = state.ended or event.end is not None
            if event.content_part is not None and event.content_part.end is not None:
                state.text_done = True

    def paused(self) -> Events:
        """The events to send before the result of a run that will be resumed."""
        return self.tool_calls() + self._release_ended_steps()

    def succeeded(self) -> Events:
        events = self.tool_calls()
        for call_id in list(self._results):
            events += self._send_result(call_id)
        self._finished = []
        events += self._release_text(self._held.release_all())
        # A call that never ran leaves its message open.
        for message_id, state in self._messages.items():
            if state.opened and not state.ended:
                state.ended = True
                events.append(self._mapper.map_to_message_end_event(message_id))
        return events

    def outcome(
        self, error: BaseException, state: Mapping[str, Any] | None
    ) -> ExchangeOutcome:
        """Whether the chat keeps the exchange a guardrail ended.

        Args:
            error: The error that ended the run. When it doesn't say what was
                blocked, it is taken to be the user's content: that would block
                every later turn if it were kept.
            state: The graph's state values, or ``None`` when they can't be read.
        """
        block = get_guardrail_block(error)
        if (
            state is None
            or (block is not None and block.from_agent)
            or self._ran
            or any(entry.executing for entry in self._record.entries.values())
            or _exchange_results(
                state, _initial_message_count(state) if self._counted else None
            )
        ):
            return "kept"
        return "reverted"

    def close(self, error: BaseException, state: Mapping[str, Any] | None) -> Events:
        """Close a kept exchange: end its calls and messages, then add the note."""
        block = get_guardrail_block(error)
        unchecked = _is_unchecked(error)
        note = closing_note(block, unchecked)

        events: Events = []
        for entry in list(self._record.entries.values()):
            if entry.executing:
                events += self._send_recorded(entry)

        replaced = (
            self._last_step_calls(state or {})
            if replaces_last_tool_results(block)
            else set()
        )
        # Held results the model never got to read: nothing checked them.
        not_checked = set(self._finished) - replaced if self.hold_results else set()
        for call_id in self._finished:
            if call_id not in replaced and call_id not in not_checked:
                events += self._send_result(call_id)
        if unchecked:
            not_checked |= replaced
            not_checked |= {
                call_id
                for call_id, call in self._calls.items()
                if _is_about_output(block, call.name)
            }
        for call_id, call in self._calls.items():
            if not call.sent or (call.done and call_id not in replaced):
                continue
            is_error = True
            if call_id in not_checked and call.ran:
                content = UNCHECKED_RESULT
                result = self._results.get(call_id)
                is_error = result.status == "error" if result else call.failed
            elif call_id in not_checked and self._was_declined(call_id, call):
                if call.done:
                    continue
                content, is_error = CANCELLED_RESULT, False
            elif call_id in replaced or _is_about(block, call.name):
                content = note
            else:
                content = STOPPED_TOOL_CALL
            events.append(
                self._end_call(
                    call_id,
                    call,
                    content,
                    is_error,
                    replaces=call.done or call.from_chat,
                    hide_trace=True,
                )
            )

        for message_id, message in self._messages.items():
            if not message.opened or message.ended:
                continue
            if not message.text_done:
                events.append(self._mapper.map_to_content_part_end_event(message_id))
            events.append(self._mapper.map_to_message_end_event(message_id))
            message.ended = True

        note_id = str(uuid4())
        return [
            *events,
            self._mapper.map_to_message_start_event(note_id),
            *self._mapper.map_text_to_events(note_id, note),
            self._mapper.map_to_content_part_end_event(note_id),
            self._mapper.map_to_message_end_event(note_id),
        ]

    def blocked_reply(
        self, error: BaseException, state: Mapping[str, Any] | None
    ) -> list[AIMessage]:
        """The answers of a reply the agent's own check stopped, with the note as
        their text: the conversation's next message sends them to the model."""
        block = get_guardrail_block(error)
        if block is None or block.scope != GuardrailScope.AGENT or not block.output:
            return []
        messages = (state or {}).get("messages") or []
        start = exchange_start(messages, _initial_message_count(state))
        note = closing_note(block, _is_unchecked(error))
        edits = [
            apply_text_edit(answer, note)
            for answer in reply(messages, start)
            if message_text(answer)
        ]
        return [answer for answer in edits if answer is not None]

    def _was_declined(self, call_id: str, call: _Call) -> bool:
        """Whether the user declined a call that never started."""
        if call.done:
            return call.declined
        # A result still in its tool's checks is only in the record.
        result = self._results.get(call_id)
        entry = self._record.entries.get(call_id)
        content = result.content if result else entry and entry.returned
        return content == CANCELLED_RESULT

    def _last_step_calls(self, state: Mapping[str, Any]) -> set[str]:
        """The calls of the last answer that has results in the conversation."""
        results: set[str] = set()
        for message in reversed(state.get("messages") or []):
            if isinstance(message, AIMessage):
                break
            if isinstance(message, ToolMessage):
                results.add(message.tool_call_id)
        return results

    async def load(self) -> None:
        """Take up what a suspended run left to send."""
        self._counted = True
        if self._storage is None:
            return
        saved = await self._storage.get_value(
            self._runtime_id, _STORAGE_NAMESPACE, _STORAGE_KEY
        )
        if not isinstance(saved, dict):
            return
        self._held.load(saved["held"])
        self._messages = {
            key: _Message(**value) for key, value in saved["messages"].items()
        }
        self._calls = {key: _Call(**value) for key, value in saved["calls"].items()}
        for call_id in self._calls if self._mapper.local_robot_processes else ():
            if server_call_id := await self._mapper.get_server_fallback_call(call_id):
                self._server_calls[call_id] = server_call_id
        self._streamed = set(saved["streamed"])
        self._ran = saved["ran"]
        for result in messages_from_dict(saved["results"]):
            if isinstance(result, ToolMessage):
                self._results[result.tool_call_id] = result
                self._finished.append(result.tool_call_id)

    async def save(self) -> None:
        """Keep what is left to send for the run's resumption.

        Results of unfinished steps aren't: they arrive again when the step ends.
        """
        await self._store(
            {
                "held": self._held.dump(),
                "messages": {k: asdict(v) for k, v in self._messages.items()},
                "calls": {k: asdict(v) for k, v in self._calls.items()},
                "streamed": sorted(self._streamed),
                "ran": self._ran,
                "results": messages_to_dict(
                    [self._results[call_id] for call_id in self._finished]
                ),
            }
        )
        if self._mapper.local_robot_processes:
            await self._mapper.set_message_ids_for_tool_calls(
                {
                    call_id: call.message_id
                    for call_id, call in self._calls.items()
                    if call.sent and not call.done
                }
            )

    async def clear(self) -> None:
        await self._store(None)

    async def _store(self, value: dict[str, Any] | None) -> None:
        if self._storage is not None:
            await self._storage.set_value(
                self._runtime_id, _STORAGE_NAMESPACE, _STORAGE_KEY, value
            )


def _is_from_chat(result: ToolMessage) -> bool:
    """Whether the chat produced the result, and so ended the call itself."""
    return bool(result.response_metadata.get(IS_CONVERSATIONAL_CLIENT_SIDE_TOOL))


def _is_about(block: GuardrailBlock | None, tool_name: str) -> bool:
    """Whether an unfinished call is what was blocked."""
    return block is not None and (block.policy or block.component == tool_name)


def _is_about_output(block: GuardrailBlock | None, tool_name: str) -> bool:
    """Whether what the tool returned is what was blocked."""
    return block is not None and block.output and block.component == tool_name


def _is_unchecked(error: BaseException) -> bool:
    return isinstance(error, AgentRuntimeError) and (
        error.error_info.code
        == AgentRuntimeError.full_code(
            AgentRuntimeErrorCode.TERMINATION_GUARDRAIL_ERROR
        )
    )


def _initial_message_count(values: Any) -> int | None:
    """The count in the graph's state, or in a node's update of it."""
    inner = values.get("inner_state") if isinstance(values, Mapping) else None
    if isinstance(inner, Mapping):
        return inner.get("initial_message_count")
    return getattr(inner, "initial_message_count", None)


def _exchange_results(state: Mapping[str, Any], count: int | None) -> list[ToolMessage]:
    """The tool results the conversation got during this exchange."""
    messages = state.get("messages") or []
    if count is None and not any(isinstance(m, HumanMessage) for m in messages):
        count = 0
    return [
        message
        for message in messages[exchange_start(messages, count) :]
        if isinstance(message, ToolMessage)
    ]
