"""Runtime side of local robot execution for conversational agents.

A conversational low-code agent's RPA process tool may run on the user's own robot (see
agent/tools/local_robot.py for the tool side). The runtime creates a ConversationalLocalRobot
only when its graph has a local robot capable tool, so autonomous and coded agents never use it.
"""

import logging
from collections.abc import AsyncIterator, Awaitable, Callable, Iterable, Mapping
from typing import Any

from langchain_core.tools import BaseTool
from langgraph.types import Interrupt, StateSnapshot
from uipath.core.chat import (
    UiPathConversationExecutingToolCallEvent,
    UiPathConversationToolCallEvent,
)
from uipath.core.chat import (
    UiPathConversationMessageEvent as UiPathChatMessageEvent,
)
from uipath.platform.common import UiPathConfig
from uipath.runtime import UiPathRuntimeResult
from uipath.runtime.events import UiPathRuntimeMessageEvent

from uipath_langchain.agent.tools.local_robot import (
    LocalRobotProcess,
    exchange_local_robot_processes,
    is_local_execution_fallback,
    matches_configured_process,
    parse_local_robot_inputs,
)
from uipath_langchain.chat.hitl import LOCAL_ROBOT_CAPABLE
from uipath_langchain.runtime.messages import UiPathChatMessagesMapper

logger = logging.getLogger(__name__)


class ConversationalLocalRobot:
    """Local robot handling for one runtime: job inputs, executingToolCall and server fallbacks."""

    def __init__(self, tools: dict[str, BaseTool], chat: UiPathChatMessagesMapper):
        self.tools = tools
        self._chat = chat
        self._signaled_tool_calls: set[str] = set()

    @classmethod
    def create(
        cls, graph_tools: Iterable[BaseTool], chat: UiPathChatMessagesMapper
    ) -> "ConversationalLocalRobot | None":
        """Returns None unless a tool carries LOCAL_ROBOT_CAPABLE metadata.

        Only conversational low-code agents' RPA process tools carry the flag, so every other
        graph skips the local robot handling entirely.
        """
        tools = {
            tool.name: tool
            for tool in graph_tools
            if (getattr(tool, "metadata", None) or {}).get(LOCAL_ROBOT_CAPABLE)
        }
        return cls(tools, chat) if tools else None

    async def prepare(self, graph_input: Any, resuming: bool) -> None:
        """Sets exchange_local_robot_processes for the process tool.

        At job start the entries come from the job inputs and are saved for later resumes; on a
        resume they are loaded back. Either way they are filtered against this graph's tools.
        """
        if resuming:
            await self._chat.load_local_robot_processes()
            processes = self._filter(self._chat.local_robot_processes)
            exchange_local_robot_processes.set(processes)
            logger.log(
                logging.INFO if processes else logging.DEBUG,
                "[local-robot] Resuming; local robot tools: %s",
                list(processes),
            )
            return
        if self._chat.storage is None:
            logger.info("[local-robot] No storage; running process tools on the server")
            return
        parsed = (
            parse_local_robot_inputs(graph_input)
            if isinstance(graph_input, dict)
            else {}
        )
        local_robot_processes = self._filter(parsed)
        logger.log(
            logging.INFO if local_robot_processes else logging.DEBUG,
            "[local-robot] Job start; local robot tools: %s",
            {name: p["releaseKey"] for name, p in local_robot_processes.items()},
        )
        await self._chat.set_local_robot_processes(local_robot_processes)
        exchange_local_robot_processes.set(local_robot_processes)

    async def server_fallback_start_events(
        self,
        resume: Any,
        get_graph_state: Callable[[], Awaitable[StateSnapshot | None]],
    ) -> AsyncIterator[UiPathRuntimeMessageEvent]:
        """Starts the server call for each local call the client couldn't run.

        Runs before the resumed tool emits anything, so the client sees startToolCall before the
        server call's result. Each pairing is recorded after its start events are sent.
        """
        for (
            local_tool_call_id,
            server_tool_call_id,
            fallback_events,
        ) in await self._map_server_fallback_starts(resume, get_graph_state):
            for message_event in fallback_events:
                yield UiPathRuntimeMessageEvent(payload=message_event)
            await self._chat.record_server_fallback_call(
                local_tool_call_id, server_tool_call_id
            )

    def _filter(
        self, processes: Mapping[str, LocalRobotProcess]
    ) -> dict[str, LocalRobotProcess]:
        """Keep the entries for this graph's local robot capable tools that name their process.

        Each entry's process name and folder must match the tool's configured ones, so the
        chat mapper never marks a call for a mismatched entry client-side and it runs as a plain
        server call. This runs at job start and on every resume, the only places that set
        exchange_local_robot_processes, which the process tool reads.
        """
        filtered: dict[str, LocalRobotProcess] = {}
        for name, process in processes.items():
            tool = self.tools.get(name)
            if tool is None:
                logger.info(
                    "[local-robot] Dropped %s: not a local robot capable tool in this graph",
                    name,
                )
                continue
            metadata = tool.metadata or {}
            if not matches_configured_process(
                process,
                metadata.get("display_name"),
                metadata.get("folder_path"),
                UiPathConfig.folder_key,
            ):
                # Names and release key only: folder paths name the user's personal workspace.
                logger.warning(
                    "[local-robot] Dropped %s: the entry doesn't match the configured process and folder (release %s); running on the server",
                    name,
                    process["releaseKey"],
                )
                continue
            filtered[name] = process
        return filtered

    async def executing_events(
        self, result: UiPathRuntimeResult
    ) -> list[UiPathRuntimeMessageEvent]:
        """Emit executingToolCall for local robot interrupts so the client knows to run Robot.js.

        Called when the graph suspends, after guardrails have passed and the tool's durable_interrupt
        has fired. This is the equivalent of the mapper's executingToolCall for normal tools, but
        deferred to after guardrails — the same pattern confirmation uses via the chat runtime.
        """
        events: list[UiPathRuntimeMessageEvent] = []
        if not isinstance(result.output, dict):
            return events

        for interrupt_value in result.output.values():
            if not isinstance(interrupt_value, Mapping):
                continue
            local_exec = interrupt_value.get("local_execution")
            if not local_exec:
                continue
            tool_call_id = interrupt_value.get("tool_call_id")
            if not tool_call_id:
                continue
            tool_name = interrupt_value.get("tool_name")
            if tool_name not in self.tools:
                continue
            if tool_call_id in self._signaled_tool_calls:
                continue

            # Confirmed tools already received executingToolCall from the chat runtime
            # when the user approved the confirmation prompt. Emitting another one here
            # would cause the client to launch Robot.js a second time.
            if tool_name in self._chat.tools_requiring_confirmation:
                self._signaled_tool_calls.add(tool_call_id)
                continue

            message_id = await self._chat.peek_message_id_for_tool_call(tool_call_id)
            if not message_id:
                logger.warning(
                    "[local-robot] Could not find message id for tool call %s; skipping executingToolCall",
                    tool_call_id,
                )
                continue

            logger.info(
                "[local-robot] Emitting executingToolCall for %s (%s) after guardrails passed",
                tool_name,
                tool_call_id,
            )
            # The mapper already set isClientSideTool and localExecution on startToolCall.
            # Here we emit executingToolCall (with the tool input) to signal the client to start
            # Robot.js — deferred to after guardrails have passed.
            self._signaled_tool_calls.add(tool_call_id)
            events.append(
                UiPathRuntimeMessageEvent(
                    payload=UiPathChatMessageEvent(
                        message_id=message_id,
                        tool_call=UiPathConversationToolCallEvent(
                            tool_call_id=tool_call_id,
                            executing=UiPathConversationExecutingToolCallEvent(
                                input=interrupt_value.get("input"),
                            ),
                        ),
                    ),
                )
            )
        return events

    async def _map_server_fallback_starts(
        self,
        resume: Any,
        get_graph_state: Callable[[], Awaitable[StateSnapshot | None]],
    ) -> list[tuple[str, str, list[UiPathChatMessageEvent]]]:
        """Server call events for each local robot interrupt the client resumed as unavailable.

        The pending interrupt holds the local call's id, tool name and input (after any
        confirmation edits). The tool reads the same resume value to start the server job, so the
        runtime and the tool always agree on whether the call falls back.
        """
        if not isinstance(resume, Mapping):
            return []
        fallback_ids = [
            interrupt_id
            for interrupt_id, reply in resume.items()
            if is_local_execution_fallback(reply)
        ]
        if not fallback_ids:
            return []

        graph_state = await get_graph_state()
        pending = {
            interrupt.id: interrupt.value
            for interrupt in (graph_state.interrupts if graph_state else ())
            if isinstance(interrupt, Interrupt)
        }

        starts: list[tuple[str, str, list[UiPathChatMessageEvent]]] = []
        for interrupt_id in fallback_ids:
            request = pending.get(interrupt_id)
            if not isinstance(request, Mapping) or not request.get("local_execution"):
                continue
            local_tool_call_id = request.get("tool_call_id")
            tool_name = request.get("tool_name")
            if not local_tool_call_id or tool_name not in self.tools:
                continue
            mapped = await self._chat.map_server_fallback_start_events(
                local_tool_call_id, tool_name, request.get("input")
            )
            if mapped is None:
                continue
            server_tool_call_id, events = mapped
            logger.info(
                "[local-robot] Client couldn't run %s (%s) locally; starting server call %s",
                tool_name,
                local_tool_call_id,
                server_tool_call_id,
            )
            starts.append((local_tool_call_id, server_tool_call_id, events))
        return starts
