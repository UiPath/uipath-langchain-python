import contextvars
import logging
import os
from collections.abc import Iterator, Mapping
from typing import Any, AsyncGenerator
from uuid import uuid4

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.runnables.config import RunnableConfig
from langchain_core.tools import BaseTool
from langgraph.errors import EmptyInputError, GraphRecursionError, InvalidUpdateError
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import Command, Interrupt, StateSnapshot
from uipath.core.chat import (
    UiPathConversationExecutingToolCallEvent,
    UiPathConversationToolCallEvent,
)
from uipath.core.chat import (
    UiPathConversationMessageEvent as UiPathChatMessageEvent,
)
from uipath.runtime import (
    UiPathBreakpointResult,
    UiPathExecuteOptions,
    UiPathRuntimeResult,
    UiPathRuntimeStatus,
    UiPathRuntimeStorageProtocol,
    UiPathStreamOptions,
)
from uipath.runtime.errors import (
    UiPathBaseRuntimeError,
    UiPathErrorCategory,
    UiPathErrorCode,
)
from uipath.runtime.events import (
    UiPathRuntimeEvent,
    UiPathRuntimeMessageEvent,
    UiPathRuntimeStateEvent,
    UiPathRuntimeStatePhase,
)
from uipath.runtime.schema import UiPathRuntimeSchema

from uipath_langchain.agent.contracts.client_side_tools import ClientSideToolInfo
from uipath_langchain.agent.tools.local_robot import (
    LOCAL_ROBOT_CAPABLE,
    exchange_local_robot_processes,
    parse_local_robot_inputs,
)
from uipath_langchain.chat.hitl import (
    IS_CONVERSATIONAL_CLIENT_SIDE_TOOL,
    get_confirmation_schema,
)
from uipath_langchain.runtime.errors import LangGraphErrorCode, LangGraphRuntimeError
from uipath_langchain.runtime.messages import UiPathChatMessagesMapper
from uipath_langchain.runtime.schema import get_entrypoints_schema, get_graph_schema

from ._serialize import serialize_output

# Guarded import: ReferenceContext was added to uipath.tracing in a later release.
# Older installed packages lack it; the noop shim keeps the runtime loadable while
# silently disabling span propagation until the package is updated.
_noop_ref_ctx: contextvars.ContextVar[None] = contextvars.ContextVar(
    "_uipath_langchain_noop_ref_ctx", default=None
)


class _NoopReferenceContextAccessor:
    @staticmethod
    def get() -> None:
        return None

    @staticmethod
    def set(value: Any) -> "contextvars.Token[None]":
        return _noop_ref_ctx.set(None)

    @staticmethod
    def reset(token: Any) -> None:
        _noop_ref_ctx.reset(token)


ReferenceContext: Any = None
ReferenceContextAccessor: Any = _NoopReferenceContextAccessor
resolve_project_id: Any = None

try:
    from uipath.platform.common._span_utils import resolve_project_id
    from uipath.tracing import (
        ReferenceContext,
        ReferenceContextAccessor,
    )
except ImportError:
    pass

logger = logging.getLogger(__name__)


class UiPathLangGraphRuntime:
    """
    A runtime class for executing LangGraph graphs within the UiPath framework.
    """

    def __init__(
        self,
        graph: CompiledStateGraph[Any, Any, Any, Any],
        runtime_id: str | None = None,
        entrypoint: str | None = None,
        callbacks: list[BaseCallbackHandler] | None = None,
        storage: UiPathRuntimeStorageProtocol | None = None,
        metadata: dict[str, Any] | None = None,
    ):
        """
        Initialize the runtime.

        Args:
            graph: The CompiledStateGraph to execute
            runtime_id: Unique identifier for this runtime instance
            entrypoint: Optional entrypoint name (for schema generation)
            callbacks: Callbacks for the graph run, inherited by every run in it
            storage: Storage for chat message mapping
            metadata: Metadata for the graph run, inherited by every run in it
        """
        self.graph: CompiledStateGraph[Any, Any, Any, Any] = graph
        self.runtime_id: str = runtime_id or "default"
        self.entrypoint: str | None = entrypoint
        self.callbacks: list[BaseCallbackHandler] = callbacks or []
        self.metadata: dict[str, Any] = metadata or {}
        self.chat = UiPathChatMessagesMapper(self.runtime_id, storage)
        self.chat.tools_requiring_confirmation = self._get_tool_confirmation_info()
        self.chat.client_side_tools = self._get_client_side_tools()
        self._local_robot_capable_tools = self._get_local_robot_capable_tool_names()
        self._signaled_local_tool_calls: set[str] = set()
        self._middleware_node_names: set[str] = self._detect_middleware_nodes()

    def _push_reference_context(self) -> "contextvars.Token[Any]":
        """Append this runtime's own entry to the ambient ReferenceContext.

        Reads any parent context already in the accessor (e.g. set by an
        upstream middleware or the agents-python runtime), then appends a
        ``langgraph`` entry for this runtime.  Returns the ContextVar token
        so the caller can reset in a ``finally`` block.

        The entry must carry the id the span's ReferenceId resolves to, so the
        hierarchy leaf and ReferenceId name the same entity. ``_SpanUtils``
        derives ReferenceId as ``agentId or referenceId`` and overwrites
        ``agentId`` with ``resolve_project_id()`` — so that is the id to push,
        with ``UIPATH_AGENT_ID`` as the fallback for when it resolves to nothing.

        Returns a no-op token when the installed uipath package predates
        reference-context support.
        """
        if ReferenceContext is None:
            return ReferenceContextAccessor.set(None)
        env_agent_id = os.environ.get("UIPATH_AGENT_ID")
        hierarchy_id = (
            resolve_project_id() if resolve_project_id else None
        ) or env_agent_id
        agent_version = os.environ.get("UIPATH_PROCESS_VERSION") or None
        parent_ctx = ReferenceContextAccessor.get() or ReferenceContext.Empty
        try:
            ref_ctx = (
                parent_ctx.add("langgraph", hierarchy_id, agent_version)
                if hierarchy_id
                else parent_ctx
            )
        except ValueError:
            # Not a UUID (env-var sources are unvalidated). Skip this entry
            # rather than failing the run.
            ref_ctx = parent_ctx
        return ReferenceContextAccessor.set(ref_ctx)

    async def execute(
        self,
        input: dict[str, Any] | None = None,
        options: UiPathExecuteOptions | None = None,
    ) -> UiPathRuntimeResult:
        """Execute the graph with the provided input and configuration."""
        ref_ctx_token = self._push_reference_context()
        local_robot_token = exchange_local_robot_processes.set(None)
        try:
            graph_input = await self._get_graph_input(input, options)
            graph_config = self._get_graph_config()

            # Execute without streaming
            graph_output = await self.graph.ainvoke(
                graph_input,
                graph_config,
                interrupt_before=options.breakpoints if options else None,
            )

            # Get final state and create result
            result = await self._create_runtime_result(graph_config, graph_output)

            return result

        except Exception as e:
            raise self.create_runtime_error(e) from e
        finally:
            exchange_local_robot_processes.reset(local_robot_token)
            ReferenceContextAccessor.reset(ref_ctx_token)

    async def stream(
        self,
        input: dict[str, Any] | None = None,
        options: UiPathStreamOptions | None = None,
    ) -> AsyncGenerator[UiPathRuntimeEvent, None]:
        """
        Stream graph execution events in real-time.

        Yields UiPath UiPathRuntimeEvent instances (thin wrappers around framework data),
        then yields the final UiPathRuntimeResult as the last item.

        Yields:
            - UiPathRuntimeMessageEvent: Wraps framework messages (BaseMessage, chunks, etc.)
            - UiPathRuntimeStateEvent: Wraps framework state updates
            - Final event: UiPathRuntimeResult or UiPathBreakpointResult

        Example:
            async for event in runtime.stream():
                if isinstance(event, UiPathRuntimeResult):
                    # Last event is the result
                    print(f"Final result: {event}")
                elif isinstance(event, UiPathRuntimeMessageEvent):
                    # Access framework-specific message
                    message = event.payload  # BaseMessage or AIMessageChunk
                    print(f"Message: {message.content}")
                elif isinstance(event, UiPathRuntimeStateEvent):
                    # Access framework-specific state
                    state = event.payload
                    print(f"Node {event.node_name} updated: {state}")

        Raises:
            LangGraphRuntimeError: If execution fails
        """
        ref_ctx_token = self._push_reference_context()
        local_robot_token = exchange_local_robot_processes.set(None)
        try:
            graph_input = await self._get_graph_input(input, options)
            graph_config = self._get_graph_config()

            # Track final chunk for result creation
            final_chunk: dict[Any, Any] | None = None

            # Stream events from graph
            async for stream_chunk in self.graph.astream(
                graph_input,
                graph_config,
                interrupt_before=options.breakpoints if options else None,
                stream_mode=["messages", "updates", "tasks"],
                subgraphs=True,
            ):
                namespace, chunk_type, data = stream_chunk

                # Emit UiPathRuntimeMessageEvent for messages
                if chunk_type == "messages":
                    if isinstance(data, tuple) and not self._is_inside_tool_call(
                        namespace
                    ):
                        message, _ = data
                        try:
                            events = await self.chat.map_event(message)
                        except Exception as e:
                            logger.warning(f"Error mapping message event: {e}")
                            events = None
                        if events:
                            for mapped_event in events:
                                event = UiPathRuntimeMessageEvent(
                                    payload=mapped_event,
                                )
                                yield event

                # Emit UiPathRuntimeStateEvent for state updates
                elif chunk_type == "updates":
                    if isinstance(data, dict):
                        filtered_data = {
                            node_name: agent_data
                            for node_name, agent_data in data.items()
                            if not self._is_middleware_node(node_name)
                        }
                        if filtered_data:
                            final_chunk = filtered_data

                        # Emit state update event for each node
                        for node_name, agent_data in data.items():
                            if node_name in ("__metadata__",):
                                continue
                            state_event = UiPathRuntimeStateEvent(
                                payload=serialize_output(agent_data)
                                if isinstance(agent_data, dict)
                                else {},
                                node_name=node_name,
                                qualified_node_name=self._build_node_name(
                                    namespace,
                                    node_name,
                                ),
                            )
                            yield state_event
                elif chunk_type == "tasks":
                    if isinstance(data, dict):
                        task_name = data.get("name", "")

                        if "input" in data:
                            phase = UiPathRuntimeStatePhase.STARTED
                        elif "result" in data:
                            phase = (
                                UiPathRuntimeStatePhase.FAULTED
                                if data.get("error")
                                else UiPathRuntimeStatePhase.COMPLETED
                            )
                        else:
                            phase = None

                        if phase is not None:
                            state_event = UiPathRuntimeStateEvent(
                                payload=serialize_output(data),
                                node_name=task_name,
                                qualified_node_name=self._build_node_name(
                                    namespace,
                                    task_name,
                                ),
                                phase=phase,
                            )
                            yield state_event

            # Extract output from final chunk
            graph_output = self._extract_graph_result(final_chunk)

            # Get final state and create result
            result = await self._create_runtime_result(graph_config, graph_output)

            # When the graph suspends for a local robot interrupt, emit executingToolCall so the client
            # knows to run Robot.js. This fires after guardrails (the interrupt is inside the tool execution),
            # unlike the mapper's executingToolCall which fires before guardrails for non-confirmed tools.
            if (
                self._local_robot_capable_tools
                and result.status == UiPathRuntimeStatus.SUSPENDED
            ):
                for event in await self._emit_local_robot_executing_events(result):
                    yield event

            # Yield the final result as last event
            yield result

        except Exception as e:
            raise self.create_runtime_error(e) from e
        finally:
            exchange_local_robot_processes.reset(local_robot_token)
            ReferenceContextAccessor.reset(ref_ctx_token)

    async def get_schema(self) -> UiPathRuntimeSchema:
        """Get schema for this LangGraph runtime."""
        schema_details = get_entrypoints_schema(self.graph)

        return UiPathRuntimeSchema(
            filePath=self.entrypoint,
            uniqueId=str(uuid4()),
            type="agent",
            input=schema_details.schema["input"],
            output=schema_details.schema["output"],
            graph=get_graph_schema(self.graph, xray=1),
        )

    # This can be overriden by subclasses working with custom exception hierarchies
    def create_runtime_error(self, e: Exception) -> UiPathBaseRuntimeError:
        """Handle execution errors and create appropriate LangGraphRuntimeError."""
        if isinstance(e, LangGraphRuntimeError):
            return e

        detail = f"Error: {str(e)}"

        if isinstance(e, GraphRecursionError):
            return LangGraphRuntimeError(
                LangGraphErrorCode.GRAPH_LOAD_ERROR,
                "Graph recursion limit exceeded",
                detail,
                UiPathErrorCategory.USER,
            )

        if isinstance(e, InvalidUpdateError):
            return LangGraphRuntimeError(
                LangGraphErrorCode.GRAPH_INVALID_UPDATE,
                str(e),
                detail,
                UiPathErrorCategory.USER,
            )

        if isinstance(e, EmptyInputError):
            return LangGraphRuntimeError(
                LangGraphErrorCode.GRAPH_EMPTY_INPUT,
                "The input data is empty",
                detail,
                UiPathErrorCategory.USER,
            )

        return LangGraphRuntimeError(
            UiPathErrorCode.EXECUTION_ERROR,
            "Graph execution failed",
            detail,
            UiPathErrorCategory.USER,
        )

    def _get_graph_config(self) -> RunnableConfig:
        """Build graph execution configuration."""
        graph_config: RunnableConfig = {
            "configurable": {"thread_id": self.runtime_id},
            "callbacks": self.callbacks,
        }
        if self.metadata:
            graph_config["metadata"] = dict(self.metadata)

        # Add optional config from environment
        recursion_limit = os.environ.get("LANGCHAIN_RECURSION_LIMIT")
        max_concurrency = os.environ.get("LANGCHAIN_MAX_CONCURRENCY")

        if recursion_limit is not None:
            graph_config["recursion_limit"] = int(recursion_limit)
        if max_concurrency is not None:
            graph_config["max_concurrency"] = int(max_concurrency)

        return graph_config

    async def _get_graph_input(
        self,
        input: dict[str, Any] | None,
        options: UiPathExecuteOptions | None,
    ) -> Any:
        """Process and return graph input."""
        graph_input = input or {}
        if isinstance(graph_input, dict):
            messages = graph_input.get("messages", None)
            if messages and isinstance(messages, list):
                graph_input["messages"] = self.chat.map_messages(messages)
        if options and options.resume:
            if self._local_robot_capable_tools:
                await self.chat.load_local_robot_processes()
                processes = self._filter_local_robot_processes(
                    self.chat.local_robot_processes
                )
                exchange_local_robot_processes.set(processes)
                logger.info(
                    "[local-robot] Resuming; local robot tools: %s", list(processes)
                )
            return Command(resume=graph_input)
        if not self._local_robot_capable_tools:
            return graph_input
        if self.chat.storage is None:
            logger.info("[local-robot] No storage; running process tools on the server")
            return graph_input
        parsed = (
            parse_local_robot_inputs(graph_input)
            if isinstance(graph_input, dict)
            else {}
        )
        local_robot_processes = self._filter_local_robot_processes(parsed)
        logger.info(
            "[local-robot] Job start; local robot tools: %s",
            {name: p["releaseKey"] for name, p in local_robot_processes.items()},
        )
        await self.chat.set_local_robot_processes(local_robot_processes)
        exchange_local_robot_processes.set(local_robot_processes)
        return graph_input

    async def _get_graph_state(
        self,
        graph_config: RunnableConfig,
    ) -> StateSnapshot | None:
        """Get final graph state."""
        try:
            return await self.graph.aget_state(graph_config)
        except Exception:
            return None

    def _extract_graph_result(self, final_chunk: Any) -> Any:
        """
        Extract the result from a LangGraph output chunk according to the graph's output channels.

        Args:
            final_chunk: The final chunk from graph.astream()
            output_channels: The graph's output channel configuration

        Returns:
            The extracted result according to the graph's output_channels configuration
        """
        # Unwrap from subgraph tuple format if needed
        if isinstance(final_chunk, tuple) and len(final_chunk) == 2:
            final_chunk = final_chunk[1]

        # If the result isn't a dict or graph doesn't define output channels, return as is
        if not isinstance(final_chunk, dict):
            return final_chunk

        output_channels = self.graph.output_channels

        # Case 1: Single output channel as string
        if isinstance(output_channels, str):
            return final_chunk.get(output_channels, final_chunk)

        # Case 2: Multiple output channels as sequence
        elif hasattr(output_channels, "__iter__") and not isinstance(
            output_channels, str
        ):
            # Check which channels are present
            available_channels = [ch for ch in output_channels if ch in final_chunk]

            # If no available channels, output may contain the last_node name as key
            unwrapped_final_chunk = {}
            if not available_channels and len(final_chunk) == 1:
                potential_unwrap = next(iter(final_chunk.values()))
                if isinstance(potential_unwrap, dict):
                    unwrapped_final_chunk = potential_unwrap
                    available_channels = [
                        ch for ch in output_channels if ch in unwrapped_final_chunk
                    ]

            if available_channels:
                # Create a dict with the available channels
                return {
                    channel: final_chunk.get(channel)
                    or unwrapped_final_chunk.get(channel)
                    for channel in available_channels
                }

        # Fallback for any other case
        return final_chunk

    def _is_interrupted(self, state: StateSnapshot) -> bool:
        """Check if execution was interrupted (static or dynamic)."""
        # An execution is considered interrupted if there are any next nodes (static interrupt)
        # or if there are any dynamic interrupts present
        return bool(state.next) or bool(state.interrupts)

    async def _create_runtime_result(
        self,
        graph_config: RunnableConfig,
        graph_output: Any,
    ) -> UiPathRuntimeResult:
        """
        Get final graph state and create the execution result.

        Args:
            graph_config: The graph execution configuration
            graph_output: The graph execution output
        """
        # Get the final state
        graph_state = await self._get_graph_state(graph_config)

        # Check if execution was interrupted (static or dynamic)
        if graph_state and self._is_interrupted(graph_state):
            return await self._create_suspended_result(graph_state)
        else:
            # Normal completion
            return self._create_success_result(graph_output)

    async def _create_suspended_result(
        self,
        graph_state: StateSnapshot,
    ) -> UiPathRuntimeResult:
        """Create result for suspended execution."""
        interrupt_map: dict[str, Any] = {}

        if graph_state.interrupts:
            for interrupt in graph_state.interrupts:
                if isinstance(interrupt, Interrupt):
                    # Find which task this interrupt belongs to
                    for task in graph_state.tasks:
                        if task.interrupts and interrupt in task.interrupts:
                            # Only include if this task is still waiting for interrupt resolution
                            if task.interrupts and not task.result:
                                interrupt_map[interrupt.id] = interrupt.value
                            break

        # If we have dynamic interrupts, return suspended with interrupt map
        # The output is used to create the resume triggers
        if interrupt_map:
            return UiPathRuntimeResult(
                output=interrupt_map,
                status=UiPathRuntimeStatus.SUSPENDED,
            )
        else:
            # Static interrupt (breakpoint)
            return self._create_breakpoint_result(graph_state)

    def _create_breakpoint_result(
        self,
        graph_state: StateSnapshot,
    ) -> UiPathBreakpointResult:
        """Create result for execution paused at a breakpoint."""

        # Get next nodes - these are the nodes that will execute when resumed
        next_nodes = list(graph_state.next)

        # Determine breakpoint type and node
        if next_nodes:
            # Breakpoint is BEFORE these nodes (interrupt_before)
            breakpoint_type = "before"
            breakpoint_node = ", ".join(next_nodes)
        else:
            # Breakpoint is AFTER the last executed node (interrupt_after)
            # Get the last executed node from tasks
            breakpoint_type = "after"
            if graph_state.tasks:
                # Tasks contain the nodes that just executed
                # Get the last task's name
                breakpoint_node = graph_state.tasks[-1].name
            else:
                # Fallback if no tasks (shouldn't happen)
                breakpoint_node = "unknown"

        return UiPathBreakpointResult(
            breakpoint_node=breakpoint_node,
            breakpoint_type=breakpoint_type,
            current_state=serialize_output(graph_state.values) or {},
            next_nodes=next_nodes,
        )

    def _create_success_result(self, output: Any) -> UiPathRuntimeResult:
        """Create result for successful completion."""
        return UiPathRuntimeResult(
            output=serialize_output(output) or {},
            status=UiPathRuntimeStatus.SUCCESSFUL,
        )

    def _detect_middleware_nodes(self) -> set[str]:
        """
        Detect middleware nodes by their naming pattern.

        Middleware nodes always contain both:
        1. "Middleware" in the name (by convention)
        2. A dot "." separator (MiddlewareName.hook_name)

        Returns:
            Set of middleware node names
        """
        middleware_nodes: set[str] = set()

        for node_name in self.graph.nodes.keys():
            if "." in node_name and "Middleware" in node_name:
                middleware_nodes.add(node_name)

        return middleware_nodes

    def _iter_graph_tools(self) -> Iterator[BaseTool]:
        """Yield all BaseTool instances from compiled graph nodes."""
        for node_spec in self.graph.nodes.values():
            bound = getattr(node_spec, "bound", None)
            if bound is None:
                continue

            tool = getattr(bound, "tool", None)
            if isinstance(tool, BaseTool):
                yield tool
                continue

            tools_by_name = getattr(bound, "tools_by_name", None)
            if isinstance(tools_by_name, dict):
                for t in tools_by_name.values():
                    if isinstance(t, BaseTool):
                        yield t

    def _get_tool_confirmation_info(self) -> dict[str, Any]:
        """Build {tool_name: input_schema} for tools requiring confirmation."""
        schemas: dict[str, Any] = {}
        for tool in self._iter_graph_tools():
            schema = get_confirmation_schema(tool)
            if schema is not None:
                schemas[tool.name] = schema
        return schemas

    def _get_local_robot_capable_tool_names(self) -> set[str]:
        """Tool names that carry LOCAL_ROBOT_CAPABLE metadata in this graph.

        Only conversational low-code agents' RPA process tools carry the flag, so every other
        graph returns an empty set and skips the local robot handling entirely.
        """
        return {
            tool.name
            for tool in self._iter_graph_tools()
            if (getattr(tool, "metadata", None) or {}).get(LOCAL_ROBOT_CAPABLE)
        }

    def _filter_local_robot_processes(
        self, processes: dict[str, Any]
    ) -> dict[str, Any]:
        """Keep only entries whose tool name matches a LOCAL_ROBOT_CAPABLE tool in this graph."""
        filtered = {
            n: p for n, p in processes.items() if n in self._local_robot_capable_tools
        }
        dropped = len(processes) - len(filtered)
        if dropped:
            logger.info(
                "[local-robot] Dropped %d entries not in this graph's capable tools: %s",
                dropped,
                [n for n in processes if n not in self._local_robot_capable_tools],
            )
        return filtered

    async def _emit_local_robot_executing_events(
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
            if tool_call_id in self._signaled_local_tool_calls:
                continue

            # Confirmed tools already received executingToolCall from the chat runtime
            # when the user approved the confirmation prompt. Emitting another one here
            # would cause the client to launch Robot.js a second time.
            tool_name = interrupt_value.get("tool_name")
            if tool_name and tool_name in self.chat.tools_requiring_confirmation:
                self._signaled_local_tool_calls.add(tool_call_id)
                continue

            message_id = await self.chat.peek_message_id_for_tool_call(tool_call_id)
            if not message_id:
                logger.warning(
                    "[local-robot] Could not find message id for tool call %s; skipping executingToolCall",
                    tool_call_id,
                )
                continue

            logger.info(
                "[local-robot] Emitting executingToolCall for %s (%s) after guardrails passed",
                interrupt_value.get("tool_name"),
                tool_call_id,
            )
            # The mapper already set isClientSideTool and localExecution metadata on startToolCall.
            # Here we emit executingToolCall (with the tool input) to signal the client to start
            # Robot.js — deferred to after guardrails have passed.
            self._signaled_local_tool_calls.add(tool_call_id)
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

    def _get_client_side_tools(self) -> dict[str, ClientSideToolInfo]:
        """Build {tool_name: ClientSideToolInfo} for client-side tools."""
        tools: dict[str, ClientSideToolInfo] = {}
        for tool in self._iter_graph_tools():
            metadata = getattr(tool, "metadata", None) or {}
            if metadata.get(IS_CONVERSATIONAL_CLIENT_SIDE_TOOL):
                input_schema = None
                if (
                    hasattr(tool, "args_schema")
                    and tool.args_schema
                    and hasattr(tool.args_schema, "model_json_schema")
                ):
                    input_schema = tool.args_schema.model_json_schema()
                tools[tool.name] = {
                    "input_schema": input_schema,
                    "output_schema": metadata.get("output_schema"),
                }
        return tools

    def _is_middleware_node(self, node_name: str) -> bool:
        """Check if a node name represents a middleware node."""
        return node_name in self._middleware_node_names

    def _is_inside_tool_call(self, namespace: Any) -> bool:
        """Whether a chunk comes from a graph run by a tool, e.g. a deep agent subagent.

        Such a graph's messages belong to the tool, not to the agent's conversation.
        """
        if not isinstance(namespace, (tuple, list)):
            return False
        return any(
            isinstance(ns, str) and ns.split(":")[0] == "tools" for ns in namespace
        )

    def _build_node_name(self, namespace: Any, node_name: str) -> str:
        """Build a fully qualified node name with subgraph prefix from the namespace.

        When streaming with ``subgraphs=True``, LangGraph provides a namespace
        tuple that identifies the subgraph hierarchy a node belongs to. This
        method extracts the subgraph names and prepends them to the node name.

        Args:
            namespace: A tuple representing the subgraph hierarchy.
                - () for the root graph.
                - ("subgraph_name:node_id",) for a single-level subgraph.
                - ("subgraph_name:node_id", "nested:node_id") for nested subgraphs.
            node_name: The name of the node within its graph.

        Returns:
            The fully qualified node name. For example:
                - "agent" when called from the root graph.
                - "coder:generate" when called from the *coder* subgraph.
                - "coder:debugger:analyze" when called from *debugger* nested inside *coder*.
        """
        if not namespace:
            return node_name
        if not isinstance(namespace, (tuple, list)):
            return node_name
        parts = []
        for ns in namespace:
            if not isinstance(ns, str):
                continue
            if not ns:
                continue
            # Extract subgraph name (part before ':'), fall back to full string
            part = ns.split(":")[0] if ":" in ns else ns
            if part:
                parts.append(part)

        if not parts:
            return node_name

        prefix = ":".join(parts)
        return f"{prefix}:{node_name}"

    async def dispose(self) -> None:
        """Cleanup runtime resources."""
        pass
