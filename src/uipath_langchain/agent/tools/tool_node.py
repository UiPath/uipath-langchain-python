"""Tool node factory wiring directly to LangGraph's ToolNode."""

from collections.abc import Sequence
from inspect import signature
from typing import Any, Awaitable, Callable, Literal, Mapping

from langchain_core.messages.tool import ToolCall, ToolMessage
from langchain_core.tools import BaseTool
from langgraph._internal._runnable import RunnableCallable
from langgraph.errors import GraphBubbleUp
from langgraph.types import Command
from pydantic import BaseModel
from uipath.platform.resume_triggers import is_no_content_marker
from uipath.runtime.errors import UiPathErrorCategory

from uipath_langchain._utils._tool_call_record import (
    executing_tool_call,
    record_reached,
    record_returned,
)
from uipath_langchain._utils.durable_interrupt import tool_node_scope
from uipath_langchain.agent.exceptions import (
    AgentRuntimeError,
    AgentRuntimeErrorCode,
    AgentStartupError,
    AgentStartupErrorCode,
)
from uipath_langchain.agent.messages.message_utils import replace_tool_calls
from uipath_langchain.agent.react.types import AgentGraphState, ToolConfirmation
from uipath_langchain.agent.react.utils import (
    extract_current_tool_call_index,
    find_latest_ai_message,
)
from uipath_langchain.chat.hitl import (
    IS_CONVERSATIONAL_CLIENT_SIDE_TOOL,
    LOCAL_ROBOT_CAPABLE,
    REQUIRE_CONVERSATIONAL_CONFIRMATION,
    ConfirmationResult,
    cancelled_confirmation,
    request_conversational_tool_confirmation,
)

RETURN_FILE_ERRORS_TO_MODEL = "return_file_errors_to_model"

# the type safety can be improved with generics
ToolWrapperReturnType = dict[str, Any] | Command[Any] | None

ToolWrapperWithoutState = Callable[[BaseTool, ToolCall], ToolWrapperReturnType]
ToolWrapperWithState = Callable[[BaseTool, ToolCall, Any], ToolWrapperReturnType]
ToolWrapperType = ToolWrapperWithoutState | ToolWrapperWithState

AsyncToolWrapperWithoutState = Callable[
    [BaseTool, ToolCall], Awaitable[ToolWrapperReturnType]
]
AsyncToolWrapperWithState = Callable[
    [BaseTool, ToolCall, Any], Awaitable[ToolWrapperReturnType]
]
AsyncToolWrapperType = AsyncToolWrapperWithoutState | AsyncToolWrapperWithState

OutputType = dict[Literal["messages"], list[ToolMessage]] | Command[Any] | None


def _wrapper_needs_state(wrapper: ToolWrapperType | AsyncToolWrapperType) -> bool:
    """Check if wrapper function expects a state parameter."""
    params = list(signature(wrapper).parameters.values())
    return len(params) >= 3


class UiPathToolNode(RunnableCallable):
    """
    A ToolNode that can be used in a React agent graph.
    It extracts the tool call from the state messages and invokes the tool.
    It supports optional synchronous and asynchronous wrappers for custom processing.
    Generic over the state model.
    Args:
        tool: The tool to invoke.
        wrapper: An optional synchronous wrapper for custom processing.
        awrapper: An optional asynchronous wrapper for custom processing.

    Returns:
        A dict with ToolMessage or a Command.
    """

    def __init__(
        self,
        tool: BaseTool,
        wrapper: ToolWrapperType | None = None,
        awrapper: AsyncToolWrapperType | None = None,
    ):
        super().__init__(func=self._func, afunc=self._afunc, name=tool.name)
        self.tool = tool
        self.wrapper = wrapper
        self.awrapper = awrapper
        self.guarded = False

    def _func(self, state: AgentGraphState) -> OutputType:
        call = self._extract_tool_call(state)
        if call is None:
            return None

        self._record_reached(state, call)

        # prompt user for approval if tool requires confirmation
        conversational_confirmation = self._confirmation(state, call)
        if conversational_confirmation:
            if conversational_confirmation.cancelled:
                # tool confirmation rejected
                output = self._process_result(
                    call, conversational_confirmation.cancelled
                )
                self._record_returned(call, output)
                return output

        with executing_tool_call(call), tool_node_scope(self.tool):
            if self.wrapper:
                inputs = self._prepare_wrapper_inputs(
                    self.wrapper, self.tool, call, state
                )
                result = self.wrapper(*inputs)
            else:
                result = self.tool.invoke(call)
        output = self._process_result(call, result)
        if conversational_confirmation:
            # HITL approved - apply confirmation metadata to tool result message
            conversational_confirmation.annotate_result(output)
        self._record_returned(call, output)
        return output

    async def _afunc(self, state: AgentGraphState) -> OutputType:
        call = self._extract_tool_call(state)
        if call is None:
            return None

        self._record_reached(state, call)

        # prompt user for approval if tool requires confirmation
        conversational_confirmation = self._confirmation(state, call)
        if conversational_confirmation:
            if conversational_confirmation.cancelled:
                # tool confirmation rejected
                output = self._process_result(
                    call, conversational_confirmation.cancelled
                )
                self._record_returned(call, output)
                return output

        with executing_tool_call(call), tool_node_scope(self.tool):
            if self.awrapper:
                inputs = self._prepare_wrapper_inputs(
                    self.awrapper, self.tool, call, state
                )
                result = await self.awrapper(*inputs)
            else:
                result = await self.tool.ainvoke(call)
        output = self._process_result(call, result)
        if conversational_confirmation:
            # HITL approved - apply confirmation metadata to tool result message
            conversational_confirmation.annotate_result(output)
        self._record_returned(call, output)
        return output

    @property
    def requires_confirmation(self) -> bool:
        return bool((self.tool.metadata or {}).get(REQUIRE_CONVERSATIONAL_CONFIRMATION))

    def confirm(self, state: AgentGraphState) -> dict[str, Any] | None:
        """Ask the user about the current call ahead of running it.

        Returns the state update with the answer and the arguments as edited, or
        None when there is nothing left to ask.
        """
        call = self._extract_tool_call(state)
        message = find_latest_ai_message(state.messages)
        if call is None or message is None or self._answer(state, call) is not None:
            return None

        requested_id = getattr(state.inner_state, "confirmation_requested", None)
        requested = requested_id is not None and requested_id == call["id"]
        self._record_reached(state, call, requested)
        asked = call.copy()
        confirmation = request_conversational_tool_confirmation(
            asked, self.tool, requested
        )
        if confirmation is None:
            return None

        # Confirming sends the whole form back. Taken for an edit, the input that
        # tripped would be checked again, and added to the result.
        unchanged = requested and (
            _without_empty(asked["args"]) == _without_empty(call["args"])
        )
        answer = ToolConfirmation(
            tool_call_id=str(call["id"]),
            approved=confirmation.cancelled is None,
            edited=confirmation.args_modified and not unchanged,
        )
        update: dict[str, Any] = {"inner_state": {"tool_confirmation": answer}}
        if answer.edited:
            tool_calls = [asked if c is call else c for c in message.tool_calls]
            update["messages"] = [replace_tool_calls(message, tool_calls)]
        return update

    @staticmethod
    def _answer(state: AgentGraphState, call: ToolCall) -> ToolConfirmation | None:
        answer = getattr(state.inner_state, "tool_confirmation", None)
        return answer if answer and answer.tool_call_id == call["id"] else None

    def _confirmation(
        self, state: AgentGraphState, call: ToolCall
    ) -> ConfirmationResult | None:
        """What the user answered about the call, asking now if nobody did."""
        answer = self._answer(state, call)
        if answer is None:
            return request_conversational_tool_confirmation(call, self.tool)
        if not answer.approved:
            return cancelled_confirmation(call)
        return ConfirmationResult(
            cancelled=None, args_modified=answer.edited, approved_args=call["args"]
        )

    def _record_reached(
        self,
        state: AgentGraphState,
        call: ToolCall,
        confirmation_requested: bool = False,
    ) -> None:
        message = find_latest_ai_message(state.messages)
        if message is not None:
            record_reached(
                call, message, self.tool, self.guarded, confirmation_requested
            )

    @staticmethod
    def _record_returned(call: ToolCall, output: OutputType) -> None:
        update = output.update if isinstance(output, Command) else output
        if isinstance(update, dict):
            record_returned(call, update.get("messages") or [])

    def _extract_tool_call(self, state: AgentGraphState) -> ToolCall | None:
        """Extract the tool call from the state messages."""

        latest_ai_message = find_latest_ai_message(state.messages)
        if latest_ai_message is None:
            return None

        try:
            current_tool_call_index = extract_current_tool_call_index(
                state.messages, self.tool.name
            )
        except AgentRuntimeError:
            # Handle cases where AIMessage has no tool calls or other invalid states
            return None

        if current_tool_call_index is None:
            return None

        return latest_ai_message.tool_calls[current_tool_call_index]

    def _process_result(
        self, call: ToolCall, result: dict[str, Any] | Command[Any] | ToolMessage | None
    ) -> OutputType:
        """Process the tool result into a message format or return a Command.
        Strip NO_CONTENT markers into ToolMessages embedded in a Command.
        """
        if isinstance(result, Command):
            self._filter_result(result)
            return result
        elif isinstance(result, ToolMessage):
            if is_no_content_marker(result.content):
                result.content = ""
            return {"messages": [result]}
        else:
            content = "" if is_no_content_marker(result) else str(result)
            message = ToolMessage(
                content=content, name=call["name"], tool_call_id=call["id"]
            )
            return {"messages": [message]}

    @staticmethod
    def _filter_result(command: Command[Any]) -> None:
        """Strip NO_CONTENT markers from ToolMessages embedded in a Command."""
        update = getattr(command, "update", None)
        if not isinstance(update, dict):
            return
        messages = update.get("messages")
        if not messages:
            return
        for msg in messages:
            if isinstance(msg, ToolMessage) and is_no_content_marker(msg.content):
                msg.content = ""

    def _prepare_wrapper_inputs(
        self,
        wrapper: ToolWrapperType | AsyncToolWrapperType,
        tool: BaseTool,
        call: ToolCall,
        state: AgentGraphState,
    ) -> Sequence[Any]:
        """Prepare inputs for wrapper invocation based on its signature."""
        if _wrapper_needs_state(wrapper):
            filtered_state = self._filter_state(state, wrapper)
            return tool, call, filtered_state
        return tool, call

    def _filter_state(
        self, state: Any, wrapper: ToolWrapperType | AsyncToolWrapperType
    ) -> BaseModel:
        """Filter the state to the expected model type."""
        model_type = list(signature(wrapper).parameters.values())[2].annotation
        if not issubclass(model_type, BaseModel):
            raise AgentRuntimeError(
                code=AgentRuntimeErrorCode.TOOL_INVALID_WRAPPER_STATE,
                title="Wrapper state parameter must be a pydantic BaseModel subclass.",
                detail=f"Got {model_type.__name__} instead of BaseModel for wrapper state parameter.",
                category=UiPathErrorCategory.SYSTEM,
            )
        return model_type.model_validate(state, from_attributes=True)


_ToolErrorMessage = Callable[[Exception], str | None]


def _get_tool_error_result(
    e: Exception,
    state: AgentGraphState,
    tool_name: str,
    error_message: _ToolErrorMessage | None = None,
) -> OutputType | None:
    """Build an error ToolMessage for the current tool call, or return None to re-raise."""
    content = error_message(e) if error_message else str(e)
    if content is None:
        return None
    latest_ai_message = find_latest_ai_message(state.messages)
    if latest_ai_message is None:
        return None
    try:
        idx = extract_current_tool_call_index(state.messages, tool_name)
    except Exception:
        return None
    if idx is None:
        return None
    call = latest_ai_message.tool_calls[idx]
    return {
        "messages": [
            ToolMessage(
                content=content,
                name=call["name"],
                tool_call_id=call["id"],
                status="error",
            )
        ]
    }


def wrap_tools_with_error_handling(
    tool_nodes: Mapping[str, RunnableCallable],
    error_message: _ToolErrorMessage | None = None,
) -> dict[str, RunnableCallable]:
    """Wrap tool nodes to catch errors and return them as ToolMessages, rather than failing the entire graph execution.

    error_message maps an error to the ToolMessage content, or to None to let the error fail the graph.
    """
    return {
        tool_name: _wrap_tool_error_handling(tool_node, tool_name, error_message)
        for tool_name, tool_node in tool_nodes.items()
    }


def _wrap_tool_error_handling(
    tool_node: RunnableCallable,
    tool_name: str,
    error_message: _ToolErrorMessage | None = None,
) -> RunnableCallable:
    """Wrap a tool node to catch errors and return them as ToolMessages, rather than failing the entire graph execution.

    Catch and re-raise GraphBubbleUp, since LangGraph uses exceptions for interrupt control flow.
    This is so we don't swallow expected interrupts as tool errors.
    (https://langchain-ai.github.io/langgraph/concepts/human_in_the_loop/)
    """

    def _func(state: AgentGraphState) -> OutputType:
        try:
            return tool_node.invoke(state)
        except GraphBubbleUp:
            raise
        except Exception as e:
            result = _get_tool_error_result(e, state, tool_name, error_message)
            if result is None:
                raise
            return result

    async def _afunc(state: AgentGraphState) -> OutputType:
        try:
            return await tool_node.ainvoke(state)
        except GraphBubbleUp:
            raise
        except Exception as e:
            result = _get_tool_error_result(e, state, tool_name, error_message)
            if result is None:
                raise
            return result

    tool = getattr(tool_node, "tool", None)

    # For compiled guardrail subgraphs, the direct .tool is absent. Recover the
    # underlying tool only for local robot tools, so the runtime can still find them.
    # Other guarded tools stay as on main: recovering an authored client-side tool would
    # let the client run it on executingToolCall, before its input guardrails.
    if tool is None:
        inner = _resolve_tool_from_subgraph(tool_node, tool_name)
        if inner is not None and (inner.metadata or {}).get(LOCAL_ROBOT_CAPABLE):
            tool = inner

    # Preserve tool ref so the runtime can discover tool metadata
    # (confirmation requirements, client-side markers, etc.)
    metadata = getattr(tool, "metadata", None) or {}
    if isinstance(tool, BaseTool) and (
        metadata.get(REQUIRE_CONVERSATIONAL_CONFIRMATION)
        or metadata.get(IS_CONVERSATIONAL_CLIENT_SIDE_TOOL)
        or metadata.get(RETURN_FILE_ERRORS_TO_MODEL)
        or metadata.get(LOCAL_ROBOT_CAPABLE)
    ):
        return RunnableCallableWithTool(
            func=_func, afunc=_afunc, name=tool_name, tool=tool
        )

    return RunnableCallable(func=_func, afunc=_afunc, name=tool_name)


def _without_empty(value: Any) -> Any:
    """The value without the empty fields a confirmation form may add or drop."""
    if isinstance(value, list):
        return [_without_empty(item) for item in value]
    if not isinstance(value, dict):
        return value
    fields = {key: _without_empty(item) for key, item in value.items()}
    return {key: item for key, item in fields.items() if item not in (None, "", [], {})}


def _resolve_tool_from_subgraph(
    tool_node: RunnableCallable, tool_name: str
) -> BaseTool | None:
    """Recover the underlying BaseTool from a compiled guardrail subgraph.

    When a tool-scope guardrail wraps a process tool, the resulting compiled subgraph
    has no direct .tool attribute. The original tool node lives inside the subgraph's
    builder as the node named after the tool.
    """
    builder = getattr(tool_node, "builder", None)
    if builder is None:
        return None
    nodes = getattr(builder, "nodes", None)
    if not isinstance(nodes, Mapping) or tool_name not in nodes:
        return None
    inner_spec = nodes[tool_name]
    # StateGraph.nodes stores StateNodeSpec objects; the actual runnable is in .runnable
    tool = getattr(getattr(inner_spec, "runnable", None), "tool", None)
    return tool if isinstance(tool, BaseTool) else None


class RunnableCallableWithTool(RunnableCallable):
    """A RunnableCallable that preserves a reference to its underlying BaseTool."""

    def __init__(
        self,
        *,
        func: Callable[..., Any] | None,
        afunc: Callable[..., Awaitable[Any]] | None,
        name: str,
        tool: BaseTool,
    ):
        super().__init__(func=func, afunc=afunc, name=name)
        self.tool = tool


class ToolWrapperMixin:
    wrapper: ToolWrapperType | None = None
    awrapper: AsyncToolWrapperType | None = None

    def set_tool_wrappers(
        self,
        wrapper: ToolWrapperType | None = None,
        awrapper: AsyncToolWrapperType | None = None,
    ) -> None:
        """Define wrappers for the tool execution."""
        self.wrapper = wrapper
        self.awrapper = awrapper


def _describe_tool_origin(tool: BaseTool) -> str:
    """Name the resource a tool came from, for a name-collision message."""
    resource = (tool.metadata or {}).get("resource_name")
    return f"'{tool.name}' from resource '{resource}'" if resource else f"'{tool.name}'"


def create_tool_node(tools: Sequence[BaseTool]) -> dict[str, UiPathToolNode]:
    """Create individual ToolNode for each tool.

    Args:
        tools: Sequence of tools to create nodes for.

    Returns:
        Dict mapping tool.name -> UiPathToolNode.
        Each tool gets its own dedicated node for middleware composition.

    Raises:
        AgentStartupError: Two tools share a name. The name keys both this mapping
            and the flat tool list the model is given, so it has to be unique.
    """
    dict_mapping: dict[str, UiPathToolNode] = {}
    for tool in tools:
        if (clash := dict_mapping.get(tool.name)) is not None:
            raise AgentStartupError(
                code=AgentStartupErrorCode.INVALID_TOOL_CONFIG,
                title="Two tools share a name",
                detail=(
                    f"The agent exposes two tools named '{tool.name}': "
                    f"{_describe_tool_origin(clash.tool)} and "
                    f"{_describe_tool_origin(tool)}. Rename one of them so the "
                    f"model can tell the two tools apart."
                ),
                category=UiPathErrorCategory.USER,
            )
        if isinstance(tool, ToolWrapperMixin):
            dict_mapping[tool.name] = UiPathToolNode(
                tool,
                wrapper=tool.wrapper,
                awrapper=tool.awrapper,
            )
        else:
            dict_mapping[tool.name] = UiPathToolNode(tool, wrapper=None, awrapper=None)
    return dict_mapping
