"""Configured tool argument bindings for advanced agents.

A low-code tool can bind an argument to a static value, an agent input, or a
text, array or object built from inputs (``argument_properties`` on the tool).
The standard llm node applies those bindings around every model call with
``StaticArgsHandler``: it binds the model to schemas that pin the bound fields
and writes the resolved values into the returned tool calls. ``create_deep_agent``
binds tools as given, so without this middleware the model is free to fill a
bound field with anything and nothing overwrites it.
"""

from collections.abc import Awaitable, Callable, Mapping, Sequence
from typing import Any, cast

from langchain.agents.middleware import AgentMiddleware, ModelRequest, ModelResponse
from langchain_core.messages import AIMessage
from langchain_core.tools import BaseTool
from uipath.agent.models.agent import (
    AgentToolArgumentArgumentProperties,
    AgentToolTextBuilderArgumentProperties,
    TextTokenType,
)
from uipath.runtime.errors import UiPathErrorCategory

from uipath_langchain.agent.exceptions import (
    AgentRuntimeError,
    AgentRuntimeErrorCode,
    AgentStartupError,
    AgentStartupErrorCode,
)
from uipath_langchain.agent.tools.static_args import (
    StaticArgsHandler,
    StaticArgsResolution,
    has_argument_bindings,
)

from .code_interpreter import is_code_interpreter_middleware
from .guardrails._escalate import AGENT_INPUT_STATE_KEY, AgentInputStateMiddleware


def build_static_args_middleware(
    tools: Sequence[BaseTool],
) -> list[AgentMiddleware[Any, Any]]:
    """The static-args middleware for ``tools``, ready to splice into a middleware list.

    Pass the list in both ``middleware`` and ``subagent_middleware`` of
    :func:`~uipath_langchain.agent.advanced.create_advanced_agent_graph` or
    :func:`~uipath_langchain.agent.advanced.create_conversational_advanced_agent_graph`:
    deepagents hands a subagent the parent's tools, so a subagent without it would
    call a bound tool with the model's value. In ``middleware`` it goes after the
    middleware that should see the tool calls with the bound values written in,
    such as guardrails, and before the code interpreter, which then runs bound
    tools with the bound values.

    Args:
        tools: The agent's tools.

    Returns:
        One middleware when any tool carries argument bindings, else an empty list,
        so an agent without bindings keeps its graph unchanged.
    """
    if not any(has_argument_bindings(tool) for tool in tools):
        return []
    return [StaticArgsMiddleware()]


def check_static_args_order(middleware: Sequence[AgentMiddleware[Any, Any]]) -> None:
    """Reject a static-args middleware placed after the code interpreter.

    The code interpreter runs the tools of the model request it receives, so it
    has to receive the request after this middleware has swapped in the tools
    that apply the bindings. Listed later, it runs the original tools with the
    script's arguments.

    Raises:
        AgentStartupError: If a :class:`StaticArgsMiddleware` follows a code
            interpreter middleware.
    """
    interpreter_seen = False
    for item in middleware:
        if is_code_interpreter_middleware(item):
            interpreter_seen = True
        elif interpreter_seen and isinstance(item, StaticArgsMiddleware):
            raise AgentStartupError(
                code=AgentStartupErrorCode.INVALID_AGENT_CONFIG,
                title="Middleware out of order",
                detail=(
                    "StaticArgsMiddleware must come before the code interpreter "
                    "middleware, or tools called from the code interpreter run "
                    "without their configured argument bindings."
                ),
                category=UiPathErrorCategory.SYSTEM,
            )


def _binds_agent_input(tool: BaseTool) -> bool:
    """Whether a binding of ``tool`` reads the agent input."""
    if not has_argument_bindings(tool):
        return False
    return any(
        isinstance(props, AgentToolArgumentArgumentProperties)
        or (
            isinstance(props, AgentToolTextBuilderArgumentProperties)
            and any(token.type == TextTokenType.VARIABLE for token in props.tokens)
        )
        for props in tool.argument_properties.values()
    )


class StaticArgsMiddleware(AgentInputStateMiddleware):
    """Apply configured tool argument bindings around every deep-agent model call.

    On the request, each tool with bindings is swapped in ``request.tools`` for one
    whose schema pins the bound fields and that writes the resolved values over
    its input when run; the tool node still runs the original. On the response,
    the resolved values are written into the returned tool calls, so the tool
    receives the configured value whatever the model produced. A middleware
    inside this one that runs the request's tools itself, such as the code
    interpreter, runs the swapped-in tools.

    Bindings to agent inputs read the run's input from the state key that
    :class:`AgentInputStateMiddleware` declares. The graph builders fill it from the
    invocation's input, and deepagents copies it into every subagent it dispatches.
    The resolution is kept while the input is unchanged and redone when it changes;
    each model call applies the resolution it was bound with.
    """

    def __init__(self) -> None:
        super().__init__()
        self._handler = StaticArgsHandler()

    def _prepare_request(
        self, request: ModelRequest[Any]
    ) -> tuple[ModelRequest[Any], StaticArgsResolution | None]:
        tools = [tool for tool in request.tools if isinstance(tool, BaseTool)]
        if not any(has_argument_bindings(tool) for tool in tools):
            return request, None

        state = cast(Mapping[str, Any], request.state)
        if AGENT_INPUT_STATE_KEY not in state:
            input_bound = sorted(t.name for t in tools if _binds_agent_input(t))
            if input_bound:
                raise AgentRuntimeError(
                    code=AgentRuntimeErrorCode.STATE_ERROR,
                    title="Agent input missing from the agent state",
                    detail=(
                        f"Tools {input_bound} bind arguments to agent inputs, but "
                        f"the agent state has no '{AGENT_INPUT_STATE_KEY}' to read "
                        "them from. Build the agent with a graph builder that keeps "
                        "the input in state for an AgentInputStateMiddleware."
                    ),
                    category=UiPathErrorCategory.SYSTEM,
                )
        agent_input: Mapping[str, Any] = state.get(AGENT_INPUT_STATE_KEY) or {}
        resolution = self._handler.resolution_for(agent_input)
        bound_by_name = {
            original.name: bound
            for original, bound in zip(tools, resolution.bind(tools), strict=True)
            if bound is not original
        }
        if bound_by_name:
            request = request.override(
                tools=[
                    bound_by_name.get(tool.name, tool)
                    if isinstance(tool, BaseTool)
                    else tool
                    for tool in request.tools
                ]
            )
        return request, resolution

    @staticmethod
    def _apply_to_response(
        resolution: StaticArgsResolution | None, response: ModelResponse[Any]
    ) -> None:
        if resolution is None:
            return
        for message in response.result:
            if isinstance(message, AIMessage) and message.tool_calls:
                resolution.apply_to_response(message.tool_calls)

    def wrap_model_call(
        self,
        request: ModelRequest[Any],
        handler: Callable[[ModelRequest[Any]], ModelResponse[Any]],
    ) -> ModelResponse[Any]:
        request, static_args = self._prepare_request(request)
        response = handler(request)
        self._apply_to_response(static_args, response)
        return response

    async def awrap_model_call(
        self,
        request: ModelRequest[Any],
        handler: Callable[[ModelRequest[Any]], Awaitable[ModelResponse[Any]]],
    ) -> ModelResponse[Any]:
        request, static_args = self._prepare_request(request)
        response = await handler(request)
        self._apply_to_response(static_args, response)
        return response
