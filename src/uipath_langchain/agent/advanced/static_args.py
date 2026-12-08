"""Configured tool argument bindings for advanced agents.

A low-code tool can bind an argument to a static value, an agent input, or a
text, array or object built from inputs (``argument_properties`` on the tool).
The standard llm node applies those bindings around every model call with
``StaticArgsHandler``: it binds the model to schemas that pin the bound fields
and writes the resolved values into the returned tool calls. ``create_deep_agent``
binds tools as given, so without this middleware the model is free to fill a
bound field with anything and nothing overwrites it.
"""

from __future__ import annotations

import logging
from collections.abc import Awaitable, Callable, Mapping, Sequence
from typing import Any, cast

from langchain.agents.middleware import AgentMiddleware, ModelRequest, ModelResponse
from langchain_core.messages import AIMessage
from langchain_core.tools import BaseTool

from uipath_langchain.agent.tools.static_args import (
    StaticArgsHandler,
    StaticArgsResolution,
    has_argument_bindings,
)

from .guardrails._escalate import AGENT_INPUT_STATE_KEY, AgentInputStateMiddleware

logger = logging.getLogger(__name__)


def build_static_args_middleware(
    tools: Sequence[BaseTool],
) -> list[AgentMiddleware[Any, Any]]:
    """The static-args middleware for ``tools``, ready to splice into a middleware list.

    Pass the list in both ``middleware`` and ``subagent_middleware`` of
    :func:`~uipath_langchain.agent.advanced.create_advanced_agent_graph` or
    :func:`~uipath_langchain.agent.advanced.create_conversational_advanced_agent_graph`,
    after the caller's own middleware: deepagents hands a subagent the parent's
    tools, so a subagent without it would call a bound tool with the model's value.

    Args:
        tools: The agent's tools.

    Returns:
        One middleware when any tool carries argument bindings, else an empty list,
        so an agent without bindings keeps its graph unchanged.
    """
    if not any(has_argument_bindings(tool) for tool in tools):
        return []
    return [StaticArgsMiddleware()]


class StaticArgsMiddleware(AgentInputStateMiddleware):
    """Apply configured tool argument bindings around every deep-agent model call.

    On the request, each tool with bindings is swapped in ``request.tools`` for a
    copy whose schema pins the bound fields; the tool node still runs the original.
    On the response, the resolved values are written into the returned tool calls,
    so the tool receives the configured value whatever the model produced.

    Bindings to agent inputs read the run's input from the state key that
    :class:`AgentInputStateMiddleware` declares. The graph builders fill it from the
    invocation's input, and deepagents copies it into every subagent it dispatches.
    The resolution is kept while the input is unchanged and redone when it changes;
    each model call applies the resolution it was bound with.
    """

    def __init__(self) -> None:
        super().__init__()
        self._handler = StaticArgsHandler()
        self._reported_missing_input = False

    def _prepare_request(
        self, request: ModelRequest[Any]
    ) -> tuple[ModelRequest[Any], StaticArgsResolution | None]:
        tools = [tool for tool in request.tools if isinstance(tool, BaseTool)]
        if not any(has_argument_bindings(tool) for tool in tools):
            return request, None

        state = cast(Mapping[str, Any], request.state)
        if AGENT_INPUT_STATE_KEY not in state and not self._reported_missing_input:
            self._reported_missing_input = True
            logger.warning(
                "The agent input is not in the graph state, so tool arguments bound "
                "to agent inputs resolve to nothing; static values still apply"
            )
        agent_input: Mapping[str, Any] = state.get(AGENT_INPUT_STATE_KEY) or {}
        resolution = self._handler.resolution_for(agent_input)
        pinned_by_name = {
            original.name: pinned
            for original, pinned in zip(tools, resolution.pin(tools), strict=True)
            if pinned is not original
        }
        if pinned_by_name:
            request = request.override(
                tools=[
                    pinned_by_name.get(tool.name, tool)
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
