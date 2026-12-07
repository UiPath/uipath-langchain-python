"""Answer a call to a tool the model was not given, before other tool middleware."""

import logging
from collections.abc import Awaitable, Callable
from typing import Any, cast

from deepagents.middleware.skills import disclosed_skill_tool_names
from langchain.agents.middleware import AgentMiddleware, AgentState
from langchain.agents.middleware.types import (
    ModelRequest,
    ModelResponse,
    ToolCallRequest,
)
from langchain_core.messages import AIMessage, ToolCall, ToolMessage
from langgraph.types import Command

from ..messages.message_utils import replace_tool_calls
from ..tools.utils import to_replayable_tool_name, unknown_tool_message
from .built_in_tools import _tool_name

logger = logging.getLogger(__name__)


class UnknownToolMiddleware(AgentMiddleware[AgentState[Any], Any]):
    """Answer an unknown tool call with a tool error and a provider-valid name.

    Every replacement renames all calls of the AIMessage, so replacements from
    parallel unknown calls are identical. Use one instance per agent: the tool
    names come from the agent's last model call.
    """

    def __init__(self) -> None:
        super().__init__()
        self._tool_names: list[str] = []

    def _record_tools(self, request: ModelRequest[Any]) -> None:
        self._tool_names = [n for t in request.tools if (n := _tool_name(t))]

    def wrap_model_call(
        self,
        request: ModelRequest[Any],
        handler: Callable[[ModelRequest[Any]], ModelResponse[Any]],
    ) -> Any:
        self._record_tools(request)
        return handler(request)

    async def awrap_model_call(
        self,
        request: ModelRequest[Any],
        handler: Callable[[ModelRequest[Any]], Awaitable[ModelResponse[Any]]],
    ) -> Any:
        self._record_tools(request)
        return await handler(request)

    def _answer(self, request: ToolCallRequest) -> Command[Any] | None:
        call = request.tool_call
        if request.tool is not None:
            return None
        if call["name"] in disclosed_skill_tool_names(request.state):
            return None
        logger.warning("The model called '%s', which is not a tool", call["name"])

        messages: list[AIMessage | ToolMessage] = []
        ai_message = next(
            (
                m
                for m in reversed(request.state["messages"])
                if isinstance(m, AIMessage)
                and any(c["id"] == call["id"] for c in m.tool_calls)
            ),
            None,
        )
        if ai_message is not None:
            renamed: list[ToolCall] = [
                {**c, "name": to_replayable_tool_name(c["name"])}
                for c in ai_message.tool_calls
            ]
            if renamed != list(ai_message.tool_calls):
                messages.append(replace_tool_calls(ai_message, renamed))
        messages.append(
            unknown_tool_message(
                to_replayable_tool_name(call["name"]),
                cast(str, call["id"]),
                self._tool_names,
            )
        )
        return Command(update={"messages": messages})

    def wrap_tool_call(
        self,
        request: ToolCallRequest,
        handler: Callable[[ToolCallRequest], ToolMessage | Command[Any]],
    ) -> ToolMessage | Command[Any]:
        return self._answer(request) or handler(request)

    async def awrap_tool_call(
        self,
        request: ToolCallRequest,
        handler: Callable[[ToolCallRequest], Awaitable[ToolMessage | Command[Any]]],
    ) -> ToolMessage | Command[Any]:
        return self._answer(request) or await handler(request)
