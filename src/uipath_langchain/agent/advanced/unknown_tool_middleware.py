"""Answer a call to a tool the model was not given, before other tool middleware."""

import logging
from collections.abc import Awaitable, Callable
from typing import Any, cast

from deepagents.middleware.skills import disclosed_skill_tool_names
from langchain.agents.middleware import AgentMiddleware, AgentState
from langchain.agents.middleware.types import ToolCallRequest
from langchain_core.messages import AIMessage, ToolCall, ToolMessage
from langgraph.types import Command

from ..messages.message_utils import replace_tool_calls
from ..tools.utils import to_replayable_tool_name, unknown_tool_message

logger = logging.getLogger(__name__)


class UnknownToolMiddleware(AgentMiddleware[AgentState[Any], Any]):
    """Answer an unknown tool call with a tool error and a provider-valid name.

    Every replacement renames the calls of the AIMessage the tool node can't
    resolve, so replacements from parallel unknown calls are identical.
    """

    def _answer(self, request: ToolCallRequest) -> Command[Any] | None:
        call = request.tool_call
        if request.tool is not None:
            return None
        known = {tool.name for tool in request.runtime.tools}
        known |= disclosed_skill_tool_names(request.state)
        if call["name"] in known:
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
                c
                if c["name"] in known
                else {**c, "name": to_replayable_tool_name(c["name"], known)}
                for c in ai_message.tool_calls
            ]
            if renamed != list(ai_message.tool_calls):
                messages.append(replace_tool_calls(ai_message, renamed))
        messages.append(
            unknown_tool_message(
                to_replayable_tool_name(call["name"], known), cast(str, call["id"])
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
