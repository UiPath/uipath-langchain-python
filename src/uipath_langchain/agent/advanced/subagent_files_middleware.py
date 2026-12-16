"""Hand a subagent the record of the files its caller's LLM input checks sent."""

from collections.abc import Awaitable, Callable
from typing import Any

from langchain.agents.middleware import AgentMiddleware, AgentState
from langchain.agents.middleware.types import ToolCallRequest
from langchain_core.messages import ToolMessage
from langgraph.types import Command

from uipath_langchain.guardrails.middlewares._base import files_sent_by_caller
from uipath_langchain.guardrails.middlewares._verdicts import _FILES_SENT_KEY


class SubagentFilesSentMiddleware(AgentMiddleware[AgentState[Any], Any]):
    """Run each tool call with the record of the files this agent's checks sent.

    A subagent starts from ``task``, or from ``task()`` inside ``eval``, and holds
    the caller's files, but deepagents doesn't hand it the caller's private state.
    The record stays private, so no input can set it; the subagent's LLM input
    checks read it from the call instead and skip the files the caller sent.
    """

    @property
    def name(self) -> str:
        """The middleware's name."""
        return "uipath_subagent_files_sent"

    def wrap_tool_call(
        self,
        request: ToolCallRequest,
        handler: Callable[[ToolCallRequest], ToolMessage | Command[Any]],
    ) -> ToolMessage | Command[Any]:
        """Run the call with this agent's record of sent files."""
        with files_sent_by_caller(request.state.get(_FILES_SENT_KEY)):
            return handler(request)

    async def awrap_tool_call(
        self,
        request: ToolCallRequest,
        handler: Callable[[ToolCallRequest], Awaitable[ToolMessage | Command[Any]]],
    ) -> ToolMessage | Command[Any]:
        """Run the call with this agent's record of sent files."""
        with files_sent_by_caller(request.state.get(_FILES_SENT_KEY)):
            return await handler(request)
