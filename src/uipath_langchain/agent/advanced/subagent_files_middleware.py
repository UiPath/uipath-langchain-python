"""Hand the record of the files the LLM input checks sent between an agent and
the subagents it starts."""

import dataclasses
from collections.abc import Awaitable, Callable
from typing import Annotated, Any

from langchain.agents.middleware import AgentMiddleware, AgentState
from langchain.agents.middleware.types import PrivateStateAttr, ToolCallRequest
from langchain_core.messages import ToolMessage
from langgraph.runtime import Runtime
from langgraph.types import Command
from typing_extensions import NotRequired

from uipath_langchain.agent.attachments.job_attachments import merge_files_sent
from uipath_langchain.guardrails.middlewares._base import (
    files_sent_by_caller,
    report_files_sent,
)
from uipath_langchain.guardrails.middlewares._verdicts import _FILES_SENT_KEY


class _FilesSentState(AgentState[Any]):
    uipath_guardrail_files_sent: NotRequired[
        Annotated[dict[str, list[str]], PrivateStateAttr, merge_files_sent]
    ]


class SubagentFilesSentMiddleware(AgentMiddleware[_FilesSentState, Any]):
    """Share the record of the files this agent's checks sent with its subagents.

    A subagent starts from ``task``, or from ``task()`` inside ``eval``, and holds
    the caller's files, but deepagents neither hands it the caller's private state
    nor hands the subagent's back. The record stays private, so no input can set
    it. Each tool call runs with this agent's record, so a subagent's LLM input
    checks skip the files the caller sent; a subagent hands its own record back
    when it ends, the resumed run included, and the call adds it to this agent's,
    so this agent's checks skip the files the subagent sent.
    """

    state_schema = _FilesSentState

    @property
    def name(self) -> str:
        """The middleware's name."""
        return "uipath_subagent_files_sent"

    def wrap_tool_call(
        self,
        request: ToolCallRequest,
        handler: Callable[[ToolCallRequest], ToolMessage | Command[Any]],
    ) -> ToolMessage | Command[Any]:
        """Run the call with this agent's record; add what its subagents sent."""
        with files_sent_by_caller(request.state.get(_FILES_SENT_KEY)) as reported:
            result = handler(request)
        return _with_files_sent(result, reported)

    async def awrap_tool_call(
        self,
        request: ToolCallRequest,
        handler: Callable[[ToolCallRequest], Awaitable[ToolMessage | Command[Any]]],
    ) -> ToolMessage | Command[Any]:
        """Run the call with this agent's record; add what its subagents sent."""
        with files_sent_by_caller(request.state.get(_FILES_SENT_KEY)) as reported:
            result = await handler(request)
        return _with_files_sent(result, reported)

    def after_agent(
        self, state: _FilesSentState, runtime: Runtime[Any]
    ) -> dict[str, Any] | None:
        """Hand this run's record to the call that started it, if any."""
        report_files_sent(state.get(_FILES_SENT_KEY))
        return None

    async def aafter_agent(
        self, state: _FilesSentState, runtime: Runtime[Any]
    ) -> dict[str, Any] | None:
        """Hand this run's record to the call that started it, if any."""
        report_files_sent(state.get(_FILES_SENT_KEY))
        return None


def _with_files_sent(
    result: ToolMessage | Command[Any], reported: dict[str, list[str]]
) -> ToolMessage | Command[Any]:
    """The call's result, adding the record its subagents handed back."""
    if not reported:
        return result
    if isinstance(result, ToolMessage):
        return Command(update={"messages": [result], _FILES_SENT_KEY: dict(reported)})
    update = {} if result.update is None else result.update
    if isinstance(update, dict):
        merged = merge_files_sent(update.get(_FILES_SENT_KEY), reported)
        return dataclasses.replace(result, update={**update, _FILES_SENT_KEY: merged})
    return dataclasses.replace(
        result, update=[*update, (_FILES_SENT_KEY, dict(reported))]
    )
