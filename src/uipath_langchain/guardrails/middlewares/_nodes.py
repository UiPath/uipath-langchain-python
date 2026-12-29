"""Middleware classes that run guardrail checks and actions as graph nodes."""

import inspect
from collections.abc import Awaitable, Callable, Mapping
from typing import Any, cast

from langchain.agents.middleware import (
    AgentMiddleware,
    AgentState,
    ModelRequest,
)
from langgraph.runtime import Runtime
from langgraph.types import Command

from ._verdicts import _OutputActionState

ModelHandler = Callable[[ModelRequest], Awaitable[Any]]


_HOOK_STAGES = {
    (True, True): "pre_and_post",
    (True, False): "pre",
    (False, True): "post",
}


StateHook = Callable[[Mapping[str, Any]], dict[str, Any] | None]


class _ModelGuardrailHook(AgentMiddleware):
    """One guardrail's checks around the model call."""

    state_schema = _OutputActionState

    def __init__(
        self,
        name: str,
        wrap: Callable[[ModelRequest, ModelHandler], Awaitable[Any]],
        before: StateHook | None = None,
        after: StateHook | None = None,
    ) -> None:
        super().__init__()
        self._hook_name = name
        self._wrap = wrap
        self._before = before
        self._after = after

    @property
    def name(self) -> str:
        """The hook's name, unique per guardrail and stage."""
        return self._hook_name

    async def awrap_model_call(self, request: ModelRequest, handler: Any) -> Any:
        """Check the model's input and output around ``handler``."""
        return await self._wrap(request, handler)


class _WithInputCheck(_ModelGuardrailHook):
    """An input check whose action may pause the run, in the node before the model."""

    async def abefore_model(
        self, state: AgentState[Any], runtime: Runtime
    ) -> dict[str, Any] | None:
        """Check the input; resuming a paused action re-runs only this node."""
        assert self._before is not None
        return self._before(state)


class _WithOutputAction(_ModelGuardrailHook):
    """Output actions that may pause the run, in the node after the model."""

    async def aafter_model(
        self, state: AgentState[Any], runtime: Runtime
    ) -> dict[str, Any] | None:
        """Run the action the output check left for this node, if any."""
        assert self._after is not None
        return self._after(state)


class _WithInputCheckAndOutputAction(_WithInputCheck, _WithOutputAction):
    """Both of the above."""


NodeUpdate = dict[str, Any] | Command[Any] | None


NodeHook = Callable[[Mapping[str, Any]], NodeUpdate | Awaitable[NodeUpdate]]


class _GuardrailNode(AgentMiddleware):
    """A check or an action in a node of its own, for actions that may pause."""

    state_schema = _OutputActionState

    def __init__(self, name: str, run: NodeHook) -> None:
        super().__init__()
        self._node_name = name
        self._hook = run

    async def _run(
        self, state: Mapping[str, Any], hook: NodeHook | None = None
    ) -> dict[str, Any] | None:
        update = (hook or self._hook)(state)
        if inspect.isawaitable(update):
            update = await update
        # LangGraph applies a node's Command as it does a dict: a released tool
        # result replays the tool's own writes, which may share a key.
        return cast(dict[str, Any] | None, update)

    @property
    def name(self) -> str:
        """The node's name, unique per guardrail, stage and role."""
        return self._node_name


class _BeforeAgentNode(_GuardrailNode):
    async def abefore_agent(
        self, state: AgentState[Any], runtime: Runtime
    ) -> dict[str, Any] | None:
        """Run the check or action before the agent."""
        return await self._run(state)


class _AfterAgentNode(_GuardrailNode):
    async def aafter_agent(
        self, state: AgentState[Any], runtime: Runtime
    ) -> dict[str, Any] | None:
        """Run the check or action after the agent."""
        return await self._run(state)


class _BeforeModelNode(_GuardrailNode):
    async def abefore_model(
        self, state: AgentState[Any], runtime: Runtime
    ) -> dict[str, Any] | None:
        """Run the check or action before the model."""
        return await self._run(state)


class _AfterModelNode(_GuardrailNode):
    async def aafter_model(
        self, state: AgentState[Any], runtime: Runtime
    ) -> dict[str, Any] | None:
        """Run the check or action after the model."""
        return await self._run(state)


class _ToolInputActionNode(_AfterModelNode):
    """Acts on the tool calls after the model; notes reviewed edits to the model."""

    def __init__(
        self,
        name: str,
        run: NodeHook,
        model_request: Callable[[ModelRequest], ModelRequest],
    ) -> None:
        super().__init__(name, run)
        self._model_request = model_request

    async def awrap_model_call(self, request: ModelRequest, handler: Any) -> Any:
        """Call the model with the request the action's record shapes."""
        return await handler(self._model_request(request))


class _ToolOutputNode(_GuardrailNode):
    """A tool result step before the next model call, and one when the run ends.

    ``after_agent`` hooks run in reverse list order, so the instance that checks
    before the model acts when the run ends, and the other way round.
    """

    def __init__(
        self, name: str, before_model: NodeHook, after_agent: NodeHook
    ) -> None:
        super().__init__(name, before_model)
        self._at_end = after_agent

    async def abefore_model(
        self, state: AgentState[Any], runtime: Runtime
    ) -> dict[str, Any] | None:
        """Before the model reads the tool results."""
        return await self._run(state)

    async def aafter_agent(
        self, state: AgentState[Any], runtime: Runtime
    ) -> dict[str, Any] | None:
        """When the run ends without another model call."""
        return await self._run(state, self._at_end)


class _ToolOutputActionNode(_ToolOutputNode):
    """Also, when a run starts, remove the results an earlier run left unreviewed."""

    def __init__(
        self,
        name: str,
        before_model: NodeHook,
        after_agent: NodeHook,
        before_agent: NodeHook,
    ) -> None:
        super().__init__(name, before_model, after_agent)
        self._at_start = before_agent

    async def abefore_agent(
        self, state: AgentState[Any], runtime: Runtime
    ) -> dict[str, Any] | None:
        """A resume doesn't run this node: a review still held is unfinished."""
        return await self._run(state, self._at_start)
