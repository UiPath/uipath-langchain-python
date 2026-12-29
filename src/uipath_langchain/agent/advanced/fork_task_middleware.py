"""Mark where a fork's delegated task starts in the message deepagents gives it."""

from typing import Annotated, Any, NotRequired

from deepagents.middleware import subagents as _subagents
from langchain.agents.middleware import AgentMiddleware, AgentState
from langchain.agents.middleware.types import PrivateStateAttr
from langchain_core.messages import HumanMessage
from langgraph.runtime import Runtime

from ..messages.guardrail_payloads import FORK_TASK_STATE_KEY, ForkTask

# deepagents' private preamble; without it a fork's task message isn't marked.
FORK_TASK_PREAMBLE: str | None = getattr(_subagents, "_FORK_TASK_PREAMBLE", None)


class _ForkTaskState(AgentState[Any]):
    uipath_fork_task: NotRequired[Annotated[ForkTask, PrivateStateAttr]]


class ForkTaskMiddleware(AgentMiddleware[_ForkTaskState, Any]):
    """Record in the fork's state where its task message's description starts.

    deepagents sends a fork the parent's conversation, then one message of its
    preamble, the fork's own instructions and the description the parent wrote.
    LLM input checks read only the description, as an isolated subagent's first
    check does. Only a fork spec gets this middleware. The state key is private,
    so no input can set it.

    Args:
        instructions: The fork's own ``system_prompt``, as its spec declares it.
    """

    state_schema = _ForkTaskState

    def __init__(self, instructions: str | None) -> None:
        """Expect the task message deepagents builds for these instructions."""
        self._prefix: str | None = None
        if FORK_TASK_PREAMBLE is not None:
            self._prefix = (
                f"{FORK_TASK_PREAMBLE}{instructions}\n\n"
                if instructions
                else FORK_TASK_PREAMBLE
            )

    def before_agent(
        self, state: _ForkTaskState, runtime: Runtime[Any]
    ) -> dict[str, Any] | None:
        """Record the fork's task message, if it has one."""
        if self._prefix is None or state.get(FORK_TASK_STATE_KEY) is not None:
            return None
        messages = state["messages"]
        task = messages[-1] if messages else None
        if (
            not isinstance(task, HumanMessage)
            or task.id is None
            or not isinstance(task.content, str)
            or not task.content.startswith(self._prefix)
        ):
            return None
        recorded = ForkTask(message_id=task.id, start=len(self._prefix))
        return {FORK_TASK_STATE_KEY: recorded}

    async def abefore_agent(
        self, state: _ForkTaskState, runtime: Runtime[Any]
    ) -> dict[str, Any] | None:
        """Record the fork's task message, if it has one."""
        return self.before_agent(state, runtime)
