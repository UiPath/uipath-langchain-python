"""Mark where a fork's delegated task starts in the message deepagents gives it."""

from typing import Any

from deepagents.middleware import subagents as _subagents
from langchain.agents.middleware import AgentMiddleware, AgentState
from langchain_core.messages import HumanMessage
from langgraph.runtime import Runtime

from ..messages.guardrail_payloads import FORK_TASK_START

# deepagents' private names; without them a fork's task message isn't marked.
FORK_TASK_PREAMBLE: str | None = getattr(_subagents, "_FORK_TASK_PREAMBLE", None)
FORKED_CONTEXT_KEY: str | None = getattr(_subagents, "_FORKED_CONTEXT_KEY", None)


class ForkTaskMiddleware(AgentMiddleware[AgentState[Any], Any]):
    """Mark the task message of one fork with where its description starts.

    deepagents sends a fork the parent's conversation, then one message of its
    preamble, the fork's own instructions and the description the parent wrote.
    LLM input checks read only the description, as an isolated subagent's first
    check does.

    Args:
        instructions: The fork's own ``system_prompt``, as its spec declares it.
    """

    def __init__(self, instructions: str | None) -> None:
        """Expect the task message deepagents builds for these instructions."""
        self._forked_key = FORKED_CONTEXT_KEY
        self._prefix: str | None = None
        if FORK_TASK_PREAMBLE is not None and FORKED_CONTEXT_KEY is not None:
            self._prefix = (
                f"{FORK_TASK_PREAMBLE}{instructions}\n\n"
                if instructions
                else FORK_TASK_PREAMBLE
            )

    def before_agent(
        self, state: AgentState[Any], runtime: Runtime[Any]
    ) -> dict[str, Any] | None:
        """Mark the fork's task message, if this is a fork and it has one."""
        if self._prefix is None or self._forked_key is None:
            return None
        if not state.get(self._forked_key):
            return None
        messages = state["messages"]
        task = messages[-1] if messages else None
        if (
            not isinstance(task, HumanMessage)
            or not isinstance(task.content, str)
            or not task.content.startswith(self._prefix)
            or FORK_TASK_START in task.additional_kwargs
        ):
            return None
        marked = task.model_copy(
            update={
                "additional_kwargs": {
                    **task.additional_kwargs,
                    FORK_TASK_START: len(self._prefix),
                }
            }
        )
        return {"messages": [marked]}

    async def abefore_agent(
        self, state: AgentState[Any], runtime: Runtime[Any]
    ) -> dict[str, Any] | None:
        """Mark the fork's task message, if this is a fork and it has one."""
        return self.before_agent(state, runtime)
