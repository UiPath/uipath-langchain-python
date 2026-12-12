"""The low-code agent's guard subgraphs, with the shared guardrail logic in their nodes.

Each function returns what its ``guardrails_subgraph`` counterpart returns: the
plain node when no guardrail applies, else a subgraph with the same node names,
order and routes. A check node evaluates and saves a failed verdict; the action
nodes act on it, so a resume replays only the node that waits.
"""

from collections.abc import Mapping
from typing import Any

from langgraph._internal._runnable import RunnableCallable
from pydantic import BaseModel

from ._builder import ReactAgentGuardrails


def guarded_init(
    init_node: tuple[str, Any],
    guardrails: ReactAgentGuardrails,
    input_schema: type[BaseModel] | None = None,
) -> Any:
    """The INIT node, followed by the Agent input checks."""
    raise NotImplementedError


def guarded_llm(
    llm_node: tuple[str, Any],
    guardrails: ReactAgentGuardrails,
    input_schema: type[BaseModel] | None = None,
) -> Any:
    """The LLM node between the LLM input and output checks."""
    raise NotImplementedError


def guarded_tools(
    tool_nodes: Mapping[str, RunnableCallable],
    guardrails: ReactAgentGuardrails,
    input_schema: type[BaseModel] | None = None,
) -> dict[str, RunnableCallable]:
    """Each tool node between the Tool input and output checks naming it."""
    raise NotImplementedError


def guarded_terminate(
    terminate_node: tuple[str, Any],
    guardrails: ReactAgentGuardrails,
    input_schema: type[BaseModel] | None = None,
) -> Any:
    """The TERMINATE node, followed by the Agent output checks."""
    raise NotImplementedError
