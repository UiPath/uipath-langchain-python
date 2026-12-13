"""The custom-rule guardrails of a low-code agent on the guard nodes."""

from collections.abc import Sequence

from langchain_core.tools import BaseTool
from uipath.agent.models.agent import AgentCustomGuardrail
from uipath.core.guardrails import DeterministicGuardrail

from uipath_langchain.agent.guardrails.guardrails_factory import (
    _convert_agent_custom_guardrail_to_deterministic,
    _require_tool_scope,
)


def custom_rules(
    guardrail: AgentCustomGuardrail, tools: Sequence[BaseTool]
) -> DeterministicGuardrail:
    """The rules an ``agent.json`` custom guardrail checks, run locally.

    Converted as the old builder converts them; Tool scope only.

    Args:
        guardrail: The ``agent.json`` custom guardrail.
        tools: The agent's tools, whose schemas the rules' fields refer to.

    Returns:
        The guardrail the check node evaluates.

    Raises:
        AgentStartupError: The guardrail's configuration is invalid.
    """
    converted = _convert_agent_custom_guardrail_to_deterministic(guardrail, list(tools))
    _require_tool_scope(converted)
    return converted
