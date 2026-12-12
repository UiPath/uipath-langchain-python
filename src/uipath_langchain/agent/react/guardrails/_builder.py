"""Convert ``agent.json`` guardrails for the low-code agent's guard nodes.

The low-code graph keeps its nodes. Each guardrail's check and action nodes run
the shared guardrail logic through ``GuardrailStages`` (see ``_host``).
"""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from langchain_core.tools import BaseTool
from uipath.agent.models.agent import AgentGuardrail
from uipath.core.guardrails import DeterministicGuardrail
from uipath.platform.guardrails import BuiltInValidatorGuardrail

from uipath_langchain.guardrails.middlewares._stages import (
    GuardrailOptions,
    GuardrailStages,
)

LOW_CODE_OPTIONS = GuardrailOptions(
    termination_mode=True,
    raw_evaluation_errors=True,
    files_rejection_is_user_error=True,
    rule_span_shows_rules=True,
    action_span_links_rule_check=True,
    filter_span_reason=False,
    formatted_block_error=True,
    escalate_span_without_review=False,
    container_execution_id=False,
    block_cause=False,
)


@dataclass(frozen=True)
class ReactGuardrail:
    """One ``agent.json`` guardrail as the guard nodes run it.

    Attributes:
        guardrail: The guardrail, with a custom one converted to its rules.
        action: The low-code action taken on a violation.
        stages: The shared check and action of this guardrail.
    """

    guardrail: BuiltInValidatorGuardrail | DeterministicGuardrail
    action: Any
    stages: GuardrailStages


@dataclass(frozen=True)
class ReactAgentGuardrails:
    """The guardrails of a low-code agent, in ``agent.json`` order."""

    guardrails: tuple[ReactGuardrail, ...] = ()


def build_react_agent_guardrails(
    guardrails: Sequence[AgentGuardrail] | None,
    tools: Sequence[BaseTool] = (),
    *,
    for_evals: bool = False,
) -> ReactAgentGuardrails:
    """Convert ``agent.json`` guardrails for the low-code agent.

    Every guardrail is converted before those disabled for evaluations are
    dropped, so an invalid one fails the start of an evaluation too.

    Args:
        guardrails: The agent definition's guardrails.
        tools: The agent's tools.
        for_evals: Whether the run is an evaluation.

    Returns:
        What ``create_agent(guardrails=...)`` takes to run them on the shared logic.

    Raises:
        AgentStartupError: A custom guardrail's configuration is invalid.
    """
    raise NotImplementedError
