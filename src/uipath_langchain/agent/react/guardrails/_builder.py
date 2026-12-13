"""Convert ``agent.json`` guardrails for the low-code agent's guard nodes.

The low-code graph keeps its nodes. Each guardrail's check and action nodes run
the shared guardrail logic through ``GuardrailStages`` (see ``_host``).
"""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from langchain_core.tools import BaseTool
from uipath.agent.models.agent import (
    AgentBuiltInValidatorGuardrail,
    AgentCustomGuardrail,
    AgentGuardrail,
    AgentGuardrailBlockAction,
    AgentGuardrailEscalateAction,
    AgentGuardrailFilterAction,
    AgentGuardrailLogAction,
    AgentUnknownGuardrail,
)
from uipath.core.guardrails import DeterministicGuardrail
from uipath.platform.guardrails import BuiltInValidatorGuardrail

from uipath_langchain.agent.guardrails.guardrails_factory import log_severity_level
from uipath_langchain.agent.guardrails.utils import _sanitize_selector_tool_names
from uipath_langchain.guardrails.middlewares._stages import (
    GuardrailOptions,
    GuardrailStages,
    HostedGuardrail,
)

from ._actions import LowCodeAction, LowCodeBlockAction, LowCodeLogAction
from ._escalation import escalate_action
from ._filter import filter_action
from ._rules import custom_rules

EVALUATION_LOGGER = "uipath_langchain.agent.guardrails.guardrail_nodes"
"""The old check nodes' logger, which the lines of a low-code check keep."""

LOW_CODE_OPTIONS = GuardrailOptions(
    termination_mode=True,
    raw_evaluation_errors=True,
    files_rejection_is_user_error=True,
    rule_span_shows_rules=True,
    rule_span_after_evaluation=True,
    action_span_links_rule_check=True,
    filter_span_reason=False,
    formatted_block_error=True,
    escalate_span_without_review=False,
    container_execution_id=False,
    block_cause=False,
    evaluation_logger=EVALUATION_LOGGER,
    observed=True,
    unevaluated_evidence=True,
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
    converted = [
        (definition, react)
        for definition in guardrails or []
        if (react := _convert(definition, tools)) is not None
    ]
    return ReactAgentGuardrails(
        guardrails=tuple(
            react
            for definition, react in converted
            if not for_evals or getattr(definition, "enabled_for_evals", True)
        )
    )


def _convert(
    definition: AgentGuardrail, tools: Sequence[BaseTool]
) -> ReactGuardrail | None:
    """One guardrail as the guard nodes run it; ``None`` when the old builder skips it."""
    if isinstance(definition, AgentUnknownGuardrail):
        return None
    guardrail: BuiltInValidatorGuardrail | DeterministicGuardrail
    if isinstance(definition, AgentCustomGuardrail):
        guardrail = custom_rules(definition, tools)
    else:
        guardrail = definition
        _sanitize_selector_tool_names(guardrail.selector)
    action = _convert_action(definition)
    if action is None:
        return None
    selector = guardrail.selector
    hosted = HostedGuardrail(
        guardrail,
        action,
        scopes=list(selector.scopes) if selector else [],
        tool_names=selector.match_names if selector else None,
        options=LOW_CODE_OPTIONS,
    )
    return ReactGuardrail(guardrail, action, GuardrailStages(hosted))


def _convert_action(
    definition: AgentBuiltInValidatorGuardrail | AgentCustomGuardrail,
) -> LowCodeAction | None:
    """The low-code action of ``definition``; ``None`` for an unknown action."""
    action = definition.action
    name = definition.name
    converted: LowCodeAction
    if isinstance(action, AgentGuardrailBlockAction):
        converted = LowCodeBlockAction(
            title="Guardrail violation",
            detail=(
                f"Execution was blocked by guardrail [{name}], with reason: "
                f"{action.reason}"
            ),
            configured_reason=action.reason,
        )
    elif isinstance(action, AgentGuardrailLogAction):
        converted = LowCodeLogAction(
            severity_level=log_severity_level(action.severity_level),
            message=action.message,
        )
    elif isinstance(action, AgentGuardrailEscalateAction):
        converted = escalate_action(name, action)
    elif isinstance(action, AgentGuardrailFilterAction):
        converted = filter_action(name, action)
    else:
        return None
    return converted
