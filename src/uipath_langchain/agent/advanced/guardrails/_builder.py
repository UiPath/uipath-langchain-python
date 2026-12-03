"""Convert ``agent.json`` guardrails into middleware for the main agent and subagents."""

import logging
import re
from collections.abc import Sequence
from typing import Any, NamedTuple

from langchain.agents.middleware import AgentMiddleware
from langchain_core.tools import BaseTool
from uipath.agent.models.agent import (
    AgentBuiltInValidatorGuardrail,
    AgentCustomGuardrail,
    AgentGuardrail,
    AgentGuardrailBlockAction,
    AgentGuardrailEscalateAction,
    AgentGuardrailFilterAction,
    AgentGuardrailLogAction,
    AgentGuardrailSeverityLevel,
    ArgumentEmailRecipient,
    ArgumentGroupNameRecipient,
)
from uipath.core.guardrails import DeterministicGuardrail
from uipath.platform.guardrails import BuiltInValidatorGuardrail, GuardrailScope
from uipath.platform.guardrails.decorators import (
    BlockAction,
    GuardrailAction,
    LogAction,
    LoggingSeverityLevel,
)

from uipath_langchain.agent.guardrails.guardrails_factory import (
    _convert_agent_custom_guardrail_to_deterministic,
    _require_tool_scope,
)
from uipath_langchain.agent.tools.utils import sanitize_tool_name

from ._deterministic import AgentJsonDeterministicGuardrailMiddleware
from ._escalate import AgentInputStateMiddleware, _convert_escalate_action
from ._filter import FilterAction
from ._middleware import AgentJsonGuardrailMiddleware

logger = logging.getLogger(__name__)

_SUBAGENT_SCOPES = (GuardrailScope.LLM, GuardrailScope.TOOL)

_SEVERITY_LEVELS = {
    AgentGuardrailSeverityLevel.ERROR: LoggingSeverityLevel.ERROR,
    AgentGuardrailSeverityLevel.WARNING: LoggingSeverityLevel.WARNING,
    AgentGuardrailSeverityLevel.INFO: LoggingSeverityLevel.INFO,
}

Middleware = AgentMiddleware[Any, Any]


class AdvancedAgentGuardrails(NamedTuple):
    """Guardrail middleware for the main agent and subagents."""

    main: list[Middleware]
    subagents: list[Middleware]


def build_advanced_agent_guardrails(
    guardrails: Sequence[AgentGuardrail] | None,
    tools: Sequence[BaseTool] = (),
    *,
    for_evals: bool = False,
) -> AdvancedAgentGuardrails:
    """Convert ``agent.json`` guardrails into middleware for an advanced agent.

    Args:
        guardrails: The agent definition's guardrails.
        tools: The agent's tools.
        for_evals: Whether the run is an evaluation.

    Returns:
        The main agent's and the subagents' middleware.
    """
    main: list[Middleware] = []
    subagents: list[Middleware] = []
    reads_agent_input = False
    for index, guardrail in enumerate(guardrails or []):
        if for_evals and not getattr(guardrail, "enabled_for_evals", True):
            continue
        hooks = _convert_guardrail(guardrail, index, tools)
        if hooks is None:
            continue
        main.extend(hooks.main)
        subagents.extend(hooks.subagents)
        reads_agent_input = reads_agent_input or _reads_agent_input(guardrail)

    if reads_agent_input:
        main.append(AgentInputStateMiddleware())
        if subagents:
            subagents.append(AgentInputStateMiddleware())
    return AdvancedAgentGuardrails(main=main, subagents=subagents)


def _convert_guardrail(
    guardrail: AgentGuardrail, index: int, tools: Sequence[BaseTool]
) -> AdvancedAgentGuardrails | None:
    """One guardrail's hooks, or ``None`` if it can't be converted."""
    checked: BuiltInValidatorGuardrail | DeterministicGuardrail
    middleware_class: type[AgentJsonGuardrailMiddleware]
    if isinstance(guardrail, AgentBuiltInValidatorGuardrail):
        checked, middleware_class = guardrail, AgentJsonGuardrailMiddleware
    elif isinstance(guardrail, AgentCustomGuardrail):
        checked = _convert_agent_custom_guardrail_to_deterministic(
            guardrail, list(tools)
        )
        _require_tool_scope(checked)
        middleware_class = AgentJsonDeterministicGuardrailMiddleware
    else:
        logger.warning("Guardrail has an unknown type; skipped.")
        return None

    action = _convert_action(guardrail)
    if action is None:
        return None

    scopes = list(checked.selector.scopes) if checked.selector else []
    hook_name = f"{_node_safe(guardrail.name)}_{index}"
    tool_names = _tool_names(checked, tools)

    def hooks(on: list[GuardrailScope]) -> list[Middleware]:
        if not on:
            return []
        return list(middleware_class(checked, action, on, hook_name, tool_names))

    return AdvancedAgentGuardrails(
        main=hooks(scopes),
        subagents=hooks([s for s in scopes if s in _SUBAGENT_SCOPES]),
    )


def _convert_action(
    guardrail: AgentBuiltInValidatorGuardrail | AgentCustomGuardrail,
) -> GuardrailAction | None:
    action = guardrail.action
    if isinstance(action, AgentGuardrailBlockAction):
        return BlockAction(detail=action.reason)
    if isinstance(action, AgentGuardrailEscalateAction):
        return _convert_escalate_action(guardrail.name, action)
    if isinstance(action, AgentGuardrailFilterAction):
        return FilterAction(fields=action.fields)
    if isinstance(action, AgentGuardrailLogAction):
        return LogAction(
            severity_level=_SEVERITY_LEVELS.get(
                action.severity_level, LoggingSeverityLevel.INFO
            ),
            message=action.message,
        )
    logger.warning(
        "Guardrail '%s' uses an unknown action %s; skipped.",
        guardrail.name,
        type(action).__name__,
    )
    return None


def _reads_agent_input(guardrail: AgentGuardrail) -> bool:
    """Whether the guardrail escalates to an argument recipient."""
    action = getattr(guardrail, "action", None)
    return isinstance(action, AgentGuardrailEscalateAction) and isinstance(
        action.recipient, (ArgumentEmailRecipient, ArgumentGroupNameRecipient)
    )


def _tool_names(
    guardrail: BuiltInValidatorGuardrail | DeterministicGuardrail,
    tools: Sequence[BaseTool],
) -> list[str] | None:
    """The selector's tool names, with MCP display names mapped to the tools' names."""
    names = guardrail.selector.match_names if guardrail.selector else None
    if names is None:
        return None
    wanted = {sanitize_tool_name(name) for name in names}
    by_display_name = {
        sanitize_tool_name(tool.name)
        for tool in tools
        if isinstance(tool.metadata, dict)
        and isinstance(tool.metadata.get("display_name"), str)
        and sanitize_tool_name(tool.metadata["display_name"]) in wanted
    }
    return sorted(wanted | by_display_name)


def _node_safe(name: str) -> str:
    """A guardrail name usable in node names."""
    return re.sub(r"\W+", "_", name).strip("_") or "guardrail"
