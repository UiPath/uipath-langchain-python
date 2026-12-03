"""Convert ``agent.json`` guardrails into middleware for the main agent and subagents."""

import logging
import re
from collections.abc import Sequence
from typing import Any, NamedTuple

from langchain.agents.middleware import (
    AgentMiddleware,
)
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
from uipath.core.guardrails import (
    DeterministicGuardrail,
)
from uipath.platform.guardrails import (
    BuiltInValidatorGuardrail,
    GuardrailScope,
)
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
from uipath_langchain.agent.tools.utils import (
    sanitize_tool_name,
)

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


class AdvancedAgentGuardrails(NamedTuple):
    """Guardrail middleware for the main agent and subagents.

    ``guarded_tools`` must be kept out of the code interpreter.
    """

    main: list[AgentMiddleware[Any, Any]]
    subagents: list[AgentMiddleware[Any, Any]]
    guarded_tools: frozenset[str] = frozenset()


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
    main: list[AgentMiddleware[Any, Any]] = []
    subagents: list[AgentMiddleware[Any, Any]] = []
    guarded_tools: set[str] = set()
    needs_agent_input = False
    for index, guardrail in enumerate(guardrails or []):
        if for_evals and not getattr(guardrail, "enabled_for_evals", True):
            continue
        converted = _convert_guardrail(guardrail, index, tools)
        if converted is None:
            continue
        hooks, reads_agent_input = converted
        main.extend(hooks.main)
        subagents.extend(hooks.subagents)
        guarded_tools.update(hooks.guarded_tools)
        needs_agent_input = needs_agent_input or reads_agent_input
    if needs_agent_input:
        main.append(AgentInputStateMiddleware())
        if subagents:
            subagents.append(AgentInputStateMiddleware())
    return AdvancedAgentGuardrails(
        main=main,
        subagents=subagents,
        guarded_tools=frozenset(guarded_tools),
    )


def _convert_guardrail(
    guardrail: AgentGuardrail, index: int, tools: Sequence[BaseTool]
) -> tuple[AdvancedAgentGuardrails, bool] | None:
    """One guardrail's hooks, and whether it reads the run's input."""
    if not isinstance(
        guardrail, (AgentBuiltInValidatorGuardrail, AgentCustomGuardrail)
    ):
        logger.warning("Guardrail has an unknown type; skipped.")
        return None
    converted, middleware_class = _prepare(guardrail, tools)
    action = _convert_action(guardrail)
    if action is None:
        return None
    scopes = list(converted.selector.scopes) if converted.selector else []
    subagent_scopes = [s for s in scopes if s in _SUBAGENT_SCOPES]
    hook_name = f"{_node_safe(guardrail.name)}_{index}"
    tool_names = _tool_names(converted, tools)

    def hooks_for(hook_scopes: list[GuardrailScope]) -> list[AgentMiddleware[Any, Any]]:
        return list(
            middleware_class(converted, action, hook_scopes, hook_name, tool_names)
        )

    hooks = AdvancedAgentGuardrails(
        main=hooks_for(scopes),
        subagents=hooks_for(subagent_scopes) if subagent_scopes else [],
        guarded_tools=frozenset(
            tool_names or () if GuardrailScope.TOOL in scopes else ()
        ),
    )
    return hooks, _reads_agent_input(guardrail)


def _prepare(
    guardrail: AgentBuiltInValidatorGuardrail | AgentCustomGuardrail,
    tools: Sequence[BaseTool],
) -> tuple[
    BuiltInValidatorGuardrail | DeterministicGuardrail,
    type[AgentJsonGuardrailMiddleware],
]:
    """The guardrail to check and its middleware class."""
    if isinstance(guardrail, AgentBuiltInValidatorGuardrail):
        return guardrail, AgentJsonGuardrailMiddleware
    converted = _convert_agent_custom_guardrail_to_deterministic(guardrail, list(tools))
    _require_tool_scope(converted)
    return converted, AgentJsonDeterministicGuardrailMiddleware


def _reads_agent_input(
    guardrail: AgentBuiltInValidatorGuardrail | AgentCustomGuardrail,
) -> bool:
    """Whether the guardrail escalates to an argument recipient."""
    action = guardrail.action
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
