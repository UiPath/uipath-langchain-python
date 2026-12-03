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
    """Guardrail middleware for the main agent and for every subagent.

    ``guarded_tools`` names the tools a Tool-scope guardrail checks; the code
    interpreter must not call them from ``eval``, where no tool hook runs.
    When ``subagents`` is not empty, ``task()`` must not be offered in ``eval``:
    the sandbox's task bridge returns a subagent's error to the model as an eval
    error, which would turn a Block into a retry, and an escalation would suspend
    inside ``eval``, which replays the whole ``eval`` on resume.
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
        tools: The agent's tools; a custom guardrail's rules resolve against them.
        for_evals: Whether the run is an evaluation, which drops guardrails with
            ``enabled_for_evals`` off.

    Returns:
        The main agent's middleware and the subagents' middleware.
    """
    main: list[AgentMiddleware[Any, Any]] = []
    subagents: list[AgentMiddleware[Any, Any]] = []
    guarded_tools: set[str] = set()
    needs_agent_input = False
    for index, guardrail in enumerate(guardrails or []):
        # Before conversion, as on the standard path: a guardrail left out of
        # evaluations doesn't fail an evaluation's startup.
        if for_evals and not getattr(guardrail, "enabled_for_evals", True):
            continue
        converted: BuiltInValidatorGuardrail | DeterministicGuardrail
        middleware_class: type[AgentJsonGuardrailMiddleware]
        if isinstance(guardrail, AgentBuiltInValidatorGuardrail):
            converted, middleware_class = guardrail, AgentJsonGuardrailMiddleware
        elif isinstance(guardrail, AgentCustomGuardrail):
            converted = _convert_agent_custom_guardrail_to_deterministic(
                guardrail, list(tools)
            )
            # Custom rules apply to tools only: any other scope fails startup.
            _require_tool_scope(converted)
            middleware_class = AgentJsonDeterministicGuardrailMiddleware
        else:
            logger.warning(
                "Guardrail '%s' has an unknown type; skipped.",
                getattr(guardrail, "name", "?"),
            )
            continue
        action = _convert_action(guardrail)
        if action is None:
            continue
        if isinstance(guardrail.action, AgentGuardrailEscalateAction) and isinstance(
            guardrail.action.recipient,
            (ArgumentEmailRecipient, ArgumentGroupNameRecipient),
        ):
            needs_agent_input = True
        scopes = list(converted.selector.scopes) if converted.selector else []
        # Hook names come from the guardrail name; the index keeps two guardrails
        # with the same name from colliding, which create_agent refuses.
        hook_name = f"{_node_safe(guardrail.name)}_{index}"
        subagent_scopes = [s for s in scopes if s in _SUBAGENT_SCOPES]
        main.extend(middleware_class(converted, action, scopes, hook_name))
        if GuardrailScope.TOOL in scopes and converted.selector:
            guarded_tools.update(
                sanitize_tool_name(name)
                for name in converted.selector.match_names or ()
            )
        if subagent_scopes:
            subagents.extend(
                middleware_class(converted, action, subagent_scopes, hook_name)
            )
    if needs_agent_input:
        # The run's input, for argument recipients; subagents inherit it.
        main.append(AgentInputStateMiddleware())
        if subagents:
            subagents.append(AgentInputStateMiddleware())
    return AdvancedAgentGuardrails(
        main=main,
        subagents=subagents,
        guarded_tools=frozenset(guarded_tools),
    )


def _node_safe(name: str) -> str:
    """A guardrail name usable in node names.

    LangGraph reserves ':' and '|' there; cleaned as the standard path cleans its
    guardrail node names.
    """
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
