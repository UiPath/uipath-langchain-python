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
    AgentGuardrailUserConfirmationAction,
    ArgumentEmailRecipient,
    ArgumentGroupNameRecipient,
)
from uipath.core.guardrails import DeterministicGuardrail
from uipath.platform.guardrails import BuiltInValidatorGuardrail, GuardrailScope
from uipath.platform.guardrails.decorators import GuardrailAction
from uipath.runtime.errors import UiPathErrorCategory

from uipath_langchain.agent.exceptions import AgentStartupError, AgentStartupErrorCode
from uipath_langchain.agent.guardrails.guardrails_factory import (
    _convert_agent_custom_guardrail_to_deterministic,
    _require_tool_scope,
    log_severity_level,
)
from uipath_langchain.agent.tools.utils import sanitize_tool_name
from uipath_langchain.guardrails.escalate_action import EscalateAction

from ._block import AgentJsonBlockAction
from ._create_file import workspace_create_files
from ._custom import AgentJsonCustomGuardrailMiddleware
from ._escalate import AgentInputStateMiddleware, _convert_escalate_action
from ._filter import FilterAction
from ._log import AgentJsonLogAction
from ._middleware import AgentJsonGuardrailMiddleware
from ._sandbox import (
    SandboxGuardrailLatch,
    guarded_sandbox_tool,
    latched_sandbox_tool,
)

logger = logging.getLogger(__name__)

_SUBAGENT_SCOPES = (GuardrailScope.LLM, GuardrailScope.TOOL)

Middleware = AgentMiddleware[Any, Any]


class _NotInForks(AgentMiddleware[Any, Any]):
    """Takes the name of a main-agent-only hook, so a fork doesn't inherit it."""

    def __init__(self, name: str) -> None:
        self._name = name

    @property
    def name(self) -> str:
        return self._name


class AdvancedAgentGuardrails(NamedTuple):
    """Guardrail middleware for the main agent and subagents.

    ``escalated_tools`` are kept out of the code interpreter: an escalation inside
    ``eval`` would replay the whole ``eval`` on resume. ``checked_tools`` go into
    it as guarded copies. ``subagents_escalate`` withholds ``task()`` from it, for
    the same reason.
    """

    main: list[Middleware]
    subagents: list[Middleware]
    escalated_tools: frozenset[str] = frozenset()
    checked_tools: frozenset[str] = frozenset()
    subagents_escalate: bool = False

    def sandbox_tool(self, tool: BaseTool) -> BaseTool:
        """``tool`` as ``eval`` calls it: a guarded copy when a guardrail checks it,
        else, with any guardrail, a copy that is refused after a Block."""
        if sanitize_tool_name(tool.name) in self.checked_tools:
            return guarded_sandbox_tool(tool, self.main)
        if self.sandbox_middleware:
            return latched_sandbox_tool(tool)
        return tool

    @property
    def sandbox_middleware(self) -> list[Middleware]:
        """Goes with the code interpreter: ends the run on a Block the code caught."""
        return [SandboxGuardrailLatch()] if self.main or self.subagents else []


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
    escalated_tools: set[str] = set()
    checked_tools: set[str] = set()
    subagents_escalate = False
    reads_agent_input = False
    for index, guardrail in enumerate(guardrails or []):
        if for_evals and not getattr(guardrail, "enabled_for_evals", True):
            continue
        hooks = _convert_guardrail(guardrail, index, tools)
        if hooks is None:
            continue
        main.extend(hooks.main)
        subagents.extend(hooks.subagents)
        escalated_tools |= hooks.escalated_tools
        checked_tools |= hooks.checked_tools
        subagents_escalate = subagents_escalate or hooks.subagents_escalate
        reads_agent_input = reads_agent_input or _reads_agent_input(guardrail)

    if reads_agent_input:
        main.append(AgentInputStateMiddleware())
        if subagents:
            subagents.append(AgentInputStateMiddleware())
    shared = {m.name for m in subagents}
    subagents.extend(
        _NotInForks(m.name)
        for m in main
        if m.name not in shared and not isinstance(m, AgentInputStateMiddleware)
    )
    return AdvancedAgentGuardrails(
        main=main,
        subagents=subagents,
        escalated_tools=frozenset(escalated_tools),
        # Any Escalate keeps a tool out of eval, whatever its other guardrails do.
        checked_tools=frozenset(checked_tools - escalated_tools),
        subagents_escalate=subagents_escalate,
    )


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
        middleware_class = AgentJsonCustomGuardrailMiddleware
    else:
        logger.warning("Guardrail has an unknown type; skipped.")
        return None

    action = _convert_action(guardrail)
    if action is None:
        return None

    scopes = list(checked.selector.scopes) if checked.selector else []
    hook_name = f"{_node_safe(guardrail.name)}_{index}"
    tool_names = _tool_names(checked, tools)
    create_files = workspace_create_files(tools)

    def hooks(on: list[GuardrailScope]) -> list[Middleware]:
        if not on:
            return []
        return list(
            middleware_class(
                checked, action, on, hook_name, tool_names, create_files=create_files
            )
        )

    guarded = (
        frozenset(tool_names or ())
        if GuardrailScope.TOOL in scopes
        else frozenset[str]()
    )
    escalates = isinstance(action, EscalateAction)
    subagents = hooks([s for s in scopes if s in _SUBAGENT_SCOPES])
    return AdvancedAgentGuardrails(
        main=hooks(scopes),
        subagents=subagents,
        escalated_tools=guarded if escalates else frozenset(),
        checked_tools=frozenset() if escalates else guarded,
        subagents_escalate=escalates and bool(subagents),
    )


def _convert_action(
    guardrail: AgentBuiltInValidatorGuardrail | AgentCustomGuardrail,
) -> GuardrailAction | None:
    action = guardrail.action
    if isinstance(action, AgentGuardrailBlockAction):
        return AgentJsonBlockAction(
            title="Guardrail violation",
            detail=f"Execution was blocked by guardrail [{guardrail.name}], with reason: {action.reason}",
            configured_reason=action.reason,
        )
    if isinstance(action, AgentGuardrailEscalateAction):
        return _convert_escalate_action(guardrail.name, action)
    if isinstance(action, AgentGuardrailFilterAction):
        return FilterAction(fields=action.fields)
    if isinstance(action, AgentGuardrailLogAction):
        return AgentJsonLogAction(
            severity_level=log_severity_level(action.severity_level),
            message=action.message,
        )
    if isinstance(action, AgentGuardrailUserConfirmationAction):
        raise AgentStartupError(
            code=AgentStartupErrorCode.INVALID_GUARDRAIL_CONFIG,
            title="Unsupported guardrail action",
            detail=f"Guardrail '{guardrail.name}' uses User confirmation, which advanced agents don't support.",
            category=UiPathErrorCategory.USER,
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
