"""The low-code Filter action on the guard nodes."""

from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any, ClassVar

from langgraph.types import Command
from uipath.agent.models.agent import AgentGuardrailFilterAction
from uipath.core.guardrails import (
    GuardrailValidationResult,
    GuardrailValidationResultType,
)
from uipath.platform.guardrails import GuardrailScope

from uipath_langchain.agent.advanced.guardrails._filter import FilterAction
from uipath_langchain.agent.guardrails.actions.filter_action import (
    FilterResult,
    _filter_tool_fields,
)
from uipath_langchain.agent.react.types import AgentGuardrailsGraphState

from ._actions import Guard, GuardNode, LowCodeAction


@dataclass
class _FilterRun:
    """The state a Filter node acts on, and what the old filter made of it."""

    state: AgentGuardrailsGraphState
    guard: Guard
    result: FilterResult | None = None


_filter_run: ContextVar[_FilterRun | None] = ContextVar(
    "uipath_low_code_filter_run", default=None
)


class LowCodeFilterAction(LowCodeAction, FilterAction):
    """Remove fields from a tool call or its output with the old low-code filter.

    The old filter edits the node's state; its update is the node's update.
    """

    node_suffix: ClassVar[str] = "filter"

    def handle_validation_result(
        self,
        result: GuardrailValidationResult,
        data: str | dict[str, Any],
        guardrail_name: str,
    ) -> str | dict[str, Any] | None:
        """Filter the node's state; return the filtered input or output, if any."""
        if result.result != GuardrailValidationResultType.VALIDATION_FAILED:
            return None
        run = _filter_run.get()
        if run is None or run.guard.scope != GuardrailScope.TOOL:
            return super().handle_validation_result(result, data, guardrail_name)
        run.result = _filter_tool_fields(
            run.state, self.fields, run.guard.stage, run.guard.tool_name or ""
        )
        filtered = run.result
        if filtered.updated_input is not None:
            return filtered.updated_input
        return filtered.updated_output

    def update(
        self,
        state: AgentGuardrailsGraphState,
        guard: Guard,
        edited: str | dict[str, Any] | None,
    ) -> dict[str, Any]:
        """The old filter's update of the messages."""
        run = _filter_run.get()
        command = run.result.command if run and run.result else {}
        if isinstance(command, Command):
            return dict(command.update or {})
        return dict(command)

    def _act_node(self, guard: Guard) -> GuardNode:
        act = super()._act_node(guard)

        async def filtered(state: AgentGuardrailsGraphState) -> dict[str, Any]:
            token = _filter_run.set(_FilterRun(state, guard))
            try:
                return await act(state)
            finally:
                _filter_run.reset(token)

        return filtered


def filter_action(
    guardrail_name: str, action: AgentGuardrailFilterAction
) -> LowCodeAction:
    """The low-code Filter action of an ``agent.json`` guardrail.

    It removes the configured fields and writes the edit back with the old
    low-code functions, so later turns see the filtered content.

    Args:
        guardrail_name: The guardrail's name.
        action: The ``agent.json`` Filter action.

    Returns:
        The action the guard nodes run on a violation.
    """
    return LowCodeFilterAction(fields=action.fields)
