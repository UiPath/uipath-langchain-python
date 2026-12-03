"""The middleware that runs one ``agent.json`` guardrail on an advanced agent."""

import logging
from collections.abc import Iterator, Mapping, Sequence
from typing import Any

from langchain.agents.middleware import AgentMiddleware
from uipath.core.guardrails import DeterministicGuardrail
from uipath.platform.guardrails import (
    BuiltInValidatorGuardrail,
    GuardrailAttachment,
    GuardrailScope,
)
from uipath.platform.guardrails.decorators import (
    GuardrailAction,
    GuardrailExecutionStage,
)

from uipath_langchain.agent.guardrails.types import ExecutionStage
from uipath_langchain.agent.react.guardrails.guardrails_subgraph import (
    _VALIDATOR_ALLOWED_STAGES,
)
from uipath_langchain.guardrails.middlewares._base import (
    BuiltInGuardrailMiddlewareMixin,
)

from ._escalate import _publish_agent_input

logger = logging.getLogger(__name__)


class AgentJsonGuardrailMiddleware(BuiltInGuardrailMiddlewareMixin):
    """One ``agent.json`` built-in validator guardrail, as middleware hooks.

    The checks, actions and spans are the shared middleware's. This class only
    picks the scopes and the stages the standard path runs the validator at, and
    makes the run's input visible to an Escalate action with an argument
    recipient.

    Args:
        guardrail: The guardrail as ``agent.json`` declares it.
        action: The middleware action its ``agent.json`` action maps to.
        scopes: The scopes to hook, a subset of the guardrail's own.
        hook_name: Prefix of the hook names, unique within one agent.
    """

    def __init__(
        self,
        guardrail: BuiltInValidatorGuardrail | DeterministicGuardrail,
        action: GuardrailAction,
        scopes: Sequence[GuardrailScope],
        hook_name: str,
    ) -> None:
        """Build the hooks for ``scopes``."""
        self._guardrail = guardrail  # type: ignore[assignment]
        self._name = guardrail.name
        self.action = action
        self.scopes = list(scopes)
        self.enabled_for_evals = guardrail.enabled_for_evals
        self._tool_stage = _stage_for(getattr(guardrail, "validator_type", ""))
        match_names = guardrail.selector.match_names if guardrail.selector else None
        self._tool_names = self._resolve_tool_names(match_names)
        if GuardrailScope.TOOL in self.scopes and not self._tool_names:
            logger.warning(
                "Guardrail '%s' has Tool scope but names no tool; skipping that scope.",
                guardrail.name,
            )
            self.scopes.remove(GuardrailScope.TOOL)
        self._middleware_instances = self._build_scope_instances(hook_name)

    def __iter__(self) -> Iterator[AgentMiddleware[Any, Any]]:
        """Iterate over the hooks, so the instance can be unpacked into a list."""
        return iter(self._middleware_instances)

    # --- The run's input, for argument recipients ---
    #
    # Every hook reads its state through ``_attachments_for`` before it checks,
    # except the LLM output action, which runs from the state of its own node.

    def _attachments_for(
        self,
        *,
        scope: GuardrailScope,
        stage: GuardrailExecutionStage,
        state: Mapping[str, Any] | None,
        tool_args: Any = None,
        tool_result: Any = None,
    ) -> list[GuardrailAttachment] | None:
        _publish_agent_input(state)
        return super()._attachments_for(
            scope=scope,
            stage=stage,
            state=state,
            tool_args=tool_args,
            tool_result=tool_result,
        )

    def _run_output_action(
        self, state: Mapping[str, Any], hook_name: str
    ) -> dict[str, Any] | None:
        _publish_agent_input(state)
        return super()._run_output_action(state, hook_name)


def _stage_for(validator_type: str) -> GuardrailExecutionStage:
    """The stages the standard path runs this validator at."""
    allowed = _VALIDATOR_ALLOWED_STAGES.get(
        validator_type, {ExecutionStage.PRE_EXECUTION, ExecutionStage.POST_EXECUTION}
    )
    if allowed == {ExecutionStage.PRE_EXECUTION}:
        return GuardrailExecutionStage.PRE
    if allowed == {ExecutionStage.POST_EXECUTION}:
        return GuardrailExecutionStage.POST
    return GuardrailExecutionStage.PRE_AND_POST
