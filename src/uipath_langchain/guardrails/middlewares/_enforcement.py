"""The ``uipath_governance.*`` attributes of a guardrail check's spans.

Where the check runs (``hook``), what it decided and what the agent did about
it. No AI Trust Layer policy enforces a guardrail an agent defines, so its
policy keys are empty.
"""

from dataclasses import dataclass
from typing import Any

from uipath.core.guardrails import (
    GuardrailScope,
    GuardrailValidationResult,
    GuardrailValidationResultType,
)
from uipath.platform.guardrails import GuardrailTerminationMode
from uipath.platform.guardrails.decorators import GuardrailExecutionStage

VERSION = "1"

_PREFIX = "uipath_governance."

_HOOKS: dict[tuple[GuardrailScope, GuardrailExecutionStage], str] = {
    (GuardrailScope.AGENT, GuardrailExecutionStage.PRE): "BEFORE_AGENT",
    (GuardrailScope.AGENT, GuardrailExecutionStage.POST): "AFTER_AGENT",
    (GuardrailScope.LLM, GuardrailExecutionStage.PRE): "BEFORE_MODEL",
    (GuardrailScope.LLM, GuardrailExecutionStage.POST): "AFTER_MODEL",
    (GuardrailScope.TOOL, GuardrailExecutionStage.PRE): "TOOL_CALL",
    (GuardrailScope.TOOL, GuardrailExecutionStage.POST): "AFTER_TOOL",
}

# ``execution_stage`` values of ``evaluate_guardrail``.
_EXECUTION_STAGES = {
    GuardrailExecutionStage.PRE: "preExecution",
    GuardrailExecutionStage.POST: "postExecution",
}

# A guardrail the agent defines always enforces its action.
_MODE = "ENFORCE"

# Action type -> the action applied on a violation; a pass applies ALLOW. Log
# only records the violation and lets the run go on.
_ACTIONS_APPLIED: dict[str, str] = {
    "Block": "DENY",
    "Filter": "FILTER",
    "Log": "AUDIT",
    "Escalate": "HITL",
}

# Actions that end or only record the check may let the service stop at the
# first violation; the others need every finding.
_FAIL_FAST_ACTIONS = frozenset({"Block", "Log"})


def hook(
    scope: GuardrailScope | None, stage: GuardrailExecutionStage | None
) -> str | None:
    """The hook a check at ``scope`` and ``stage`` guards, if known."""
    return _HOOKS.get((scope, stage))  # type: ignore[arg-type]


def action_type(action: Any) -> str | None:
    """``BlockAction`` or a subclass of it -> ``Block``; ``None`` outside the contract."""
    for cls in type(action).__mro__:
        name = cls.__name__.removesuffix("Action")
        if name in _ACTIONS_APPLIED:
            return name
    return None


def container_attributes(
    scope: GuardrailScope, stage: GuardrailExecutionStage
) -> dict[str, str]:
    """The contract version and the hook a stage container guards."""
    stage_hook = hook(scope, stage)
    if stage_hook is None:
        return {}
    return {f"{_PREFIX}version": VERSION, f"{_PREFIX}hook": stage_hook}


@dataclass(frozen=True)
class EnforcementContext:
    """Where one guardrail check runs and what it does on a violation."""

    scope: GuardrailScope | None
    stage: GuardrailExecutionStage | None
    action: Any
    guardrail_name: str
    guardrail_type: str
    unevaluated_evidence: bool = False

    def evaluation_options(self) -> dict[str, Any]:
        """The ``scope``, ``execution_stage`` and ``action_type`` of ``evaluate_guardrail``.

        Empty unless all three are known.
        """
        stage = _EXECUTION_STAGES.get(self.stage)  # type: ignore[arg-type]
        kind = action_type(self.action)
        if self.scope is None or stage is None or kind is None:
            return {}
        return {"scope": self.scope, "execution_stage": stage, "action_type": kind}

    def termination_mode(self) -> GuardrailTerminationMode:
        """When the service may stop scanning: at the first violation for Block and Log."""
        if action_type(self.action) in _FAIL_FAST_ACTIONS:
            return GuardrailTerminationMode.FAIL_FAST
        return GuardrailTerminationMode.EVALUATE_ALL

    def attributes(self, result: GuardrailValidationResult) -> dict[str, Any]:
        """The check's decision on ``result``; empty if the hook or action is unknown.

        ``evaluator_result`` says whether the check matched violating data and
        ``action_applied`` is the action that ran.
        """
        check_hook = hook(self.scope, self.stage)
        kind = action_type(self.action)
        if check_hook is None or kind is None:
            return {}
        if result.result == GuardrailValidationResultType.VALIDATION_FAILED:
            # A check that could not evaluate fails closed: the action still runs.
            evaluator_result = "ERROR" if result.error_type else "MATCHED"
            action_applied = _ACTIONS_APPLIED[kind]
            evidence = result.reason or None
            if result.error_type and self.unevaluated_evidence:
                evidence = (
                    f"Guardrail could not be evaluated "
                    f"({result.error_type.value}): {result.reason}"
                )
        else:
            evaluator_result, action_applied = "NOT_MATCHED", "ALLOW"
            evidence = result.reason or f"{self.guardrail_name} passed"
        attributes = {
            "policy_id": "",
            "policy_name": "",
            "hook": check_hook,
            "evaluator_result": evaluator_result,
            "action_applied": action_applied,
            "mode": _MODE,
            "version": VERSION,
            "evidence": evidence,
            "guardrail_type": self.guardrail_type,
            "guardrail_name": self.guardrail_name,
        }
        return {
            f"{_PREFIX}{key}": value
            for key, value in attributes.items()
            if value is not None
        }
