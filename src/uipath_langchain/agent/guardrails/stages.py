"""When each guardrail checks: before or after the component it guards.

Both agent harnesses build their checks from this, and a host reads it to know
whether a run's output is checked before anyone may see it.
"""

from collections.abc import Iterable

from uipath.platform.guardrails import (
    BaseGuardrail,
    BuiltInValidatorGuardrail,
    GuardrailScope,
)

from .types import ExecutionStage

VALIDATOR_ALLOWED_STAGES = {
    "prompt_injection": {ExecutionStage.PRE_EXECUTION},
    "pii_detection": {ExecutionStage.PRE_EXECUTION, ExecutionStage.POST_EXECUTION},
    "harmful_content": {ExecutionStage.PRE_EXECUTION, ExecutionStage.POST_EXECUTION},
    "intellectual_property": {ExecutionStage.POST_EXECUTION},
    "user_prompt_attacks": {ExecutionStage.PRE_EXECUTION},
    "llm_as_judge": {ExecutionStage.PRE_EXECUTION, ExecutionStage.POST_EXECUTION},
    "classifier": {ExecutionStage.PRE_EXECUTION, ExecutionStage.POST_EXECUTION},
}


def runs_at_stage(guardrail: BaseGuardrail, stage: ExecutionStage) -> bool:
    """Whether the guardrail checks at ``stage``.

    A built-in validator listed in ``VALIDATOR_ALLOWED_STAGES`` checks only at its
    stages; any other guardrail checks at both.
    """
    if (
        isinstance(guardrail, BuiltInValidatorGuardrail)
        and guardrail.validator_type in VALIDATOR_ALLOWED_STAGES
    ):
        return stage in VALIDATOR_ALLOWED_STAGES[guardrail.validator_type]
    return True


def checks_input(guardrails: Iterable[object], scope: GuardrailScope) -> bool:
    """Whether any of the guardrails checks the agent's or the model's input."""
    return _checks(guardrails, scope, ExecutionStage.PRE_EXECUTION)


def checks_output(guardrails: Iterable[object], scope: GuardrailScope) -> bool:
    """Whether any of the guardrails checks the agent's or the model's output."""
    return _checks(guardrails, scope, ExecutionStage.POST_EXECUTION)


def _checks(
    guardrails: Iterable[object], scope: GuardrailScope, stage: ExecutionStage
) -> bool:
    """For Agent or LLM ``scope``, where only built-in validators check."""
    return any(
        isinstance(guardrail, BuiltInValidatorGuardrail)
        and guardrail.selector is not None
        and scope in guardrail.selector.scopes
        and runs_at_stage(guardrail, stage)
        for guardrail in guardrails
    )
