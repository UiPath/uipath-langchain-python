"""When each guardrail checks: before or after the component it guards."""

from uipath.platform.guardrails import (
    BaseGuardrail,
    BuiltInValidatorGuardrail,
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
