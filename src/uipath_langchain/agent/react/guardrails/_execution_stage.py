from enum import Enum

from uipath.platform.guardrails import BaseGuardrail, BuiltInValidatorGuardrail


class ExecutionStage(str, Enum):
    """Execution stage enumeration."""

    PRE_EXECUTION = "preExecution"
    POST_EXECUTION = "postExecution"


_VALIDATOR_ALLOWED_STAGES = {
    "prompt_injection": {ExecutionStage.PRE_EXECUTION},
    "pii_detection": {ExecutionStage.PRE_EXECUTION, ExecutionStage.POST_EXECUTION},
    "harmful_content": {ExecutionStage.PRE_EXECUTION, ExecutionStage.POST_EXECUTION},
    "intellectual_property": {ExecutionStage.POST_EXECUTION},
    "user_prompt_attacks": {ExecutionStage.PRE_EXECUTION},
    "llm_as_judge": {ExecutionStage.PRE_EXECUTION, ExecutionStage.POST_EXECUTION},
    "classifier": {ExecutionStage.PRE_EXECUTION, ExecutionStage.POST_EXECUTION},
}


def runs_at_stage(guardrail: BaseGuardrail, stage: ExecutionStage) -> bool:
    """Whether ``guardrail`` is checked at ``stage``: its validator may allow only some."""
    return not (
        isinstance(guardrail, BuiltInValidatorGuardrail)
        and guardrail.validator_type in _VALIDATOR_ALLOWED_STAGES
        and stage not in _VALIDATOR_ALLOWED_STAGES[guardrail.validator_type]
    )
