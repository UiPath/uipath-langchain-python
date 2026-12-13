from uipath.core.guardrails import (
    GuardrailValidationResult,
    GuardrailValidationResultType,
)

_NOTHING_TO_CHECK = GuardrailValidationResult(
    result=GuardrailValidationResultType.PASSED, reason=""
)


def _failure_details(guardrail_result: GuardrailValidationResult) -> str:
    """The details of a failed verdict.

    A guardrail that could not be evaluated (fail-closed) says so instead of
    reporting the provider error as a violation.
    """
    if guardrail_result.error_type is None:
        return guardrail_result.reason
    return (
        f"Guardrail could not be evaluated "
        f"({guardrail_result.error_type.value}): {guardrail_result.reason}"
    )
