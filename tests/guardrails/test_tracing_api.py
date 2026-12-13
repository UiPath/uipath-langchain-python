"""The public tracing hooks keep their names and parameters."""

import inspect

import pytest

from uipath_langchain.guardrails import tracing

_SIGNATURES = {
    "close_deferred_guardrail_containers": ["parent"],
    "close_guardrail_container_under": ["span"],
    "continue_guardrail_container": ["parent", "container", "scope", "stage"],
    "enable_guardrail_grouping": ["trace_manager", "current_span_provider"],
    "fail_running_guardrail_container": ["error"],
    "last_guardrail_check_end_under": ["span"],
    "register_guardrail_observer": ["observer"],
    "register_guardrail_parent_resolver": ["resolver"],
    "register_guardrail_review_tracker": ["tracker"],
}


def test_the_module_exports_the_hooks() -> None:
    assert set(tracing.__all__) == {
        *_SIGNATURES,
        "GuardrailActionEvent",
        "GuardrailCheckEvent",
        "GuardrailCheckInfo",
        "GuardrailObserver",
        "GuardrailParentResolver",
        "GuardrailReview",
        "GuardrailReviewOutcome",
        "GuardrailReviewTracker",
    }


@pytest.mark.parametrize(("name", "parameters"), sorted(_SIGNATURES.items()))
def test_each_hook_keeps_its_parameters(name: str, parameters: list[str]) -> None:
    assert list(inspect.signature(getattr(tracing, name)).parameters) == parameters
