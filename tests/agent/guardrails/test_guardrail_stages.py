"""When a guardrail checks."""

import pytest
from uipath.core.guardrails import DeterministicGuardrail
from uipath.platform.guardrails import BuiltInValidatorGuardrail

from uipath_langchain.agent.guardrails.stages import runs_at_stage
from uipath_langchain.agent.guardrails.types import ExecutionStage

_PRE, _POST = ExecutionStage.PRE_EXECUTION, ExecutionStage.POST_EXECUTION


def _validator(validator_type: str, *scopes: str) -> BuiltInValidatorGuardrail:
    return BuiltInValidatorGuardrail.model_validate(
        {
            "$guardrailType": "builtInValidator",
            "id": validator_type,
            "name": validator_type,
            "description": "",
            "enabledForEvals": True,
            "selector": {"scopes": list(scopes)},
            "validatorType": validator_type,
            "validatorParameters": [],
        }
    )


def _custom(*scopes: str) -> DeterministicGuardrail:
    return DeterministicGuardrail.model_validate(
        {
            "$guardrailType": "custom",
            "id": "custom",
            "name": "custom",
            "description": "",
            "enabledForEvals": True,
            "selector": {"scopes": list(scopes), "matchNames": ["lookup"]},
            "rules": [],
        }
    )


@pytest.mark.parametrize(
    ("validator_type", "pre", "post"),
    [
        ("prompt_injection", True, False),
        ("intellectual_property", False, True),
        ("pii_detection", True, True),
        ("some_future_validator", True, True),
    ],
)
def test_a_validator_checks_at_its_stages(
    validator_type: str, pre: bool, post: bool
) -> None:
    guardrail = _validator(validator_type, "Agent")

    assert runs_at_stage(guardrail, _PRE) is pre
    assert runs_at_stage(guardrail, _POST) is post


def test_a_custom_guardrail_checks_at_both_stages() -> None:
    guardrail = _custom("Tool")

    assert runs_at_stage(guardrail, _PRE)
    assert runs_at_stage(guardrail, _POST)
