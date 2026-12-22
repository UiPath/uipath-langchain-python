"""When a guardrail checks, and whether a set of them checks a component's output."""

from typing import Any

import pytest
from uipath.core.guardrails import DeterministicGuardrail
from uipath.platform.guardrails import BuiltInValidatorGuardrail, GuardrailScope

from uipath_langchain.agent.guardrails.stages import (
    checks_input,
    checks_output,
    runs_at_stage,
)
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


@pytest.mark.parametrize(
    ("guardrails", "agent", "llm"),
    [
        ([_validator("pii_detection", "Agent")], True, False),
        ([_validator("pii_detection", "Llm")], False, True),
        ([_validator("harmful_content", "Agent", "Llm", "Tool")], True, True),
        ([_validator("prompt_injection", "Agent", "Llm")], False, False),
        ([_validator("pii_detection", "Tool")], False, False),
        ([_custom("Tool")], False, False),
        ([], False, False),
    ],
    ids=[
        "agent-output",
        "llm-output",
        "every-scope",
        "input-only",
        "tool-only",
        "custom",
        "none",
    ],
)
def test_checks_output_finds_the_output_checks_of_a_scope(
    guardrails: list[Any], agent: bool, llm: bool
) -> None:
    assert checks_output(guardrails, GuardrailScope.AGENT) is agent
    assert checks_output(guardrails, GuardrailScope.LLM) is llm


@pytest.mark.parametrize(
    ("guardrails", "agent", "llm"),
    [
        ([_validator("prompt_injection", "Llm")], False, True),
        ([_validator("pii_detection", "Agent")], True, False),
        ([_validator("intellectual_property", "Agent", "Llm")], False, False),
        ([_validator("pii_detection", "Tool"), _custom("Tool")], False, False),
    ],
    ids=["llm-input", "agent-input", "output-only", "tool-only"],
)
def test_checks_input_finds_the_input_checks_of_a_scope(
    guardrails: list[Any], agent: bool, llm: bool
) -> None:
    assert checks_input(guardrails, GuardrailScope.AGENT) is agent
    assert checks_input(guardrails, GuardrailScope.LLM) is llm
