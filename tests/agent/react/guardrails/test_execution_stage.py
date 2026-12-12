"""Tests for the stages a built-in validator is checked at."""

from unittest.mock import MagicMock

import pytest
from uipath.platform.guardrails import BuiltInValidatorGuardrail, DeterministicGuardrail

from uipath_langchain.agent.react.guardrails._execution_stage import (
    ExecutionStage,
    runs_at_stage,
)

PRE, POST = ExecutionStage.PRE_EXECUTION, ExecutionStage.POST_EXECUTION


def _validator(validator_type: str) -> BuiltInValidatorGuardrail:
    guardrail = MagicMock(spec=BuiltInValidatorGuardrail)
    guardrail.validator_type = validator_type
    guardrail.name = validator_type
    return guardrail


@pytest.mark.parametrize(
    ("validator_type", "pre", "post"),
    [
        ("prompt_injection", True, False),
        ("user_prompt_attacks", True, False),
        ("intellectual_property", False, True),
        ("pii_detection", True, True),
        ("llm_as_judge", True, True),
        ("byo", True, True),
    ],
)
def test_a_validator_runs_at_the_stages_it_allows(
    validator_type: str, pre: bool, post: bool
) -> None:
    guardrail = _validator(validator_type)

    assert runs_at_stage(guardrail, PRE) is pre
    assert runs_at_stage(guardrail, POST) is post


def test_rules_run_at_every_stage() -> None:
    guardrail = MagicMock(spec=DeterministicGuardrail)

    assert runs_at_stage(guardrail, PRE)
    assert runs_at_stage(guardrail, POST)
