"""What a registered observer is told when a low-code agent's guardrails run."""

from collections.abc import Iterator
from dataclasses import replace

import pytest

from uipath_langchain.guardrails.tracing import (
    GuardrailActionEvent,
    GuardrailCheckEvent,
    register_guardrail_observer,
)

from .parity._harness import run_scenario
from .parity._scenarios import SCENARIOS

_BY_NAME = {str(scenario): scenario for scenario in SCENARIOS}


class _Observer:
    def __init__(self) -> None:
        self.told: list[tuple[str | None, ...]] = []
        self.checks: list[GuardrailCheckEvent] = []
        self.actions: list[GuardrailActionEvent] = []

    def checked(self, event: GuardrailCheckEvent) -> None:
        self.checks.append(event)
        self.told.append(("check", _where(event), event.outcome))

    def acted(self, event: GuardrailActionEvent) -> None:
        self.actions.append(event)
        self.told.append((event.info.action_type, _where(event), event.outcome))


def _where(event: GuardrailCheckEvent | GuardrailActionEvent) -> str:
    info = event.info
    assert info.scope is not None and info.stage is not None
    return f"{info.scope.name} {info.stage.name}"


@pytest.fixture
def observer() -> Iterator[_Observer]:
    watching = _Observer()
    register_guardrail_observer(watching)
    yield watching
    register_guardrail_observer(None)


async def test_a_log_is_told_after_its_check(observer: _Observer) -> None:
    await run_scenario("middleware", _BY_NAME["agent_input_log_violation"])

    assert observer.told == [
        ("check", "AGENT PRE", "failed"),
        ("Log", "AGENT PRE", "completed"),
        ("check", "AGENT POST", "passed"),
    ]
    info = observer.checks[0].info
    assert (info.guardrail_type, info.validator_type) == (
        "builtInValidator",
        "pii_detection",
    )
    assert (info.detection_scope, info.enabled_for_evals) == ("Text", True)
    assert info.severity_level == "Warning"


async def test_a_block_is_told_as_raised_with_the_tool(observer: _Observer) -> None:
    await run_scenario("middleware", _BY_NAME["tool_input_block_violation"])

    assert observer.told == [
        ("check", "TOOL PRE", "failed"),
        ("Block", "TOOL PRE", "raised"),
    ]
    assert observer.actions[0].info.tool_name == "lookup_customer"
    assert observer.actions[0].error is not None


async def test_a_custom_rule_with_filter_is_told(observer: _Observer) -> None:
    await run_scenario("middleware", _BY_NAME["rule_tool_input_filter"])

    assert observer.told == [
        ("check", "TOOL PRE", "failed"),
        ("Filter", "TOOL PRE", "completed"),
        ("check", "TOOL POST", "passed"),
    ]
    info = observer.checks[0].info
    assert (info.guardrail_type, info.validator_type) == ("custom", None)
    assert info.enabled_for_evals is True


async def test_an_approved_review_is_told_once_with_the_reviewer(
    observer: _Observer,
) -> None:
    await run_scenario("middleware", _BY_NAME["escalate_tool_input_approve_edit"])

    assert observer.told == [
        ("check", "TOOL PRE", "failed"),
        ("Escalate", "TOOL PRE", "paused"),
        ("Escalate", "TOOL PRE", "approved"),
        ("check", "TOOL POST", "passed"),
    ]
    decided = observer.actions[1]
    assert decided.reviewed_by == "Reviewer One"
    assert decided.data_modified_by_reviewer is True
    assert decided.info.recipient_type == "UserEmail"


async def test_a_rejected_review_is_told_with_its_error(observer: _Observer) -> None:
    await run_scenario("middleware", _BY_NAME["escalate_agent_input_reject_reason"])

    assert observer.told == [
        ("check", "AGENT PRE", "failed"),
        ("Escalate", "AGENT PRE", "paused"),
        ("Escalate", "AGENT PRE", "rejected"),
    ]
    assert observer.actions[1].error is not None


async def test_the_old_path_tells_nothing(observer: _Observer) -> None:
    await run_scenario("legacy", _BY_NAME["agent_input_log_violation"])

    assert observer.told == []


@pytest.mark.parametrize(
    "name, where", [("service_http_500", "TOOL PRE"), ("service_timeout", "LLM PRE")]
)
async def test_a_check_the_service_fails_is_told_once_as_errored(
    observer: _Observer, name: str, where: str
) -> None:
    await run_scenario("middleware", _BY_NAME[name])

    assert observer.told == [("check", where, "errored")]
    assert observer.checks[0].error is not None
    assert observer.actions == []


async def test_a_create_step_that_raises_is_told_as_the_escalate_raising(
    observer: _Observer,
) -> None:
    scenario = replace(
        _BY_NAME["escalate_argument_recipient"], agent_input={"task": "Find Ada."}
    )

    await run_scenario("middleware", scenario)

    assert observer.told == [
        ("check", "AGENT PRE", "failed"),
        ("Escalate", "AGENT PRE", "raised"),
    ]
    assert isinstance(observer.actions[0].error, ValueError)


async def test_an_approved_edit_that_cannot_be_applied_is_told_as_rejected(
    observer: _Observer,
) -> None:
    await run_scenario("middleware", _BY_NAME["escalate_llm_output_edit_empty"])

    assert observer.told[-2:] == [
        ("Escalate", "LLM POST", "paused"),
        ("Escalate", "LLM POST", "rejected"),
    ]
    rejected = observer.actions[-1]
    assert rejected.error is not None
    assert (rejected.reviewed_by, rejected.data_modified_by_reviewer) == (None, False)
