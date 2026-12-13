"""What a low-code agent does when a check cannot run, and with odd configurations."""

import pytest

from ._harness import BASE_URL, LOOKUP, Observation, run_scenario
from ._scenarios import BY_NAME

NODES = "uipath_langchain.agent.guardrails.guardrail_nodes"
VALIDATE_URL = f"{BASE_URL}/agentsruntime_/api/execution/guardrails/validate"


async def observe(name: str) -> Observation:
    return await run_scenario(BY_NAME[name])


def http_message(status: int, body: str) -> str:
    return (
        f"\nRequest URL: {VALIDATE_URL}\nHTTP Method: POST\nStatus Code: {status}"
        f"\nResponse Content: {body}"
    )


@pytest.mark.parametrize(
    "name, error",
    [
        (
            "service_http_500",
            {
                "type": "EnrichedException",
                "message": http_message(500, '{"message": "Service failure"}'),
            },
        ),
        (
            "service_http_400_text",
            {
                "type": "EnrichedException",
                "message": http_message(400, '{"message": "Bad input"}'),
            },
        ),
        (
            "service_timeout",
            {
                "type": "GuardrailValidationTimeoutError",
                "message": "The guardrails service did not answer within 150 s "
                "while validating guardrail 'PII'.",
            },
        ),
        (
            "service_connection_error",
            {"type": "ConnectError", "message": "connection refused"},
        ),
    ],
)
async def test_a_service_failure_is_raised_as_is_after_an_error_line(
    name: str, error: dict[str, str]
) -> None:
    observation = await observe(name)

    assert observation.error == error
    assert observation.logs == [
        (NODES, "ERROR", f"Failed to evaluate guardrail 'PII': {error['message']}")
    ]
    assert len(observation.requests) == 1
    assert observation.tool_calls == []


@pytest.mark.parametrize(
    "name, detail",
    [
        ("entitlements_missing", "Guardrail entitlement is missing."),
        (
            "feature_disabled",
            "Guardrail validation returned unexpected result: feature_disabled",
        ),
    ],
)
async def test_a_403_result_ends_the_run_as_a_deployment_error(
    name: str, detail: str
) -> None:
    observation = await observe(name)

    assert observation.error == {
        "code": "AGENT_RUNTIME.TERMINATION_GUARDRAIL_VIOLATION",
        "title": "Guardrail validation error",
        "detail": detail,
        "category": "Deployment",
        "status": None,
    }
    # The evaluation node logs every exception it raises, this one included.
    assert observation.logs == [
        (NODES, "ERROR", f"Failed to evaluate guardrail 'PII': {detail}")
    ]


async def test_a_fail_closed_result_is_logged_as_not_evaluated() -> None:
    observation = await observe("fail_closed_log")

    assert [m for _, _, m in observation.logs] == [
        "Guardrail [PII] validation failed for [LLM] [PRE_EXECUTION] with the "
        "following reason: Guardrail could not be evaluated (provider_error): "
        "Provider down."
    ]


async def test_a_fail_closed_result_is_shown_as_not_evaluated_in_the_task() -> None:
    observation = await observe("fail_closed_escalate")

    assert observation.tasks[0]["data"]["GuardrailResult"] == (
        "Guardrail could not be evaluated (provider_error): Provider down."
    )


async def test_a_fail_closed_result_blocks_with_the_configured_reason() -> None:
    observation = await observe("fail_closed_block")

    assert observation.error is not None
    assert observation.error["detail"] == (
        "Execution was blocked by guardrail [PII], with reason: Not allowed."
    )


async def test_unknown_guardrails_and_actions_and_unnamed_tools_are_dropped_silently() -> (
    None
):
    observation = await observe("unknown_guardrail_and_action")

    assert observation.requests == []
    assert observation.logs == []
    assert observation.nodes == ["init", "agent", LOOKUP, "agent", "terminate"]
    assert observation.output == {"answer": "Done."}


async def test_filter_outside_tool_scope_fails_when_it_acts() -> None:
    observation = await observe("filter_on_llm_scope")

    assert observation.error == {
        "code": "AGENT_RUNTIME.TERMINATION_GUARDRAIL_ERROR",
        "title": "Guardrail filter action not supported",
        "detail": "An unexpected error occurred during agent execution, please try "
        "again later or contact your Administrator.\nError Details:\nFilterAction "
        "is not supported for scope [LLM] at this time.",
        "category": "System",
        "status": None,
    }
    assert observation.requests[0]["terminationMode"] == "EvaluateAll"


@pytest.mark.parametrize("for_evals", ["run", "eval"])
async def test_an_invalid_custom_guardrail_fails_startup_even_when_disabled_for_evals(
    for_evals: str,
) -> None:
    observation = await observe(f"invalid_custom_disabled_for_evals_{for_evals}")

    assert observation.error == {
        "code": "AGENT_STARTUP.INVALID_GUARDRAIL_CONFIG",
        "title": "Invalid guardrail scope",
        "detail": "Deterministic guardrail 'Wrong scope' can only be used with TOOL "
        "scope. Found invalid scopes: ['LLM']. Please configure this guardrail to "
        "use only TOOL scope.",
        "category": "User",
        "status": None,
    }
    assert observation.nodes == []


async def test_a_guardrail_disabled_for_evals_runs_outside_an_eval() -> None:
    observation = await observe("disabled_for_evals_run")

    assert observation.error_code == "TERMINATION_GUARDRAIL_VIOLATION"


async def test_a_guardrail_disabled_for_evals_is_dropped_in_an_eval() -> None:
    observation = await observe("disabled_for_evals_eval")

    assert observation.requests == []
    assert observation.output == {"answer": "Done."}
