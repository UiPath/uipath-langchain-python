"""Edge cases on both guardrail paths: errors, reviewer edits, names, order."""

import pytest

from ._harness import (
    CV_ID,
    LOOKUP,
    NOTIFY,
    Scenario,
    answer,
    block,
    call,
    escalate,
    failed,
    filter_fields,
    finish,
    http_error,
    log,
    observation_diff,
    passed,
    review,
    run_scenario,
    validator,
)

CV = {"ID": CV_ID, "FullName": "cv.pdf", "MimeType": "application/pdf"}
WITH_CV = {"task": "Screen the CV.", "cv": CV}
_ONE = (answer(call(LOOKUP, {"name": "Ada"}, "c1")), finish())


def central():
    import httpx
    from uipath.platform.errors import EnrichedException

    response = httpx.Response(
        400,
        request=httpx.Request(
            "POST",
            "https://cloud.uipath.test/parity-org/parity-tenant/agentsruntime_/api/execution/guardrails/validate",
        ),
        headers={"X-UiPath-LlmGateway-ErrorCode": "3040"},
        json={
            "statusCode": 400,
            "message": "Request rejected due to Centralized guardrails PII: x",
        },
    )
    err = httpx.HTTPStatusError("400", request=response.request, response=response)
    blocked = EnrichedException(err)
    blocked.__cause__ = err
    return blocked


PROBES = [
    Scenario(
        name="agent_output_argument_recipient",
        guardrails=(
            validator(
                "PII",
                ["Agent"],
                escalate({"type": "ArgumentEmail", "argumentName": "reviewer"}),
            ),
        ),
        answers=(finish(),),
        verdicts={"PII": (passed(), failed("Ada"))},
        agent_input={"task": "Find Ada.", "reviewer": "lead@parity.test"},
        reviews=(review(),),
    ),
    Scenario(
        name="centralized_on_text_retry",
        guardrails=(validator("Files", ["Agent"], log(), detection_scope="Both"),),
        answers=(finish(),),
        agent_input=WITH_CV,
        verdicts={
            "Files": (
                http_error(400, '{"message": "Bad refs"}'),
                central(),
            )
        },
    ),
    Scenario(
        name="centralized_first",
        guardrails=(validator("PII", ["Tool"], log(), tools=[LOOKUP]),),
        answers=_ONE,
        verdicts={"PII": (central(),)},
    ),
    Scenario(
        name="http_429",
        guardrails=(validator("PII", ["Tool"], block(), tools=[LOOKUP]),),
        answers=_ONE,
        verdicts={"PII": (http_error(429, '{"message": "Too many"}'),)},
    ),
    Scenario(
        name="tool_input_edit_invalid_json",
        guardrails=(validator("PII", ["Tool"], escalate(), tools=[LOOKUP]),),
        answers=_ONE,
        verdicts={"PII": (failed("Ada"),)},
        reviews=(review(reviewed_inputs="{not json"),),
    ),
    Scenario(
        name="tool_input_edit_list",
        guardrails=(validator("PII", ["Tool"], escalate(), tools=[LOOKUP]),),
        answers=_ONE,
        verdicts={"PII": (failed("Ada"),)},
        reviews=(review(reviewed_inputs='["x"]'),),
    ),
    Scenario(
        name="tool_output_edit_object",
        guardrails=(validator("PII", ["Tool"], escalate(), tools=[LOOKUP]),),
        answers=_ONE,
        verdicts={"PII": (passed(), failed("Ada"))},
        tool_outputs={LOOKUP: ('{"name": "Ada"}',)},
        reviews=(review(reviewed_outputs='{"name": "Grace"}'),),
    ),
    Scenario(
        name="tool_output_empty_escalate",
        guardrails=(validator("PII", ["Tool"], escalate(), tools=[LOOKUP]),),
        answers=_ONE,
        verdicts={"PII": (passed(), failed("Ada"))},
        tool_outputs={LOOKUP: ("",)},
        reviews=(review(reviewed_outputs=""),),
    ),
    Scenario(
        name="agent_input_edit_then_second",
        guardrails=(
            validator("PII", ["Agent"], escalate()),
            validator("Judge", ["Agent"], log(), validator_type="llm_as_judge"),
        ),
        answers=(finish(),),
        verdicts={"PII": (failed("Ada"),), "Judge": (failed("x"), failed("y"))},
        reviews=(review(reviewed_inputs='"Find Grace."'),),
    ),
    Scenario(
        name="llm_input_edit_then_second",
        guardrails=(
            validator("PII", ["Llm"], escalate()),
            validator("Judge", ["Llm"], log(), validator_type="llm_as_judge"),
        ),
        answers=_ONE,
        verdicts={"PII": (failed("Ada"),), "Judge": (failed("x"),)},
        reviews=(review(reviewed_inputs='{"User prompt": "Task: Find Grace."}'),),
    ),
    Scenario(
        name="llm_output_escalate_edit_then_block",
        guardrails=(
            validator("PII", ["Llm"], escalate()),
            validator("Judge", ["Llm"], block(), validator_type="llm_as_judge"),
        ),
        answers=_ONE,
        verdicts={
            "PII": (passed(), failed("Ada")),
            "Judge": (passed(), failed("still")),
        },
        reviews=(review(reviewed_outputs='{"lookup_customer": {"name": "Grace"}}'),),
    ),
    Scenario(
        name="name_collision",
        guardrails=(
            validator("PII check", ["Tool"], log(), tools=[LOOKUP]),
            validator("PII-check", ["Tool"], log(), tools=[LOOKUP]),
        ),
        answers=_ONE,
    ),
    Scenario(
        name="name_collides_with_action_node",
        guardrails=(
            validator("PII", ["Tool"], block(), tools=[LOOKUP]),
            validator("PII block", ["Tool"], log(), tools=[LOOKUP]),
        ),
        answers=_ONE,
    ),
    Scenario(
        name="odd_name",
        guardrails=(
            validator(
                "  Ünïcode / PII!! ", ["Tool", "Llm"], escalate(), tools=[LOOKUP]
            ),
        ),
        answers=_ONE,
        verdicts={"  Ünïcode / PII!! ": (passed(), failed("x"))},
        reviews=(review(),),
    ),
    Scenario(
        name="filter_output_then_escalate",
        guardrails=(
            validator("F", ["Tool"], filter_fields(("ssn", "output")), tools=[LOOKUP]),
            validator("PII", ["Tool"], escalate(), tools=[LOOKUP]),
        ),
        answers=_ONE,
        tool_outputs={LOOKUP: ('{"name": "Ada", "ssn": "1"}',)},
        verdicts={"F": (passed(), failed("ssn")), "PII": (passed(), failed("Ada"))},
        reviews=(review(),),
    ),
    Scenario(
        name="two_calls_escalate_second_reject",
        guardrails=(validator("PII", ["Tool"], escalate(), tools=[LOOKUP]),),
        answers=(
            answer(
                call(LOOKUP, {"name": "Ada"}, "c1"),
                call(NOTIFY, {"message": "x"}, "c2"),
                call(LOOKUP, {"name": "Grace"}, "c3"),
            ),
            finish(),
        ),
        verdicts={"PII": (failed("Ada"), passed(), failed("Grace"))},
        reviews=(review(), review("Reject")),
    ),
    Scenario(
        name="outcome_lowercase",
        guardrails=(validator("PII", ["Tool"], escalate(), tools=[LOOKUP]),),
        answers=_ONE,
        verdicts={"PII": (failed("Ada"),)},
        reviews=(review("approve"),),
    ),
]


@pytest.mark.parametrize("scenario", PROBES, ids=str)
async def test_probe(scenario: Scenario) -> None:
    legacy = await run_scenario("legacy", scenario)
    middleware = await run_scenario("middleware", scenario)
    print("\nLEGACY error:", legacy.error, "\nMW error:", middleware.error)
    assert legacy == middleware, observation_diff(legacy, middleware)
