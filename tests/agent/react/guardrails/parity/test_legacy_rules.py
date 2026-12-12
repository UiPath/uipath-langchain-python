"""What the legacy path does with custom rules on a tool's input and output."""

from ._harness import LOOKUP, Observation, run_scenario
from ._scenarios import BY_NAME

LOG_ACTION = "uipath_langchain.agent.guardrails.actions.log_action"
NOT_JSON = (
    "uipath_langchain.agent.guardrails.utils",
    "WARNING",
    "Tool output is not valid JSON or Python literal",
)
FILTERED_CALL = {"name": LOOKUP, "id": "c1", "args": {"name": "Ada"}}


async def legacy(name: str) -> Observation:
    return await run_scenario("legacy", BY_NAME[name])


def ai_messages(messages: list[dict[str, object]]) -> list[dict[str, object]]:
    return [m for m in messages if m["type"] == "ai"]


async def test_rules_are_evaluated_locally_on_every_tool_stage() -> None:
    observation = await legacy("rule_tool_input_pass")

    assert observation.requests == []
    assert observation.nodes_under(LOOKUP) == [
        "tool_pre_execution_secret_note",
        LOOKUP,
        "tool_post_execution_secret_note",
    ]
    # The output check parses a plain-text result twice, warning each time.
    assert observation.logs == [NOT_JSON, NOT_JSON]


async def test_a_rule_block_on_input_stops_before_the_tool() -> None:
    observation = await legacy("rule_tool_input_block")

    assert observation.tool_calls == []
    assert observation.error == {
        "code": "AGENT_RUNTIME.TERMINATION_GUARDRAIL_VIOLATION",
        "title": "Guardrail violation",
        "detail": "Execution was blocked by guardrail [Secret note], with reason: "
        "Secret note.",
        "category": "User",
        "status": None,
    }


async def test_a_rule_log_names_the_matched_conditions() -> None:
    observation = await legacy("rule_tool_input_log")

    assert observation.logs[0] == (
        LOG_ACTION,
        "WARNING",
        "Guardrail [Secret note] validation failed for [TOOL] [PRE_EXECUTION] with "
        "the following reason: Data matched all guardrail conditions: "
        "[note contains 'secret']",
    )
    assert observation.tool_calls == [
        (LOOKUP, {"name": "Ada", "note": "secret plan", "urgent": False})
    ]


async def test_filter_on_input_rewrites_the_call_in_the_model_history() -> None:
    observation = await legacy("rule_tool_input_filter")

    assert observation.tool_calls == [
        (LOOKUP, {"name": "Ada", "note": "", "urgent": False})
    ]
    rewritten = ai_messages(observation.messages)[0]
    assert rewritten["tool_calls"] == [FILTERED_CALL]
    # replace_tool_calls also puts the calls in the content as blocks.
    assert rewritten["content"] == [{"type": "tool_call", **FILTERED_CALL}]
    next_model_call = observation.model_inputs[1]
    assert ai_messages(next_model_call)[0]["tool_calls"] == [FILTERED_CALL]
    assert "tool_pre_execution_secret_note_filter" in observation.nodes_under(LOOKUP)


async def test_a_rule_block_on_output_stops_after_the_tool() -> None:
    observation = await legacy("rule_tool_output_block")

    assert len(observation.tool_calls) == 1
    assert observation.error_code == "TERMINATION_GUARDRAIL_VIOLATION"
    assert observation.model_inputs and len(observation.model_inputs) == 1


async def test_a_rule_log_on_output() -> None:
    observation = await legacy("rule_tool_output_log")

    assert observation.logs == [
        (
            LOG_ACTION,
            "WARNING",
            "Guardrail [SSN out] validation failed for [TOOL] [POST_EXECUTION] with "
            "the following reason: Data matched all guardrail conditions: "
            "[ssn isNotEmpty]",
        )
    ]


async def test_filter_on_output_rewrites_the_tool_result_as_json() -> None:
    observation = await legacy("rule_tool_output_filter")

    tool_message = next(m for m in observation.messages if m["type"] == "tool")
    assert tool_message["content"] == '{"name": "Ada"}'
    seen = next(m for m in observation.model_inputs[1] if m["type"] == "tool")
    assert seen["content"] == '{"name": "Ada"}'
    assert observation.logs == []


async def test_empty_tool_outputs_are_still_checked() -> None:
    observation = await legacy("empty_tool_outputs")

    builtin = [
        r["input"]
        for r in observation.requests
        if r["executionStage"] == "postExecution"
    ]
    # The fourth call returns a Command without a message, so its check reads the
    # previous call's result; the router then runs that call again.
    assert builtin == ["", "[]", "{}", "{}", "late"]
    assert [args["name"] for _, args in observation.tool_calls] == [
        "a",
        "b",
        "c",
        "d",
        "d",
    ]
    rule_logs = [m for name, _, m in observation.logs if name == LOG_ACTION]
    # Empty results reach the rule as {}, where an Always rule does not fire.
    assert (
        rule_logs
        == [
            "Guardrail [Every output] validation failed for [TOOL] [POST_EXECUTION] "
            "with the following reason: Always rule enforced"
        ]
        * 2
    )
    assert observation.logs.count(NOT_JSON) == 2
