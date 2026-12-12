"""What the legacy path does at each scope and stage with a built-in validator.

These pin today's behaviour; the parity tests hold the middleware path to it.
"""

import pytest

from ._harness import LOOKUP, NOTIFY, Observation, run_scenario
from ._scenarios import BY_NAME

LOG_ACTION = "uipath_langchain.agent.guardrails.actions.log_action"
PROMPT = "Task: Find Ada Lovelace's account."

STAGES = {
    # stage: (parent node, check node, request index, text sent, scope, stage)
    "agent_input": ("init", "agent_pre_execution_pii", 0, PROMPT, "AGENT", "PRE"),
    "agent_output": (
        "terminate",
        "agent_post_execution_pii",
        1,
        "{'answer': 'Done.'}",
        "AGENT",
        "POST",
    ),
    "llm_input": (
        "agent",
        "llm_pre_execution_pii",
        0,
        '{"User prompt": "Task: Find Ada Lovelace\'s account."}',
        "LLM",
        "PRE",
    ),
    "llm_output": (
        "agent",
        "llm_post_execution_pii",
        1,
        '{"lookup_customer": {"name": "Ada"}}',
        "LLM",
        "POST",
    ),
    "tool_input": (
        LOOKUP,
        "tool_pre_execution_pii",
        0,
        '{"name": "Ada"}',
        "TOOL",
        "PRE",
    ),
    "tool_output": (LOOKUP, "tool_post_execution_pii", 1, "ok", "TOOL", "POST"),
}


async def legacy(name: str) -> Observation:
    return await run_scenario("legacy", BY_NAME[name])


@pytest.mark.parametrize("stage", STAGES)
async def test_a_passing_check_runs_no_action(stage: str) -> None:
    parent, check, index, text, _, _ = STAGES[stage]

    observation = await legacy(f"{stage}_block_pass")

    assert observation.error is None
    assert observation.output == {"answer": "Done."}
    assert check in observation.nodes_under(parent)
    assert not [n for n in observation.nodes if n.startswith(f"{parent}/{check}_")]
    assert observation.requests[index]["input"] == text
    assert observation.logs == []


@pytest.mark.parametrize("stage", STAGES)
async def test_block_stops_the_run_at_the_check(stage: str) -> None:
    parent, check, index, text, _, _ = STAGES[stage]

    observation = await legacy(f"{stage}_block_violation")

    assert observation.error == {
        "code": "AGENT_RUNTIME.TERMINATION_GUARDRAIL_VIOLATION",
        "title": "Guardrail violation",
        "detail": "Execution was blocked by guardrail [PII], with reason: PII found.",
        "category": "User",
        "status": None,
    }
    assert observation.output is None
    assert observation.nodes_under(parent)[-2:] == [check, f"{check}_block"]
    assert len(observation.requests) == index + 1
    assert observation.requests[index]["input"] == text
    assert observation.requests[index]["terminationMode"] == "FailFast"
    assert observation.requests[index]["actionType"] == "Block"
    ran_tool = stage in ("agent_output", "tool_output")
    assert bool(observation.tool_calls) is ran_tool


@pytest.mark.parametrize("stage", STAGES)
async def test_log_writes_one_line_and_the_run_goes_on(stage: str) -> None:
    parent, check, index, _, scope, when = STAGES[stage]

    observation = await legacy(f"{stage}_log_violation")

    assert observation.error is None
    assert observation.output == {"answer": "Done."}
    assert f"{check}_log" in observation.nodes_under(parent)
    assert observation.requests[index]["terminationMode"] == "FailFast"
    assert observation.logs == [
        (
            LOG_ACTION,
            "WARNING",
            f"Guardrail [PII] validation failed for [{scope}] [{when}_EXECUTION] "
            "with the following reason: Person: Ada Lovelace",
        )
    ]


async def test_each_check_sends_its_scope_stage_and_action() -> None:
    observation = await legacy("llm_input_log_pass")

    assert [
        (r["scope"], r["executionStage"], r["actionType"], r["terminationMode"])
        for r in observation.requests
    ] == [
        ("Llm", "preExecution", "Log", "FailFast"),
        ("Llm", "postExecution", "Log", "FailFast"),
    ] * 2
    assert observation.nodes == [
        "init",
        "agent",
        "agent/llm_pre_execution_pii",
        "agent/llm",
        "agent/llm_post_execution_pii",
        LOOKUP,
        "agent",
        "agent/llm_pre_execution_pii",
        "agent/llm",
        "agent/llm_post_execution_pii",
        "terminate",
    ]


async def test_agent_checks_run_after_init_and_inside_terminate() -> None:
    observation = await legacy("agent_input_log_pass")

    assert observation.nodes == [
        "init",
        "init/guarded-init",
        "init/agent_pre_execution_pii",
        "agent",
        LOOKUP,
        "agent",
        "terminate",
        "terminate/guarded-terminate",
        "terminate/agent_post_execution_pii",
    ]


async def test_termination_mode_follows_the_action() -> None:
    observation = await legacy("termination_mode_per_action")

    assert [
        (r["guardrailName"], r["executionStage"], r["terminationMode"])
        for r in observation.requests
    ] == [
        ("With block", "preExecution", "FailFast"),
        ("With log", "preExecution", "FailFast"),
        ("With filter", "preExecution", "EvaluateAll"),
        ("With escalate", "preExecution", "EvaluateAll"),
        ("With block", "postExecution", "FailFast"),
        ("With log", "postExecution", "FailFast"),
        ("With filter", "postExecution", "EvaluateAll"),
        ("With escalate", "postExecution", "EvaluateAll"),
    ]


async def test_two_guardrails_on_one_stage_run_in_agent_json_order() -> None:
    observation = await legacy("two_guardrails_one_stage")

    assert [r["guardrailName"] for r in observation.requests] == [
        "First check",
        "Second check",
    ] * 6
    assert [
        (level, message.split(" with ")[0]) for _, level, message in observation.logs
    ] == [
        (
            "INFO",
            "Guardrail [First check] validation failed for [AGENT] [PRE_EXECUTION]",
        ),
        (
            "ERROR",
            "Guardrail [Second check] validation failed for [AGENT] [PRE_EXECUTION]",
        ),
        ("INFO", "Guardrail [First check] validation failed for [LLM] [PRE_EXECUTION]"),
        (
            "ERROR",
            "Guardrail [Second check] validation failed for [LLM] [PRE_EXECUTION]",
        ),
        (
            "INFO",
            "Guardrail [First check] validation failed for [LLM] [POST_EXECUTION]",
        ),
        (
            "ERROR",
            "Guardrail [Second check] validation failed for [LLM] [POST_EXECUTION]",
        ),
        ("INFO", "Guardrail [First check] validation failed for [LLM] [PRE_EXECUTION]"),
        (
            "ERROR",
            "Guardrail [Second check] validation failed for [LLM] [PRE_EXECUTION]",
        ),
        (
            "INFO",
            "Guardrail [First check] validation failed for [LLM] [POST_EXECUTION]",
        ),
        (
            "ERROR",
            "Guardrail [Second check] validation failed for [LLM] [POST_EXECUTION]",
        ),
        (
            "INFO",
            "Guardrail [First check] validation failed for [AGENT] [POST_EXECUTION]",
        ),
        (
            "ERROR",
            "Guardrail [Second check] validation failed for [AGENT] [POST_EXECUTION]",
        ),
    ]
    assert observation.nodes_under("terminate") == [
        "guarded-terminate",
        "agent_post_execution_first_check",
        "agent_post_execution_first_check_log",
        "agent_post_execution_second_check",
        "agent_post_execution_second_check_log",
    ]


async def test_several_calls_in_one_answer_are_checked_one_after_another() -> None:
    observation = await legacy("several_tool_calls_one_answer")

    assert [(r["executionStage"], r["input"]) for r in observation.requests] == [
        ("preExecution", '{"name": "Ada"}'),
        ("postExecution", "Ada: 1815"),
        ("preExecution", '{"name": "Grace"}'),
        ("postExecution", "Grace: 1906"),
    ]
    assert [name for name, _ in observation.tool_calls] == [LOOKUP, NOTIFY, LOOKUP]
    assert [n for n in observation.nodes if "/" not in n] == [
        "init",
        "agent",
        LOOKUP,
        NOTIFY,
        LOOKUP,
        "agent",
        "terminate",
    ]
    assert [m for _, _, m in observation.logs] == [
        "Guardrail [PII] validation failed for [TOOL] [PRE_EXECUTION] with the "
        "following reason: Grace"
    ]


async def test_a_block_on_the_second_call_of_a_tool_keeps_the_first_result() -> None:
    observation = await legacy("same_tool_twice_block_second")

    assert observation.tool_calls == [
        (LOOKUP, {"name": "Ada", "note": "", "urgent": False})
    ]
    assert [r["input"] for r in observation.requests] == [
        '{"name": "Ada"}',
        "ok",
        '{"name": "Grace"}',
    ]
    assert [m["type"] for m in observation.messages] == [
        "system",
        "human",
        "ai",
        "tool",
    ]
    assert observation.error_code == "TERMINATION_GUARDRAIL_VIOLATION"


async def test_tool_payloads_are_the_json_args_and_the_raw_result() -> None:
    observation = await legacy("tool_payload_text")

    assert [r["input"] for r in observation.requests] == [
        '{"name": "Zo\\u00eb", "urgent": true}',
        '{"a": 1, "ok": true}',
        '{"name": "Ada"}',
        "hello",
    ]


async def test_agent_payloads_are_the_last_message_and_the_output_repr() -> None:
    observation = await legacy("agent_payload_text")

    assert [r["input"] for r in observation.requests] == [
        PROMPT,
        "{'answer': 'Ada was born in 1815.'}",
    ]
    assert observation.output == {"answer": "Ada was born in 1815."}


async def test_agent_input_with_content_blocks_sends_their_repr() -> None:
    observation = await legacy("agent_input_list_content")

    assert (
        observation.requests[0]["input"] == "[{'type': 'text', 'text': 'Look up Ada.'}]"
    )


async def test_an_empty_agent_input_is_still_evaluated() -> None:
    observation = await legacy("agent_input_empty")

    assert [r["input"] for r in observation.requests] == ["", "{'answer': 'Done.'}"]
    assert "attachments" not in observation.requests[0]
