"""What a low-code agent does with an Escalate action: the task, the wait, the outcome."""

from typing import Any

import pytest

from ._harness import ENVIRONMENT, LOOKUP, Observation, run_scenario
from ._scenarios import BY_NAME

PROMPT = '"Task: Find Ada Lovelace\'s account."'
LLM_INPUT = '{"User prompt": "Task: Find Ada Lovelace\'s account."}'
AGENT_TRACE = (
    f"https://cloud.uipath.test/{ENVIRONMENT['UIPATH_ORGANIZATION_ID']}/agents_/"
    f"deployed/{ENVIRONMENT['UIPATH_FOLDER_KEY']}/{ENVIRONMENT['UIPATH_PROCESS_UUID']}/"
    f"{ENVIRONMENT['PROJECT_KEY']}/{ENVIRONMENT['UIPATH_PROCESS_VERSION']}/traces/"
    f"{ENVIRONMENT['UIPATH_TRACE_ID']}"
)

STAGES: dict[str, tuple[str, str, str, dict[str, str]]] = {
    # stage: (parent node, check node, component, inputs and outputs shown)
    "agent_input": (
        "init",
        "agent_pre_execution_pii",
        "Agent",
        {"Inputs": PROMPT},
    ),
    "agent_output": (
        "terminate",
        "agent_post_execution_pii",
        "Agent",
        {"Inputs": PROMPT, "Outputs": '{"answer": "Done."}'},
    ),
    "llm_input": ("agent", "llm_pre_execution_pii", "LLM call", {"Inputs": LLM_INPUT}),
    "llm_output": (
        "agent",
        "llm_post_execution_pii",
        "LLM call",
        {"Inputs": LLM_INPUT, "Outputs": '{"lookup_customer": {"name": "Ada"}}'},
    ),
    "tool_input": (
        LOOKUP,
        "tool_pre_execution_pii",
        LOOKUP,
        {"Inputs": '{"name": "Ada"}'},
    ),
    "tool_output": (
        LOOKUP,
        "tool_post_execution_pii",
        LOOKUP,
        {"Inputs": '{"name": "Ada"}', "Outputs": "Ada: 1815"},
    ),
}


async def observe(name: str) -> Observation:
    return await run_scenario(BY_NAME[name])


def expected_task(stage: str) -> dict[str, Any]:
    _, _, component, shown = STAGES[stage]
    data: dict[str, Any] = {
        "GuardrailName": "PII",
        "GuardrailDescription": "Checks PII.",
        "Component": component,
        "Tool": component,
        "TenantName": "ParityTenant",
        "ExecutionStage": "PostExecution" if "Outputs" in shown else "PreExecution",
        "GuardrailResult": "Person: Ada Lovelace",
        "AgentTrace": AGENT_TRACE,
        "Inputs": shown["Inputs"],
        "ToolInputs": shown["Inputs"],
    }
    if "Outputs" in shown:
        data["Outputs"] = data["ToolOutputs"] = shown["Outputs"]
    return {
        "title": "Agents Guardrail Task",
        "data": data,
        "app_name": "GuardrailReview",
        "app_folder_path": "/Shared/Review",
        "recipient": {
            "value": "admin@parity.test",
            "values": None,
            "type": "UserEmail",
            "displayName": "admin@parity.test",
        },
        "other": {},
    }


@pytest.mark.parametrize("stage", STAGES)
async def test_the_task_shows_what_the_check_read(stage: str) -> None:
    observation = await observe(f"escalate_{stage}_approve")

    assert observation.tasks == [expected_task(stage)]


@pytest.mark.parametrize("stage", STAGES)
async def test_the_run_waits_on_the_created_task(stage: str) -> None:
    parent, check, _, _ = STAGES[stage]

    observation = await observe(f"escalate_{stage}_approve")

    assert [
        (i["type"], i["value"]["action"]["id"]) for i in observation.interrupts
    ] == [("WaitEscalation", 1001)]
    waited = observation.interrupts[0]["value"]
    assert waited["app_name"] == "GuardrailReview"
    assert waited["app_folder_path"] == "/Shared/Review"
    assert "recipient" not in waited
    assert observation.nodes_under(parent).count(f"{check}_hitl") == 2
    assert f"{check}_hitl_create_task" in observation.nodes_under(parent)
    assert observation.error is None
    assert observation.output == {"answer": "Done."}


async def test_a_pending_review_leaves_the_run_suspended() -> None:
    observation = await observe("escalate_tool_input_pending")

    assert observation.output is None
    assert observation.error is None
    assert observation.tool_calls == []
    assert len(observation.tasks) == 1


@pytest.mark.parametrize("stage", STAGES)
@pytest.mark.parametrize(
    "outcome, reason, review_data",
    [
        (
            "reject_reason",
            "Not this customer.",
            {"reason": "Not this customer.", "reviewed_by": "Reviewer One"},
        ),
        ("reject_no_reason", "None", {"reviewed_by": "Reviewer One"}),
        ("missing_outcome", "None", {}),
    ],
)
async def test_anything_but_approve_rejects(
    stage: str, outcome: str, reason: str, review_data: dict[str, str]
) -> None:
    observation = await observe(f"escalate_{stage}_{outcome}")

    assert observation.error == {
        "code": "AGENT_RUNTIME.TERMINATION_ESCALATION_REJECTED",
        "title": "Escalation rejected",
        "detail": "Action was rejected after reviewing the task created by guardrail "
        f"[PII], with reason: {reason}",
        "category": "User",
        "status": None,
        "review_data": review_data,
    }
    assert observation.output is None


async def test_an_agent_input_edit_replaces_the_user_message() -> None:
    observation = await observe("escalate_agent_input_approve_edit")

    human = [m["content"] for m in observation.messages if m["type"] == "human"]
    assert human == ["Find Grace."]


async def test_an_agent_output_edit_becomes_the_job_output() -> None:
    observation = await observe("escalate_agent_output_approve_edit")

    assert observation.output == {"answer": "Edited by the reviewer."}


async def test_an_llm_input_edit_reaches_the_model() -> None:
    observation = await observe("escalate_llm_input_approve_edit")

    human = [m["content"] for m in observation.model_inputs[0] if m["type"] == "human"]
    assert human == ["Task: Find Grace."]


async def test_an_llm_output_edit_changes_the_call() -> None:
    observation = await observe("escalate_llm_output_approve_edit")

    assert observation.tool_calls == [
        (LOOKUP, {"name": "Grace", "note": "", "urgent": False})
    ]


async def test_a_tool_input_edit_changes_the_args_in_history() -> None:
    observation = await observe("escalate_tool_input_approve_edit")

    assert observation.tool_calls == [
        (LOOKUP, {"name": "Grace", "note": "", "urgent": False})
    ]
    ai = next(m for m in observation.messages if m["type"] == "ai")
    assert ai["tool_calls"] == [{"name": LOOKUP, "id": "c1", "args": {"name": "Grace"}}]


async def test_a_tool_output_edit_is_written_verbatim() -> None:
    observation = await observe("escalate_tool_output_approve_edit")

    tool = next(m for m in observation.messages if m["type"] == "tool")
    assert tool["content"] == "Grace: 1906"


async def test_an_argument_recipient_is_not_found_in_the_guard_state() -> None:
    """The guard node's state model has no input fields, so the argument is missing."""
    observation = await observe("escalate_argument_recipient")

    assert observation.error == {
        "type": "ValueError",
        "message": "Argument 'reviewer' has no value in agent input.",
    }
    assert observation.tasks == []


async def test_filter_then_escalate_shows_the_filtered_args() -> None:
    observation = await observe("filter_then_escalate_tool_input")

    assert observation.tasks[0]["data"]["Inputs"] == '{"name": "Ada"}'
    assert observation.requests[0]["input"] == '{"name": "Ada"}'
    assert observation.tool_calls == [
        (LOOKUP, {"name": "Ada", "note": "", "urgent": False})
    ]


async def test_the_next_guardrail_checks_the_reviewers_edit() -> None:
    observation = await observe("escalate_edit_then_second_guardrail")

    assert [(r["guardrailName"], r["input"]) for r in observation.requests[:2]] == [
        ("PII", '{"name": "Ada"}'),
        ("Judge", '{"name": "Grace", "note": "edited"}'),
    ]
    assert observation.tool_calls == [
        (LOOKUP, {"name": "Grace", "note": "edited", "urgent": False})
    ]


async def test_a_suspending_tool_waits_after_the_review() -> None:
    observation = await observe("suspending_tool_behind_input_escalate")

    assert [i["type"] for i in observation.interrupts] == ["WaitEscalation", "dict"]
    assert observation.interrupts[1]["value"] == {"confirm": "Ada"}
    tool = next(m for m in observation.messages if m["type"] == "tool")
    assert tool["content"] == "confirmed: yes"
    assert observation.output == {"answer": "Done."}


@pytest.mark.parametrize(
    "name, detail",
    [
        (
            "escalate_llm_input_edit_unmapped",
            "The reviewer's edit of the model's input doesn't map back onto what was "
            "checked, so the run stops rather than go on with the unedited content.",
        ),
        (
            "escalate_llm_output_edit_empty",
            "The reviewer's edit leaves the model's answer empty, so the run stops.",
        ),
    ],
)
async def test_an_llm_edit_that_cannot_be_applied_stops_the_run(
    name: str, detail: str
) -> None:
    observation = await observe(name)

    assert observation.error == {
        "code": "AGENT_RUNTIME.TERMINATION_ESCALATION_ERROR",
        "title": "The guardrail's edit could not be applied",
        "detail": detail,
        "category": "User",
        "status": None,
    }
