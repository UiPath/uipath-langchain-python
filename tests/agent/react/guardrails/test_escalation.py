"""The low-code Escalate creates its task in one node and waits for its review in the next."""

import json
from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Any

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.messages.content import create_tool_call
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.constants import END, START
from langgraph.graph import StateGraph
from langgraph.types import Command
from uipath.agent.models.agent import StandardRecipient
from uipath.core.guardrails import GuardrailValidationErrorType
from uipath.platform.action_center._tasks_service import TasksService
from uipath.platform.action_center.tasks import Task
from uipath.platform.common import UiPathConfig, WaitEscalation
from uipath.platform.guardrails import GuardrailScope

from uipath_langchain.agent.exceptions import AgentRuntimeError, AgentRuntimeErrorCode
from uipath_langchain.agent.guardrails import build_guardrails_with_actions
from uipath_langchain.agent.guardrails.types import ExecutionStage
from uipath_langchain.agent.react.guardrails import _host
from uipath_langchain.agent.react.guardrails._actions import Guard, node_name
from uipath_langchain.agent.react.guardrails._builder import (
    build_react_agent_guardrails,
)
from uipath_langchain.agent.react.guardrails._escalation import (
    LowCodeEscalateAction,
)
from uipath_langchain.guardrails._reviews import (
    GuardrailReview,
    GuardrailReviewOutcome,
    register_guardrail_review_tracker,
    review_tracker,
)
from uipath_langchain.guardrails.middlewares._grouping import GUARDRAIL_STATE_KEY

from ._fixtures import LOOKUP, escalate, parsed, tools, validator
from .parity._harness import run_scenario
from .parity._scenarios import SCENARIOS

SCOPES = {
    GuardrailScope.AGENT: "Agent",
    GuardrailScope.LLM: "Llm",
    GuardrailScope.TOOL: "Tool",
}
STAGES = (ExecutionStage.PRE_EXECUTION, ExecutionStage.POST_EXECUTION)


@dataclass
class _Tracker:
    calls: list[tuple[str, GuardrailReview, GuardrailReviewOutcome | None]] = field(
        default_factory=list
    )

    def paused(self, review: GuardrailReview) -> None:
        self.calls.append(("paused", review, None))

    def decided(self, review: GuardrailReview, outcome: GuardrailReviewOutcome) -> None:
        self.calls.append(("decided", review, outcome))


@pytest.fixture(autouse=True)
def platform(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("UIPATH_URL", "https://cloud.uipath.test/org/tenant")
    monkeypatch.setenv("UIPATH_ACCESS_TOKEN", "token")
    monkeypatch.setenv("UIPATH_TENANT_NAME", "Tenant")


@pytest.fixture
def created(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    tasks: list[dict[str, Any]] = []

    async def create_async(
        _self: Any, title: str, data: dict[str, Any] | None = None, **kwargs: Any
    ) -> Task:
        tasks.append({"title": title, "data": data, **kwargs})
        task_id = 1000 + len(tasks)
        return Task(id=task_id, key=f"key-{task_id}", title=title, data=data)

    monkeypatch.setattr(TasksService, "create_async", create_async)
    return tasks


@pytest.fixture
def tracker() -> Iterator[_Tracker]:
    previous = review_tracker()
    recorder = _Tracker()
    register_guardrail_review_tracker(recorder)
    yield recorder
    register_guardrail_review_tracker(previous)


def _guard(scope: GuardrailScope, stage: ExecutionStage) -> tuple[Guard, Any]:
    tool = LOOKUP if scope == GuardrailScope.TOOL else None
    (react,) = build_react_agent_guardrails(
        parsed(
            validator(
                "PII", [SCOPES[scope]], escalate(), tools=[tool] if tool else None
            )
        ),
        tools(),
    ).guardrails
    guard = Guard(
        stages=react.stages,
        scope=scope,
        stage=stage,
        guarded_node=tool or "node",
        check_node=node_name(scope, stage, "PII"),
        tool_name=tool,
    )
    return guard, react.action


def _verdict(reason: str = "Person: Ada", **result: Any) -> dict[str, Any]:
    return {
        "result": {"result": "validation_failed", "reason": reason, **result},
        "payload": "Ada",
        "checked_at": 1,
    }


def _graph(guard: Guard, action: LowCodeEscalateAction) -> Any:
    builder = StateGraph(_host.guard_state(None))
    (create_name, create), (wait_name, wait) = action.nodes(guard)
    builder.add_node(create_name, create, input_schema=builder.state_schema)
    builder.add_node(wait_name, wait, input_schema=builder.state_schema)
    builder.add_edge(START, create_name)
    builder.add_edge(create_name, wait_name)
    builder.add_edge(wait_name, END)
    return builder.compile(checkpointer=InMemorySaver())


def _call(args: dict[str, Any]) -> AIMessage:
    return AIMessage(
        content="",
        id="answer",
        tool_calls=[create_tool_call(name=LOOKUP, args=args, id="c1")],
    )


def _state(
    scope: GuardrailScope, stage: ExecutionStage, verdict: dict[str, Any]
) -> dict[str, Any]:
    messages: list[Any] = [HumanMessage(content="Find Ada.", id="human")]
    inner: dict[str, Any] = {}
    if scope == GuardrailScope.TOOL:
        messages.append(_call({"name": "Ada"}))
        if stage == ExecutionStage.POST_EXECUTION:
            messages.append(
                ToolMessage(content="Ada: 1815", tool_call_id="c1", id="result")
            )
    elif scope == GuardrailScope.LLM and stage == ExecutionStage.POST_EXECUTION:
        messages.append(AIMessage(content="Ada is a customer.", id="answer"))
    elif scope == GuardrailScope.AGENT and stage == ExecutionStage.POST_EXECUTION:
        messages.append(AIMessage(content="Done.", id="answer"))
        inner["agent_result"] = {"answer": "Ada is a customer."}
    guard = node_name(scope, stage, "PII")
    return {
        "messages": messages,
        "inner_state": inner,
        GUARDRAIL_STATE_KEY: {guard: verdict},
    }


def _review(action: str | None = "Approve", **data: str) -> Task:
    return Task(
        id=9000,
        action=action,
        data=data,
        status=2,
        completed_by_user={"displayName": "Reviewer", "emailAddress": "r@b.test"},
    )


async def _run(
    scope: GuardrailScope,
    stage: ExecutionStage,
    answer: Task,
    verdict: dict[str, Any] | None = None,
) -> tuple[Any, Any, dict[str, Any]]:
    guard, action = _guard(scope, stage)
    graph = _graph(guard, action)
    config: Any = {"configurable": {"thread_id": "t"}}
    await graph.ainvoke(_state(scope, stage, verdict or _verdict()), config)
    paused = await graph.aget_state(config)
    try:
        await graph.ainvoke(Command(resume=answer), config)
    finally:
        after = await graph.aget_state(config)
    return paused, after, config


@pytest.mark.parametrize("stage", STAGES, ids=lambda s: s.name)
@pytest.mark.parametrize("scope", list(SCOPES), ids=lambda s: s.name)
def test_the_two_nodes_have_the_old_names(
    scope: GuardrailScope, stage: ExecutionStage
) -> None:
    guard, action = _guard(scope, stage)
    definition = parsed(
        validator(
            "PII",
            [SCOPES[scope]],
            escalate(),
            tools=[LOOKUP] if scope == GuardrailScope.TOOL else None,
        )
    )
    ((old_guardrail, old_action),) = build_guardrails_with_actions(definition, tools())

    old = old_action.action_node(
        guardrail=old_guardrail,
        scope=scope,
        execution_stage=stage,
        guarded_component_name=guard.guarded_node,
    )

    assert isinstance(old, list)
    assert [name for name, _ in action.nodes(guard)] == [name for name, _ in old]


def test_the_action_is_built_from_the_old_fields() -> None:
    _, action = _guard(GuardrailScope.AGENT, ExecutionStage.PRE_EXECUTION)

    assert isinstance(action, LowCodeEscalateAction)
    assert (action.app_name, action.app_folder_path, action.version) == (
        "Review",
        "/Shared",
        1,
    )
    assert isinstance(action.agent_recipient, StandardRecipient)
    assert action.agent_recipient.value == "a@b.test"


async def test_the_create_node_creates_one_task_and_saves_it_in_the_verdict(
    created: list[dict[str, Any]],
) -> None:
    guard, action = _guard(GuardrailScope.TOOL, ExecutionStage.PRE_EXECUTION)
    (_, create), _ = action.nodes(guard)
    verdict = _verdict(
        "Provider down.", errorType=GuardrailValidationErrorType.PROVIDER_ERROR.value
    )
    state = _host.guard_state(None)(
        **_state(GuardrailScope.TOOL, ExecutionStage.PRE_EXECUTION, verdict)
    )

    update = await create(state)

    (task,) = created
    assert task["title"] == "Agents Guardrail Task"
    assert task["app_name"] == "Review"
    assert task["app_folder_path"] == "/Shared"
    assert (task["recipient"].type, task["recipient"].value) == (
        "UserEmail",
        "a@b.test",
    )
    assert task["data"]["Component"] == LOOKUP
    assert task["data"]["ExecutionStage"] == "PreExecution"
    assert task["data"]["Inputs"] == json.dumps({"name": "Ada"})
    assert task["data"]["GuardrailResult"] == (
        "Guardrail could not be evaluated "
        f"({GuardrailValidationErrorType.PROVIDER_ERROR.value}): Provider down."
    )
    saved = update[GUARDRAIL_STATE_KEY][guard.check_node]
    assert saved == {
        **verdict,
        "task": saved["task"],
        "files_listed": False,
        "assigned_to": "A",
        "task_url": f"{UiPathConfig.base_url}/actions_/tasks/1001",
    }
    assert saved["task"]["id"] == 1001
    assert set(update) == {GUARDRAIL_STATE_KEY}

    replayed = _host.guard_state(None)(
        **{**state.model_dump(), GUARDRAIL_STATE_KEY: update[GUARDRAIL_STATE_KEY]}
    )
    assert await create(replayed) == {}
    assert len(created) == 1


async def test_the_create_node_needs_its_verdict() -> None:
    guard, action = _guard(GuardrailScope.AGENT, ExecutionStage.PRE_EXECUTION)
    (_, create), (_, wait) = action.nodes(guard)
    state = _host.guard_state(None)(messages=[HumanMessage(content="Hi")])

    for node in (create, wait):
        with pytest.raises(AgentRuntimeError) as raised:
            await node(state)
        assert raised.value.error_info.title == "Guardrail verdict is missing"


async def test_the_wait_node_interrupts_as_the_old_node(
    created: list[dict[str, Any]], tracker: _Tracker
) -> None:
    guard, action = _guard(GuardrailScope.TOOL, ExecutionStage.PRE_EXECUTION)
    graph = _graph(guard, action)
    config: Any = {"configurable": {"thread_id": "t"}}

    await graph.ainvoke(
        _state(GuardrailScope.TOOL, ExecutionStage.PRE_EXECUTION, _verdict()), config
    )

    (pending,) = (await graph.aget_state(config)).interrupts
    assert isinstance(pending.value, WaitEscalation)
    assert pending.value.action.id == 1001
    assert pending.value.app_name == "Review"
    assert pending.value.app_folder_path == "/Shared"
    assert pending.value.recipient is None
    ((event, review, outcome),) = tracker.calls
    assert event == "paused" and outcome is None
    assert review.guardrail_name == "PII"
    assert review.task_id == 1001
    assert review.task_url == f"{UiPathConfig.base_url}/actions_/tasks/1001"
    assert review.assigned_to == "A"


async def test_approve_without_edits_changes_nothing_and_removes_the_verdict(
    created: list[dict[str, Any]], tracker: _Tracker
) -> None:
    paused, after, _ = await _run(
        GuardrailScope.TOOL, ExecutionStage.PRE_EXECUTION, _review()
    )

    assert after.values["messages"] == paused.values["messages"]
    assert after.values[GUARDRAIL_STATE_KEY] == {}
    assert len(created) == 1
    assert [event for event, _, _ in tracker.calls] == ["paused", "decided"]
    _, review, outcome = tracker.calls[1]
    assert review.task_id == 1001 and review.assigned_to == "A"
    assert outcome is not None
    assert outcome.approved and outcome.error is None
    assert outcome.reviewed_by == "Reviewer"
    assert outcome.task_id == 9000


@pytest.mark.parametrize(
    ("scope", "stage", "edit", "check"),
    [
        (
            GuardrailScope.AGENT,
            ExecutionStage.PRE_EXECUTION,
            {"ReviewedInputs": '"Find Grace."'},
            lambda v: v["messages"][-1].content == "Find Grace.",
        ),
        (
            GuardrailScope.AGENT,
            ExecutionStage.POST_EXECUTION,
            {"ReviewedOutputs": '{"answer": "Edited."}'},
            lambda v: v["inner_state"].agent_result == {"answer": "Edited."},
        ),
        (
            GuardrailScope.LLM,
            ExecutionStage.PRE_EXECUTION,
            {"ReviewedInputs": '{"User prompt": "Find Grace."}'},
            lambda v: v["messages"][-1].content == "Find Grace.",
        ),
        (
            GuardrailScope.LLM,
            ExecutionStage.POST_EXECUTION,
            {"ReviewedOutputs": '"Grace is a customer."'},
            lambda v: v["messages"][-1].content == "Grace is a customer.",
        ),
        (
            GuardrailScope.TOOL,
            ExecutionStage.PRE_EXECUTION,
            {"ReviewedInputs": '{"name": "Grace"}'},
            lambda v: v["messages"][-1].tool_calls[0]["args"] == {"name": "Grace"},
        ),
        (
            GuardrailScope.TOOL,
            ExecutionStage.POST_EXECUTION,
            {"ReviewedOutputs": "Grace: 1906"},
            lambda v: v["messages"][-1].content == "Grace: 1906",
        ),
    ],
    ids=["agent_in", "agent_out", "llm_in", "llm_out", "tool_in", "tool_out"],
)
async def test_approve_applies_the_reviewers_edit(
    created: list[dict[str, Any]],
    tracker: _Tracker,
    scope: GuardrailScope,
    stage: ExecutionStage,
    edit: dict[str, str],
    check: Any,
) -> None:
    _, after, _ = await _run(scope, stage, _review(**edit))

    assert check(after.values)
    assert after.values[GUARDRAIL_STATE_KEY] == {}
    outcome = tracker.calls[-1][2]
    assert outcome is not None and outcome.approved
    reviewed = edit.get("ReviewedInputs") or edit.get("ReviewedOutputs")
    assert reviewed in (outcome.reviewed_inputs, outcome.reviewed_outputs)


@pytest.mark.parametrize(
    ("answer", "reason", "review_data"),
    [
        (
            _review("Reject", Reason="Not this one."),
            "Not this one.",
            {"reason": "Not this one.", "reviewed_by": "Reviewer"},
        ),
        (_review("approve"), None, {"reviewed_by": "Reviewer"}),
        (Task(id=9000, data={}, status=2), None, {}),
    ],
    ids=["reject", "not_exactly_approve", "missing_outcome"],
)
async def test_anything_but_approve_ends_the_run_with_the_old_rejection(
    created: list[dict[str, Any]],
    tracker: _Tracker,
    answer: Task,
    reason: str | None,
    review_data: dict[str, Any],
) -> None:
    with pytest.raises(AgentRuntimeError) as raised:
        await _run(GuardrailScope.AGENT, ExecutionStage.PRE_EXECUTION, answer)

    info = raised.value.error_info
    assert info.code == AgentRuntimeError.full_code(
        AgentRuntimeErrorCode.TERMINATION_ESCALATION_REJECTED
    )
    assert info.title == "Escalation rejected"
    assert info.detail == (
        "Action was rejected after reviewing the task created by guardrail [PII], "
        f"with reason: {reason}"
    )
    assert info.category == "User"
    assert raised.value.escalation_review_data == review_data  # type: ignore[attr-defined]
    assert len(created) == 1
    event, review, outcome = tracker.calls[-1]
    assert event == "decided" and review.task_id == 1001
    assert outcome is not None
    assert not outcome.approved
    assert outcome.error is raised.value
    assert outcome.reason == reason


async def test_a_suspended_run_evaluates_once_and_creates_one_task() -> None:
    scenario = next(s for s in SCENARIOS if s.name == "escalate_tool_input_approve")

    observation = await run_scenario("middleware", scenario)

    assert observation.error is None
    assert [r["input"] for r in observation.requests] == [
        '{"name": "Ada"}',
        "Ada: 1815",
    ]
    assert len(observation.tasks) == 1
    assert [i["type"] for i in observation.interrupts] == ["WaitEscalation"]
    assert observation.nodes_under(LOOKUP) == [
        "tool_pre_execution_pii",
        "tool_pre_execution_pii_hitl_create_task",
        "tool_pre_execution_pii_hitl",
        "tool_pre_execution_pii_hitl",
        LOOKUP,
        "tool_post_execution_pii",
    ]
