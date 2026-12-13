"""Suspend a low-code agent job, throw its graph away and resume it from SQLite.

A resumed job is a new process: it builds the graph again from the agent
definition and reads the checkpoint from a SQLite file. These tests run every
step of a job that way, on the path the job started on and on the other one.
"""

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from langchain_core.tools import StructuredTool
from langgraph.checkpoint.serde.event_hooks import register_serde_event_listener
from langgraph.types import Command, interrupt
from uipath.platform.action_center._tasks_service import TasksService

from uipath_langchain.agent.guardrails.actions import escalate_action
from uipath_langchain.agent.react.guardrails import _escalation

from ..parity._harness import (
    LOOKUP,
    Observation,
    Scenario,
    answer,
    call,
    escalate,
    failed,
    finish,
    log,
    run_scenario,
    validator,
)
from ..parity._scenarios import BY_NAME
from ..parity.conftest import GuardrailPath
from ._jobs import GUARDED_FIELDS, Job, ProcessDied, diff, new_job

PATHS: tuple[GuardrailPath, ...] = ("legacy", "middleware")
OTHER: dict[GuardrailPath, GuardrailPath] = {
    "legacy": "middleware",
    "middleware": "legacy",
}

STAGES: dict[str, tuple[str, str, str, str]] = {
    # stage: (guarded node, scope, execution stage, what the reviewer's edit shows)
    "agent_input": ("init", "Agent", "preExecution", "Find Grace."),
    "agent_output": ("terminate", "Agent", "postExecution", "Edited by the reviewer."),
    "llm_input": ("agent", "Llm", "preExecution", "Task: Find Grace."),
    "llm_output": ("agent", "Llm", "postExecution", '"name": "Grace"'),
    "tool_input": (LOOKUP, "Tool", "preExecution", '"name": "Grace"'),
    "tool_output": (LOOKUP, "Tool", "postExecution", "Grace: 1906"),
}

CHECK_NODES = {
    "agent_input": "agent_pre_execution_pii",
    "agent_output": "agent_post_execution_pii",
    "llm_input": "llm_pre_execution_pii",
    "llm_output": "llm_post_execution_pii",
    "tool_input": "tool_pre_execution_pii",
    "tool_output": "tool_post_execution_pii",
}

CROSS_PATH_ERRORS: dict[GuardrailPath, tuple[str, str]] = {
    # the path the job resumes on: (error code, title)
    "middleware": (
        "AGENT_RUNTIME.TERMINATION_GUARDRAIL_ERROR",
        "Guardrail verdict is missing",
    ),
    "legacy": (
        "AGENT_RUNTIME.TERMINATION_ESCALATION_ERROR",
        "Escalation task not found",
    ),
}


def _suspend(args: dict[str, Any]) -> str:
    return f"confirmed: {interrupt({'confirm': args['name']})}"


SUSPENDING_TOOL_PASSED = Scenario(
    name="suspending_tool_guardrails_passed",
    guardrails=(
        validator("PII", ["Tool"], escalate(), tools=[LOOKUP]),
        validator("Watch", ["Agent", "Llm"], log()),
    ),
    answers=(answer(call(LOOKUP, {"name": "Ada"}, "c1")), finish()),
    tool_outputs={LOOKUP: (_suspend, _suspend)},
    reviews=("yes",),
)

SUSPENDING_TOOL_AFTER_REVIEW = BY_NAME["suspending_tool_behind_input_escalate"]

SUSPENDING_TOOL_AFTER_LOG = Scenario(
    name="suspending_tool_after_a_logged_violation",
    guardrails=(validator("PII", ["Tool"], log(), tools=[LOOKUP]),),
    answers=SUSPENDING_TOOL_PASSED.answers,
    verdicts={"PII": (failed("Ada"),)},
    tool_outputs={LOOKUP: (_suspend, _suspend)},
    reviews=("yes",),
)


def reviewed_requests(observation: Observation, stage: str) -> list[dict[str, Any]]:
    """The guardrail service requests that evaluated the content reviewed at ``stage``.

    The reviewed content is the first one checked at that scope and stage.
    """
    _, scope, execution_stage, _ = STAGES[stage]
    at_stage = [
        r
        for r in observation.requests
        if r["scope"] == scope and r["executionStage"] == execution_stage
    ]
    return [r for r in at_stage if at_stage and r == at_stage[0]]


def shown(observation: Observation) -> str:
    """Everything a user or the model saw, as one text."""
    return json.dumps(
        [
            observation.output,
            observation.messages,
            observation.model_inputs,
            observation.tool_calls,
        ]
    )


async def drive(job: Job, paths: list[GuardrailPath]) -> Observation:
    """Start the job on ``paths[0]``; resume it with each review on the next path."""
    await job.start(paths[0])
    for index, value in enumerate(job.scenario.reviews, start=1):
        if not job.pending:
            break
        await job.resume(paths[min(index, len(paths) - 1)], value)
    return job.finish()


@pytest.mark.parametrize("outcome", ["approve", "approve_edit", "reject_reason"])
@pytest.mark.parametrize("stage", list(STAGES))
@pytest.mark.parametrize("path", PATHS)
async def test_rebuilt_graph_applies_the_review(
    path: GuardrailPath,
    stage: str,
    outcome: str,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    scenario = BY_NAME[f"escalate_{stage}_{outcome}"]
    never_rebuilt = await run_scenario(path, scenario)
    job = new_job(monkeypatch, scenario, tmp_path)

    await job.start(path)
    assert len(job.pending) == 1
    await job.resume(path, scenario.reviews[0])
    observed = job.finish()

    assert len(reviewed_requests(observed, stage)) == 1
    assert len(observed.tasks) == 1
    marker = STAGES[stage][3]
    if outcome == "reject_reason":
        assert observed.error is not None
        assert observed.error["code"] == "AGENT_RUNTIME.TERMINATION_ESCALATION_REJECTED"
        assert observed.error["title"] == "Escalation rejected"
        assert "Not this customer." in observed.error["detail"]
        assert observed.output is None
    else:
        assert observed.error is None
        assert (marker in shown(observed)) is (outcome == "approve_edit")
    assert not diff(never_rebuilt, observed, (*GUARDED_FIELDS, "nodes"))


@pytest.mark.parametrize(
    "scenario",
    [SUSPENDING_TOOL_PASSED, SUSPENDING_TOOL_AFTER_LOG, SUSPENDING_TOOL_AFTER_REVIEW],
    ids=str,
)
@pytest.mark.parametrize("path", PATHS)
async def test_rebuilt_graph_resumes_a_suspending_tool(
    path: GuardrailPath,
    scenario: Scenario,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    never_rebuilt = await run_scenario(path, scenario)
    job = new_job(monkeypatch, scenario, tmp_path)

    observed = await drive(job, [path])

    assert observed.error is None
    assert observed.output == {"answer": "Done."}
    assert "confirmed: yes" in shown(observed)
    assert observed.interrupts[-1] == {"type": "dict", "value": {"confirm": "Ada"}}
    assert len(observed.tasks) == len(scenario.reviews) - 1
    assert not diff(never_rebuilt, observed, (*GUARDED_FIELDS, "nodes"))


@pytest.mark.parametrize(
    "scenario",
    [SUSPENDING_TOOL_PASSED, SUSPENDING_TOOL_AFTER_LOG, SUSPENDING_TOOL_AFTER_REVIEW],
    ids=str,
)
@pytest.mark.parametrize("started_on", PATHS)
async def test_suspended_tool_resumes_on_the_other_path(
    started_on: GuardrailPath,
    scenario: Scenario,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """A job waiting on a tool, not on a review, finishes on either path."""
    never_rebuilt = await run_scenario(started_on, scenario)
    job = new_job(monkeypatch, scenario, tmp_path)
    paths = [started_on] * len(scenario.reviews) + [OTHER[started_on]]

    observed = await drive(job, paths)

    assert job.steps[-1].path == OTHER[started_on]
    assert observed.error is None
    assert observed.output == {"answer": "Done."}
    assert "confirmed: yes" in shown(observed)
    assert not diff(never_rebuilt, observed, (*GUARDED_FIELDS, "nodes"))


@pytest.mark.parametrize("stage", list(STAGES))
@pytest.mark.parametrize("started_on", PATHS)
async def test_pending_review_never_continues_on_the_other_path(
    started_on: GuardrailPath,
    stage: str,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """An approval answered on the other path ends the run with an error.

    The wait node of the other path finds nothing it saved: the run stops there,
    before the guarded node, the model or a second task.
    """
    scenario = BY_NAME[f"escalate_{stage}_approve"]
    resumed_on = OTHER[started_on]
    job = new_job(monkeypatch, scenario, tmp_path)
    await job.start(started_on)
    before = job.finish()

    step = await job.resume(resumed_on, scenario.reviews[0])
    after = job.finish()

    guarded, *_ = STAGES[stage]
    code, title = CROSS_PATH_ERRORS[resumed_on]
    assert step.error is not None
    assert (step.error["code"], step.error["title"]) == (code, title)
    assert step.nodes == [guarded, f"{guarded}/{CHECK_NODES[stage]}_hitl"]
    assert after.output is None
    assert after.requests == before.requests
    assert after.tasks == before.tasks and len(after.tasks) == 1
    assert after.tool_calls == before.tool_calls
    assert after.model_inputs == before.model_inputs


@pytest.mark.parametrize("stage", ["agent_input", "llm_input", "tool_input"])
@pytest.mark.parametrize("started_on", PATHS)
async def test_cross_path_error_repeats_until_resumed_on_the_start_path(
    started_on: GuardrailPath,
    stage: str,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """The failed cross-path resume changes nothing: the start path still finishes."""
    scenario = BY_NAME[f"escalate_{stage}_approve_edit"]
    never_rebuilt = await run_scenario(started_on, scenario)
    job = new_job(monkeypatch, scenario, tmp_path)
    await job.start(started_on)
    pending = dict(job.pending)

    first = await job.resume(OTHER[started_on], scenario.reviews[0])
    again = await job.resume(OTHER[started_on], scenario.reviews[0])
    job.observation.error = None
    await job.resume_with(
        started_on, Command(resume={key: scenario.reviews[0] for key in pending})
    )
    observed = job.finish()

    assert first.error == again.error
    assert observed.error is None
    assert len(observed.tasks) == 1
    for name in ("output", "requests", "tasks", "tool_calls", "model_inputs"):
        assert getattr(observed, name) == getattr(never_rebuilt, name), name


@pytest.mark.parametrize("stage", list(STAGES))
@pytest.mark.parametrize("path", PATHS)
async def test_resuming_twice_with_the_same_answer(
    path: GuardrailPath,
    stage: str,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    scenario = BY_NAME[f"escalate_{stage}_approve_edit"]
    job = new_job(monkeypatch, scenario, tmp_path)
    await job.start(path)
    pending = dict(job.pending)
    await job.resume(path, scenario.reviews[0])
    once = job.finish()

    replay = await job.resume_with(
        path, Command(resume={key: scenario.reviews[0] for key in pending})
    )
    twice = job.finish()

    assert replay.nodes == [] and replay.error is None
    assert len(twice.tasks) == 1
    assert len(reviewed_requests(twice, stage)) == 1
    assert not diff(once, twice, GUARDED_FIELDS)


@pytest.fixture
def die_on_first_wait(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Kill the process the first time a wait node suspends."""
    calls: list[Any] = []
    originals = {module: module.interrupt for module in (_escalation, escalate_action)}

    def make(original: Any) -> Any:
        def wait(value: Any) -> Any:
            calls.append(value)
            if len(calls) == 1:
                raise ProcessDied()
            return original(value)

        return wait

    for module, original in originals.items():
        monkeypatch.setattr(module, "interrupt", make(original))
    yield


@pytest.mark.parametrize("stage", list(STAGES))
@pytest.mark.parametrize("path", PATHS)
async def test_process_died_between_create_and_wait(
    path: GuardrailPath,
    stage: str,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    die_on_first_wait: None,
) -> None:
    """The task was created and saved; the new process only waits for its review."""
    scenario = BY_NAME[f"escalate_{stage}_approve_edit"]
    job = new_job(monkeypatch, scenario, tmp_path)
    check = CHECK_NODES[stage]

    died = await job.start(path)
    restarted = await job.resume_with(path, None)
    await job.resume(path, scenario.reviews[0])
    observed = job.finish()

    assert died.died and died.nodes[-1].endswith(f"/{check}_hitl")
    assert [n.rsplit("/", 1)[-1] for n in restarted.nodes][-1] == f"{check}_hitl"
    assert not any(n.endswith("_create_task") for n in restarted.nodes)
    assert len(observed.tasks) == 1
    assert len(reviewed_requests(observed, stage)) == 1
    assert observed.error is None
    assert STAGES[stage][3] in shown(observed)


@pytest.mark.parametrize("path", PATHS)
async def test_process_died_after_the_review_was_applied(
    path: GuardrailPath, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The guarded tool dies after an approval; resuming again runs it once more."""
    scenario = BY_NAME["escalate_tool_input_approve_edit"]
    never_rebuilt = await run_scenario(path, scenario)
    job = new_job(monkeypatch, scenario, tmp_path)
    await job.start(path)
    pending = dict(job.pending)

    def die(*args: Any, **kwargs: Any) -> Any:
        raise ProcessDied()

    with monkeypatch.context() as patch:
        patch.setattr(StructuredTool, "_run", die)
        died = await job.resume(path, scenario.reviews[0])
    retried = await job.resume_with(
        path, Command(resume={key: scenario.reviews[0] for key in pending})
    )
    observed = job.finish()

    assert died.died
    assert not any(n.endswith("_hitl") for n in retried.nodes)
    assert len(observed.tasks) == 1
    assert len(reviewed_requests(observed, "tool_input")) == 1
    for name in ("output", "requests", "tasks", "tool_calls", "model_inputs"):
        assert getattr(observed, name) == getattr(never_rebuilt, name), name


@pytest.mark.xfail(
    strict=True,
    reason=(
        "The create node calls Action Center, then returns the task for the "
        "checkpoint. A process killed in between runs the node again on restart "
        "and creates a second task, on both paths."
    ),
)
@pytest.mark.parametrize("path", PATHS)
async def test_process_died_inside_the_create_node(
    path: GuardrailPath, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    scenario = BY_NAME["escalate_tool_input_approve"]
    job = new_job(monkeypatch, scenario, tmp_path)

    async def create_then_die(_self: Any, *args: Any, **kwargs: Any) -> Any:
        await job.action_center.create_async(*args, **kwargs)
        raise ProcessDied()

    with monkeypatch.context() as patch:
        patch.setattr(TasksService, "create_async", create_then_die)
        await job.start(path)
    await job.resume_with(path, None)
    await job.resume(path, scenario.reviews[0])
    observed = job.finish()

    assert observed.output == {"answer": "Done."}
    assert len(observed.tasks) == 1


async def test_middleware_checkpoint_adds_no_unregistered_type(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A resume reads no type on the middleware path that the legacy path does not.

    LangGraph warns that it will refuse unregistered types in checkpoints.
    """
    seen: dict[GuardrailPath, set[tuple[str, str]]] = {p: set() for p in PATHS}
    current: list[GuardrailPath] = []

    def listen(event: Any) -> None:
        if event.get("kind") == "msgpack_unregistered_allowed":
            seen[current[-1]].add((event["module"], event["name"]))

    unregister = register_serde_event_listener(listen)
    try:
        for path in PATHS:
            current.append(path)
            for stage in STAGES:
                scenario = BY_NAME[f"escalate_{stage}_approve"]
                job = new_job(monkeypatch, scenario, tmp_path / path / stage)
                job.database.parent.mkdir(parents=True)
                await drive(job, [path])
    finally:
        unregister()

    assert seen["legacy"]
    assert seen["middleware"] <= seen["legacy"], seen
