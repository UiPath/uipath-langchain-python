"""The properties every random low-code guardrail job must keep, on both paths.

Each check takes a plan and returns the problems it found, as text; an empty list
means the property holds.

- P1 parity: the whole ``Observation`` of a single-process run is equal on both paths.
- P2 parity across suspends: run with a new process per step (SQLite checkpoint,
  rebuilt graph), both paths observe the same after every step, and each path
  evaluates every check and creates every task once (as in a single process).
- P3 fail closed: a review that is not an approval never lets the guarded step run;
  an approved edit lands once and only on the reviewed call; a review resumed on
  the other path ends with an error and runs nothing more.
- P4 replay: a process killed between two nodes and restarted from the checkpoint
  ends as the uninterrupted job did.
- P5 determinism: a seed observes the same run twice.
"""

import json
import random
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import fields
from pathlib import Path
from typing import Any

import pytest
from langgraph.pregel import _runner
from langgraph.types import Command
from uipath.platform.action_center.tasks import Task
from uipath.platform.common import WaitEscalation

from ..resume._jobs import GUARDED_FIELDS, Job, ProcessDied, new_job
from ._generate import TOOLS, Plan, marker, scenario
from ._harness import Observation, observation_diff, run_scenario
from .conftest import GuardrailPath

PATHS: tuple[GuardrailPath, ...] = ("legacy", "middleware")
OTHER: dict[GuardrailPath, GuardrailPath] = {
    "legacy": "middleware",
    "middleware": "legacy",
}


async def p1_parity(current: Plan) -> list[str]:
    """P1: both paths observe the same single-process run."""
    job = scenario(current)
    legacy = await run_scenario("legacy", job)
    middleware = await run_scenario("middleware", job)
    if legacy == middleware:
        return []
    return [f"P1 paths differ:\n{observation_diff(legacy, middleware)}"]


async def p5_determinism(current: Plan) -> list[str]:
    """P5: each path observes the same run twice."""
    problems = []
    for path in PATHS:
        first = await run_scenario(path, scenario(current))
        second = await run_scenario(path, scenario(current))
        if first != second:
            problems.append(f"P5 {path} differs:\n{observation_diff(first, second)}")
    return problems


def _diff(left: Observation, right: Observation, names: tuple[str, ...]) -> str:
    return "\n".join(
        f"--- {name}\nleft:  {json.dumps(getattr(left, name), default=str)}\n"
        f"right: {json.dumps(getattr(right, name), default=str)}"
        for name in names
        if getattr(left, name) != getattr(right, name)
    )


ALL_FIELDS = tuple(f.name for f in fields(Observation) if f.name != "logs")
"""What a job of the resume harness records: all but the log lines."""


@contextmanager
def _world(current: Plan, root: Path, label: str) -> Iterator[Job]:
    folder = root / label
    folder.mkdir(parents=True)
    with pytest.MonkeyPatch.context() as patch:
        yield new_job(patch, scenario(current), folder)


def resume_value(job: Job) -> Command[Any]:
    """What the runtime resumes the job's pending interrupts with."""
    world = job.scenario.world
    assert world is not None
    return Command(
        resume={key: world.review_of(value) for key, value in job.pending.items()}
    )


async def _run_job(
    job: Job, paths: list[GuardrailPath], max_steps: int = 9
) -> list[Observation]:
    """Run ``job`` step by step, step ``n`` on ``paths[n]`` (or the last path);
    return the observation after every step."""
    after: list[Observation] = []
    await job.start(paths[0])
    after.append(job.finish())
    while job.pending and len(job.steps) < max_steps and job.steps[-1].error is None:
        path = paths[min(len(job.steps), len(paths) - 1)]
        await job.resume_with(path, resume_value(job))
        after.append(job.finish())
    return after


async def p2_suspends(current: Plan) -> list[str]:
    """P2: with a new process per step, both paths observe the same after every
    step, and each matches its single-process run."""
    problems: list[str] = []
    job = scenario(current)
    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder)
        steps: dict[GuardrailPath, list[Observation]] = {}
        for path in PATHS:
            with _world(current, root, path) as resumed:
                steps[path] = await _run_job(resumed, [path])
                problems += _fail_closed(resumed, steps[path])
            once = await run_scenario(path, job)
            differs = _diff(once, steps[path][-1], (*GUARDED_FIELDS, "nodes"))
            if differs:
                problems.append(
                    f"P2 {path} rebuilt differs from one process:\n{differs}"
                )
        legacy, middleware = steps["legacy"], steps["middleware"]
        if len(legacy) != len(middleware):
            problems.append(f"P2 step counts differ: {len(legacy)} {len(middleware)}")
        for number, (left, right) in enumerate(zip(legacy, middleware, strict=False)):
            differs = _diff(left, right, ALL_FIELDS)
            if differs:
                problems.append(f"P2 paths differ after step {number + 1}:\n{differs}")
                break
    return problems


APPROVE = "Approve"


def _reviews(job: Job, step: int) -> list[tuple[Task, dict[str, Any]]]:
    """The reviews step ``step`` (from 0) resumed with, and the data of each task."""
    world = job.scenario.world
    assert world is not None
    if step == 0:
        return []
    return [
        (world.review_of(value), dict(value.action.data or {}))
        for value in job.steps[step - 1].interrupts.values()
        if isinstance(value, WaitEscalation) and isinstance(value.action, Task)
    ]


def _approves(review: Task) -> bool:
    return review.action == APPROVE and not review.is_deleted


def _carries(value: Any, text: str) -> bool:
    return text in json.dumps(value, default=str)


def _edit_problems(final: Observation, review: Task, data: dict[str, Any]) -> list[str]:
    """Where an approved edit landed, when it is not once on the reviewed call."""
    assert review.id is not None
    text = marker(review.id)
    problems: list[str] = []
    calls = [
        (m["id"], c)
        for m in final.messages
        if m["type"] == "ai"
        for c in m.get("tool_calls", [])
        if _carries(c["args"], text)
    ]
    messages = [m for m in final.messages if _carries(m, text)]
    ran: list[tuple[str, dict[str, Any]]] = []
    for entry in final.tool_calls:
        if _carries(entry, text) and (not ran or ran[-1] != entry):
            ran.append(entry)
    if len(messages) > 1 or len(calls) > 1 or len(ran) > 1:
        problems.append(
            f"P3 edit of task {review.id} landed more than once: "
            f"{len(messages)} messages, {len(calls)} calls, {len(ran)} tool runs"
        )
    component = data.get("Component")
    if component in TOOLS:
        names = {
            c["id"]: c["name"] for m in final.messages for c in m.get("tool_calls", [])
        }
        landed = [c["name"] for _, c in calls] + [name for name, _ in ran]
        landed += [
            names.get(m.get("tool_call_id"), "?")
            for m in messages
            if m["type"] == "tool"
        ]
        if any(name != component for name in landed):
            problems.append(
                f"P3 edit of task {review.id} on {component} landed on {landed}"
            )
    return problems


def _fail_closed(job: Job, after: list[Observation]) -> list[str]:
    """P3 on one job: what each step after a review let run."""
    problems: list[str] = []
    for number in range(1, len(after)):
        before, now = after[number - 1], after[number]
        for review, data in _reviews(job, number):
            if _approves(review):
                problems += _edit_problems(after[-1], review, data)
                continue
            ran = _diff(before, now, ("tool_calls", "model_inputs", "output"))
            if ran or now.error is None or now.output is not None:
                problems.append(
                    f"P3 {job.steps[number].path}: task {review.id} "
                    f"({review.action!r}, deleted={review.is_deleted}) at "
                    f"{data.get('Component')} {data.get('ExecutionStage')} let the "
                    f"job go on: error={now.error}\n{ran}"
                )
    return problems


async def p3_cross_path(current: Plan) -> list[str]:
    """P3: a job waiting on a review and resumed on the other path ends with an
    error and runs nothing more."""
    problems: list[str] = []
    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder)
        for started_on in PATHS:
            skip = random.Random(f"cross:{current.seed}").choice((0, 0, 1, 2))
            with _world(current, root, f"cross-{started_on}") as job:
                await job.start(started_on)
                while job.pending and len(job.steps) < 9:
                    waits = any(
                        isinstance(v, WaitEscalation) for v in job.pending.values()
                    )
                    if waits and skip == 0:
                        break
                    skip -= waits
                    await job.resume_with(started_on, resume_value(job))
                    if job.steps[-1].error is not None:
                        break
                if job.steps[-1].error is not None or not any(
                    isinstance(v, WaitEscalation) for v in job.pending.values()
                ):
                    continue
                before = job.finish()
                approve = {
                    key: Task(id=value.action.id, action="Approve", data={}, status=2)
                    if isinstance(value, WaitEscalation)
                    else "yes"
                    for key, value in job.pending.items()
                }
                step = await job.resume_with(OTHER[started_on], Command(resume=approve))
                after = job.finish()
                if step.error is None:
                    problems.append(
                        f"P3 {started_on} review resumed on {OTHER[started_on]} "
                        f"did not fail: {step.nodes}"
                    )
                unchanged = _diff(
                    before,
                    after,
                    ("requests", "tasks", "tool_calls", "model_inputs", "output"),
                )
                if unchanged:
                    problems.append(
                        f"P3 {started_on} review resumed on {OTHER[started_on]} "
                        f"ran more:\n{unchanged}"
                    )
    return problems


@contextmanager
def _kill_at(task_number: int, counter: list[int]) -> Iterator[None]:
    """Kill the process when the graph starts its ``task_number``-th task."""
    original = _runner.arun_with_retry  # type: ignore[attr-defined]

    async def run(*args: Any, **kwargs: Any) -> Any:
        counter[0] += 1
        if counter[0] == task_number:
            raise ProcessDied()
        return await original(*args, **kwargs)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(_runner, "arun_with_retry", run)
        yield


async def p4_replay(current: Plan) -> list[str]:
    """P4: a process killed before a random node and restarted ends as the
    uninterrupted job did."""
    problems: list[str] = []
    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder)
        for path in PATHS:
            counter = [0]
            with _world(current, root, f"whole-{path}") as job:
                with _kill_at(0, counter):
                    whole = (await _run_job(job, [path]))[-1]
            if counter[0] < 2:
                continue
            kill = random.Random(f"kill:{current.seed}:{path}").randint(2, counter[0])
            with _world(current, root, f"killed-{path}") as job:
                with _kill_at(kill, [0]):
                    killed = await _killed_run(job, path)
            differs = _diff(whole, killed, GUARDED_FIELDS)
            if differs:
                problems.append(
                    f"P4 {path} killed at task {kill} of {counter[0]} ends "
                    f"differently:\n{differs}"
                )
    return problems


async def _killed_run(job: Job, path: GuardrailPath, max_steps: int = 9) -> Observation:
    """Run ``job`` as ``_run_job`` does; a killed step is run again with the same
    input, as the runtime restarts it from the triggers it saved."""
    step = await job.start(path)
    last_input: Any = None
    while sum(not s.died for s in job.steps) < max_steps or step.died:
        if step.died:
            step = await job.resume_with(path, last_input)
            continue
        if not job.pending or step.error is not None:
            break
        last_input = resume_value(job)
        step = await job.resume_with(path, last_input)
    return job.finish()


__all__ = [
    "ALL_FIELDS",
    "PATHS",
    "p1_parity",
    "p2_suspends",
    "p3_cross_path",
    "p4_replay",
    "p5_determinism",
]
