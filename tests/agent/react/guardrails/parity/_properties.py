"""The properties every random low-code guardrail job must keep.

Each check takes a plan and returns the problems it found, as text; an empty list
means the property holds.

- P1 parity: the whole ``Observation`` of a single-process run is the one the
  removed legacy path observed, for the seeds of ``goldens/random_p1*.json``.
- P2 suspends: run with a new process per step (SQLite checkpoint, rebuilt graph),
  the job observes after every step what the legacy path observed (seeds of
  ``goldens/random_p2.json``) and ends as its single-process run.
- P3 fail closed: a review that is not an approval never lets the guarded step run;
  an approved edit lands once and only on the reviewed call. Checked on every
  reviewed step of P2. A review resumed after the removal on a job the legacy
  path suspended is ``resume/test_resume.py``'s legacy-checkpoint tests.
- P4 replay: a process killed between two nodes and restarted from the checkpoint
  ends as the uninterrupted job did.
- P5 determinism: a seed observes the same run twice.

The goldens were recorded on the legacy path at the last feature head that had
it, as JSON (``golden_view``); a plan the goldens do not hold (another seed, or
a shrunk plan) is checked without them.
"""

import json
import random
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict, fields
from functools import cache
from pathlib import Path
from typing import Any

import pytest
from langgraph.pregel import _runner
from langgraph.types import Command
from uipath.platform.action_center.tasks import Task
from uipath.platform.common import WaitEscalation

from ..resume._jobs import GUARDED_FIELDS, Job, ProcessDied, new_job
from ._generate import TOOLS, Plan, marker, plan, scenario
from ._harness import (
    Observation,
    golden_diff,
    golden_view,
    observation_diff,
    run_scenario,
)
from .conftest import GOLDENS


@cache
def _goldens(name: str) -> dict[str, Any]:
    return json.loads((GOLDENS / f"{name}.json").read_text())


def legacy_golden(name: str, current: Plan) -> Any:
    """What the legacy path observed for ``current``; ``None`` when not recorded.

    Only the plan a seed draws was recorded, not a shrunk one.
    """
    if current != plan(current.seed, current.heavy):
        return None
    return _goldens(name).get(str(current.seed))


async def p1_parity(current: Plan) -> list[str]:
    """P1: a single-process run observes what the legacy path observed."""
    expected = legacy_golden(
        "random_p1_heavy" if current.heavy else "random_p1", current
    )
    if expected is None:
        return []
    observed = golden_view(await run_scenario(scenario(current)))
    if observed == expected:
        return []
    return [f"P1 differs from the legacy path:\n{golden_diff(expected, observed)}"]


async def p5_determinism(current: Plan) -> list[str]:
    """P5: a seed observes the same run twice."""
    first = await run_scenario(scenario(current))
    second = await run_scenario(scenario(current))
    if first != second:
        return [f"P5 differs:\n{observation_diff(first, second)}"]
    return []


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


async def _run_job(job: Job, max_steps: int = 9) -> list[Observation]:
    """Run ``job`` step by step; return the observation after every step."""
    after: list[Observation] = []
    await job.start()
    after.append(job.finish())
    while job.pending and len(job.steps) < max_steps and job.steps[-1].error is None:
        await job.resume_with(resume_value(job))
        after.append(job.finish())
    return after


def _step_view(observation: Observation) -> dict[str, Any]:
    data = json.loads(json.dumps(asdict(observation), default=str))
    return {name: data[name] for name in ALL_FIELDS}


async def p2_suspends(current: Plan) -> list[str]:
    """P2: with a new process per step, the job observes after every step what the
    legacy path observed, and ends as its single-process run; P3 on every step."""
    problems: list[str] = []
    job = scenario(current)
    with tempfile.TemporaryDirectory() as folder:
        with _world(current, Path(folder), "job") as resumed:
            steps = await _run_job(resumed)
            problems += _fail_closed(resumed, steps)
        once = await run_scenario(job)
        differs = _diff(once, steps[-1], (*GUARDED_FIELDS, "nodes"))
        if differs:
            problems.append(f"P2 rebuilt differs from one process:\n{differs}")
        expected = legacy_golden("random_p2", current)
        if expected is not None:
            if len(expected) != len(steps):
                problems.append(
                    f"P2 step counts differ: legacy {len(expected)}, now {len(steps)}"
                )
            for number, (left, now) in enumerate(zip(expected, steps, strict=False)):
                right = _step_view(now)
                if left != right:
                    problems.append(
                        f"P2 differs from the legacy path after step {number + 1}:"
                        f"\n{golden_diff(left, right)}"
                    )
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
                    f"P3 task {review.id} "
                    f"({review.action!r}, deleted={review.is_deleted}) at "
                    f"{data.get('Component')} {data.get('ExecutionStage')} let the "
                    f"job go on: error={now.error}\n{ran}"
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
    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder)
        counter = [0]
        with _world(current, root, "whole") as job:
            with _kill_at(0, counter):
                whole = (await _run_job(job))[-1]
        if counter[0] < 2:
            return []
        kill = random.Random(f"kill:{current.seed}:middleware").randint(2, counter[0])
        with _world(current, root, "killed") as job:
            with _kill_at(kill, [0]):
                killed = await _killed_run(job)
    differs = _diff(whole, killed, GUARDED_FIELDS)
    if differs:
        return [
            f"P4 killed at task {kill} of {counter[0]} ends differently:\n{differs}"
        ]
    return []


async def _killed_run(job: Job, max_steps: int = 9) -> Observation:
    """Run ``job`` as ``_run_job`` does; a killed step is run again with the same
    input, as the runtime restarts it from the triggers it saved."""
    step = await job.start()
    last_input: Any = None
    while sum(not s.died for s in job.steps) < max_steps or step.died:
        if step.died:
            step = await job.resume_with(last_input)
            continue
        if not job.pending or step.error is not None:
            break
        last_input = resume_value(job)
        step = await job.resume_with(last_input)
    return job.finish()


__all__ = [
    "ALL_FIELDS",
    "p1_parity",
    "p2_suspends",
    "p4_replay",
    "p5_determinism",
]
