"""Suspend and resume a low-code agent job the way the UiPath runtime does.

Every step of a job runs in a fresh "process": the tools, the model and the
graph are built again from the same definitions, and the checkpoint is read
from a SQLite file with ``AsyncSqliteSaver``. Only the outside world lives across
processes: the guardrail service, Action Center, the tool and model calls made.
"""

import copy
import json
import shutil
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.types import Command

from uipath_langchain.agent.react.agent import create_agent
from uipath_langchain.agent.react.jsonschema_pydantic_converter import create_model

from ..parity._harness import (
    _GUARDRAIL,
    _INPUT_SCHEMA,
    ENVIRONMENT,
    UNSET_ENVIRONMENT,
    Observation,
    Scenario,
    _ActionCenter,
    _error_view,
    _interrupt_view,
    _node_path,
    _normalise_ids,
    _output,
    _prompt,
    _scripted_model,
    _Service,
    _tools,
    fake_world,
    message_view,
)
from ..parity.conftest import guardrails_for

GUARDED_FIELDS = (
    "requests",
    "tasks",
    "interrupts",
    "output",
    "error",
    "messages",
    "model_inputs",
    "tool_calls",
)
"""The observation fields a resumed job must share with a job never rebuilt."""


class ProcessDied(BaseException):
    """The process running a step was killed."""


@dataclass
class Step:
    """What one process of a job did.

    Attributes:
        nodes: The graph nodes it ran, subgraph nodes as ``parent/child``.
        interrupts: The interrupts it left pending, by id.
        error: The job error, when the step failed.
        died: Whether the process was killed during the step.
    """

    nodes: list[str] = field(default_factory=list)
    interrupts: dict[str, Any] = field(default_factory=dict)
    error: dict[str, Any] | None = None
    died: bool = False


@dataclass
class Job:
    """One agent job whose steps each run in a new process.

    Attributes:
        scenario: The agent and what the outside world answers.
        database: The SQLite checkpoint file.
        service: The guardrail service, shared by every process.
        action_center: Action Center, shared by every process.
        observation: Everything the job showed, across processes.
        steps: Each process's own account.
    """

    scenario: Scenario
    database: Path
    service: _Service
    action_center: _ActionCenter = field(default_factory=_ActionCenter)
    observation: Observation = field(default_factory=Observation)
    steps: list[Step] = field(default_factory=list)

    @property
    def thread(self) -> Any:
        """The runnable config of the job's thread."""
        return {"configurable": {"thread_id": f"job-{self.scenario.name}"}}

    @property
    def pending(self) -> dict[str, Any]:
        """The interrupts the last process left, by id."""
        return self.steps[-1].interrupts if self.steps else {}

    @property
    def model_calls(self) -> int:
        """How often the model was called."""
        return len(self.observation.model_inputs)

    @property
    def tools_run(self) -> list[str]:
        """The tools that ran, in order."""
        return [name for name, _ in self.observation.tool_calls]

    async def start(self) -> Step:
        """Run the job from its input until it suspends or ends."""
        return await self._process(dict(self.scenario.agent_input))

    async def resume(self, value: Any) -> Step:
        """Resume every pending interrupt with ``value``, as the runtime does."""
        assert self.pending, "the job is not suspended"
        return await self._process(Command(resume={key: value for key in self.pending}))

    async def resume_with(self, step: Any) -> Step:
        """Run the job with ``step`` as the graph input."""
        return await self._process(step)

    def finish(self) -> Observation:
        """The job's observation, with ids normalised like a never-rebuilt run."""
        observation = copy.deepcopy(self.observation)
        observation.requests = copy.deepcopy(self.service.requests)
        observation.tasks = copy.deepcopy(self.action_center.tasks)
        observation.nodes = [node for step in self.steps for node in step.nodes]
        _normalise_ids(observation)
        return observation

    def _graph(self) -> Any:
        used = Counter(name for name, _ in self.observation.tool_calls)
        outputs = {
            name: tuple(queue[used[name] :])
            for name, queue in self.scenario.tool_outputs.items()
        }
        tools = self.scenario.agent_tools(_tools(outputs, self.observation.tool_calls))
        definitions = [
            _GUARDRAIL.validate_python(copy.deepcopy(g))
            for g in self.scenario.guardrails
        ]
        remaining = self.scenario.answers[self.model_calls :]
        return create_agent(
            _scripted_model(remaining, self.observation.model_inputs),
            tools,
            _prompt(self.scenario),
            input_schema=create_model(_INPUT_SCHEMA),
            output_schema=create_model(dict(self.scenario.agent_output_schema)),
            guardrails=guardrails_for(
                definitions, tools, for_evals=self.scenario.for_evals
            ),
        )

    async def _process(self, step_input: Any) -> Step:
        step = Step()
        self.steps.append(step)
        async with AsyncSqliteSaver.from_conn_string(str(self.database)) as saver:
            try:
                graph = self._graph().compile(checkpointer=saver)
            except Exception as exc:
                step.error = _error_view(exc)
                self.observation.error = step.error
                return step
            try:
                async for namespace, _mode, chunk in graph.astream(
                    step_input, self.thread, stream_mode=["tasks"], subgraphs=True
                ):
                    if "input" in chunk:
                        step.nodes.append(_node_path(namespace, chunk["name"]))
            except ProcessDied:
                step.died = True
                return step
            except Exception as exc:
                step.error = _error_view(exc)
                self.observation.error = step.error
            snapshot = await graph.aget_state(self.thread)
            step.interrupts = {i.id: i.value for i in snapshot.interrupts}
            if step.error is None:
                self.observation.interrupts.extend(
                    _interrupt_view(value) for value in step.interrupts.values()
                )
                if not step.interrupts:
                    self.observation.output = _output(
                        snapshot.values, self.scenario.agent_output_schema
                    )
            self.observation.messages = [
                message_view(m) for m in snapshot.values.get("messages", [])
            ]
        return step


def new_job(monkeypatch: pytest.MonkeyPatch, scenario: Scenario, tmp_path: Path) -> Job:
    """A job of ``scenario`` checkpointing to a SQLite file under ``tmp_path``.

    Fakes the job's environment, the guardrail service and Action Center.
    """
    for key, value in ENVIRONMENT.items():
        monkeypatch.setenv(key, value)
    for key in UNSET_ENVIRONMENT:
        monkeypatch.delenv(key, raising=False)
    service = _Service(
        verdicts={name: list(queue) for name, queue in scenario.verdicts.items()}
    )
    job = Job(scenario=scenario, database=tmp_path / "state.db", service=service)
    fake_world(monkeypatch, scenario, service, job.action_center)
    return job


LEGACY_JOBS = Path(__file__).parent / "legacy_jobs"


def legacy_job(
    monkeypatch: pytest.MonkeyPatch, scenario: Scenario, tmp_path: Path
) -> tuple[Job, dict[str, Any]]:
    """A job of ``scenario`` suspended on the legacy path, before its removal.

    ``legacy_jobs/<scenario>`` holds the job's SQLite checkpoint and, as JSON,
    what the outside world saw until it suspended: they were saved from a job run
    on the legacy guard subgraphs. Also returns the observation of the same
    scenario run on the legacy path without suspending the process.
    """
    folder = LEGACY_JOBS / scenario.name
    saved = json.loads((folder / "job.json").read_text())
    job = new_job(monkeypatch, scenario, tmp_path)
    shutil.copyfile(folder / "state.sqlite", job.database)
    for request in saved["requests"]:
        queue = job.service.verdicts.get(request["guardrailName"])
        if queue:
            queue.pop(0)
    job.service.requests = saved["requests"]
    job.action_center.tasks = saved["tasks"]
    job.observation = Observation(**saved["observation"])
    job.steps = [
        Step(
            nodes=step["nodes"],
            interrupts=dict.fromkeys(step["interrupts"]),
            error=step["error"],
        )
        for step in saved["steps"]
    ]
    return job, saved["never_rebuilt"]


def diff(left: Observation, right: Observation, names: tuple[str, ...]) -> str:
    """The fields in ``names`` where two observations differ."""
    return "\n".join(
        f"--- {name}\nleft:  {getattr(left, name)!r}\nright: {getattr(right, name)!r}"
        for name in names
        if getattr(left, name) != getattr(right, name)
    )
