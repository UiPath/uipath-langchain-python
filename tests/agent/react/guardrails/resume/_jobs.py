"""Suspend and resume a low-code agent job the way the UiPath runtime does.

Every step of a job runs in a fresh "process": the tools, the model and the
graph are built again from the same definitions, and the checkpoint is read
from a SQLite file with ``AsyncSqliteSaver``. Only the outside world lives across
processes: the guardrail service, Action Center, the tool and model calls made.
"""

import copy
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.types import Command
from uipath.platform.action_center._tasks_service import TasksService
from uipath.platform.guardrails import GuardrailsService

from uipath_langchain.agent.react.agent import create_agent
from uipath_langchain.agent.react.jsonschema_pydantic_converter import create_model

from ..parity._harness import (
    _GUARDRAIL,
    _INPUT_SCHEMA,
    _OUTPUT_SCHEMA,
    ENVIRONMENT,
    UNSET_ENVIRONMENT,
    Observation,
    Scenario,
    _ActionCenter,
    _bound,
    _bound_async,
    _error_view,
    _interrupt_view,
    _node_path,
    _normalise_ids,
    _output,
    _prompt,
    _scripted_model,
    _Service,
    _tools,
    message_view,
)
from ..parity.conftest import GuardrailPath, guardrails_for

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
        path: The guardrail path its graph was built on.
        nodes: The graph nodes it ran, subgraph nodes as ``parent/child``.
        interrupts: The interrupts it left pending, by id.
        error: The job error, when the step failed.
        died: Whether the process was killed during the step.
    """

    path: GuardrailPath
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

    async def start(self, path: GuardrailPath) -> Step:
        """Run the job from its input until it suspends or ends."""
        return await self._process(path, dict(self.scenario.agent_input))

    async def resume(self, path: GuardrailPath, value: Any) -> Step:
        """Resume every pending interrupt with ``value``, as the runtime does."""
        assert self.pending, "the job is not suspended"
        return await self._process(
            path, Command(resume={key: value for key in self.pending})
        )

    async def resume_with(self, path: GuardrailPath, step: Any) -> Step:
        """Run the job with ``step`` as the graph input."""
        return await self._process(path, step)

    def finish(self) -> Observation:
        """The job's observation, with ids normalised like a never-rebuilt run."""
        observation = copy.deepcopy(self.observation)
        observation.requests = copy.deepcopy(self.service.requests)
        observation.tasks = copy.deepcopy(self.action_center.tasks)
        observation.nodes = [node for step in self.steps for node in step.nodes]
        _normalise_ids(observation)
        return observation

    def _graph(self, path: GuardrailPath) -> Any:
        used = Counter(name for name, _ in self.observation.tool_calls)
        outputs = {
            name: tuple(queue[used[name] :])
            for name, queue in self.scenario.tool_outputs.items()
        }
        tools = _tools(outputs, self.observation.tool_calls)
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
            output_schema=create_model(_OUTPUT_SCHEMA),
            guardrails=guardrails_for(
                path, definitions, tools, for_evals=self.scenario.for_evals
            ),
        )

    async def _process(self, path: GuardrailPath, step_input: Any) -> Step:
        step = Step(path=path)
        self.steps.append(step)
        async with AsyncSqliteSaver.from_conn_string(str(self.database)) as saver:
            graph = self._graph(path).compile(checkpointer=saver)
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
                    self.observation.output = _output(snapshot.values)
            self.observation.messages = [
                message_view(m) for m in snapshot.values.get("messages", [])
            ]
        return step


def install_world(monkeypatch: pytest.MonkeyPatch, scenario: Scenario) -> _Service:
    """Fake the job's environment and the guardrail service; return the service."""
    for key, value in ENVIRONMENT.items():
        monkeypatch.setenv(key, value)
    for key in UNSET_ENVIRONMENT:
        monkeypatch.delenv(key, raising=False)
    service = _Service(
        verdicts={name: list(queue) for name, queue in scenario.verdicts.items()}
    )
    monkeypatch.setattr(GuardrailsService, "evaluate_guardrail", _bound(service))
    return service


def new_job(monkeypatch: pytest.MonkeyPatch, scenario: Scenario, tmp_path: Path) -> Job:
    """A job of ``scenario`` checkpointing to a SQLite file under ``tmp_path``."""
    service = install_world(monkeypatch, scenario)
    job = Job(scenario=scenario, database=tmp_path / "state.db", service=service)
    monkeypatch.setattr(TasksService, "create_async", _bound_async(job.action_center))
    return job


def diff(left: Observation, right: Observation, names: tuple[str, ...]) -> str:
    """The fields in ``names`` where two observations differ."""
    return "\n".join(
        f"--- {name}\nleft:  {getattr(left, name)!r}\nright: {getattr(right, name)!r}"
        for name in names
        if getattr(left, name) != getattr(right, name)
    )
