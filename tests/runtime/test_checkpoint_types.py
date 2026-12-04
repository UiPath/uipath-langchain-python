"""The runtime registers the types it stores in checkpoints with LangGraph."""

import json
import logging
import os
import subprocess
import sys
import textwrap
from dataclasses import dataclass
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any, TypedDict

import pytest
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.serde import jsonplus
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.graph import START, StateGraph
from pydantic import BaseModel
from uipath.platform.action_center import Task
from uipath.platform.action_center.tasks import TaskRecipient, TaskRecipientType
from uipath.platform.common import (
    CreateBatchTransform,
    CreateDeepRag,
    CreateEphemeralIndex,
    CreateEscalation,
    DocumentExtraction,
    InvokeProcess,
    InvokeSystemAgent,
    WaitIntegrationEvent,
    WaitJobRaw,
    WaitSystemAgent,
    WaitTask,
    WaitUntil,
)
from uipath.platform.context_grounding import (
    BatchTransformOutputColumn,
    CitationMode,
    ContextGroundingIndex,
    DeepRagResponse,
    DeepRagStatus,
    EphemeralIndexUsage,
)
from uipath.platform.orchestrator import Job

from uipath_langchain.runtime import checkpoint_types
from uipath_langchain.runtime.checkpoint_types import allow_checkpoint_types


def _blocking_saver() -> InMemorySaver:
    """A saver as ``LANGGRAPH_STRICT_MSGPACK=true`` makes every saver."""
    return InMemorySaver(serde=JsonPlusSerializer(allowed_msgpack_modules=None))


def _warning_saver() -> InMemorySaver:
    """A saver as LangGraph makes them by default: every type allowed, with a warning."""
    return InMemorySaver(serde=JsonPlusSerializer(allowed_msgpack_modules=True))


def _reload(saver: BaseCheckpointSaver[Any], value: Any) -> Any:
    return saver.serde.loads_typed(saver.serde.dumps_typed(value))


_JOB = Job(key="2f1c6b9e-0001", id=7)
_TASK = Task(id=3, title="Approve invoice")

_SUSPEND_VALUES: list[Any] = [
    InvokeProcess(name="Invoices", input_arguments={"month": 5}),
    WaitJobRaw(job=_JOB, process_folder_path="Finance"),
    InvokeSystemAgent(agent_name="analyst", entrypoint="main"),
    CreateEscalation(
        title="Approve invoice",
        recipient=TaskRecipient(type=TaskRecipientType.EMAIL, value="ana@example.com"),
    ),
    WaitTask(action=_TASK),
    CreateDeepRag(name="research", prompt="Why?", citation_mode=CitationMode.INLINE),
    CreateEphemeralIndex(usage=EphemeralIndexUsage.DEEP_RAG, attachments=["a-1"]),
    CreateBatchTransform(
        name="enrich",
        prompt="Classify each row",
        output_columns=[BatchTransformOutputColumn(name="kind", description="Kind")],
        destination_path="out.csv",
    ),
    DocumentExtraction(project_name="invoices", tag="live", file_path="invoice.pdf"),
    WaitIntegrationEvent(
        connector="slack",
        connection_name="team",
        operation="created",
        object_name="message",
    ),
    WaitUntil(resume_time=datetime(2030, 1, 1, tzinfo=timezone.utc)),
]

_RESUME_VALUES: list[Any] = [
    _JOB,
    _TASK,
    DeepRagResponse(
        id="d-1",
        name="research",
        created_date="2026-11-26",
        last_deep_rag_status=DeepRagStatus.SUCCESSFUL,
        content=None,
    ),
    ContextGroundingIndex(id="i-1", name="contracts"),
]

# A model is saved as its fields, where an enum stays an enum: it is rebuilt on its own.
_NESTED_ENUMS: list[Any] = [TaskRecipientType.EMAIL, CitationMode.INLINE]


def _id(value: Any) -> str:
    if isinstance(value, Enum):
        return f"{type(value).__name__}.{value.name}"
    return type(value).__name__


def test_blocking_saver_returns_an_unregistered_model_as_plain_data() -> None:
    restored = _reload(_blocking_saver(), WaitSystemAgent(job_key="2f1c6b9e-0001"))

    assert restored == {
        "job_key": "2f1c6b9e-0001",
        "process_folder_path": None,
        "process_folder_key": None,
    }


@pytest.mark.parametrize(
    "value", [*_SUSPEND_VALUES, *_RESUME_VALUES, *_NESTED_ENUMS], ids=_id
)
def test_blocking_saver_rebuilds_what_tools_suspend_on_and_resume_with(
    value: Any,
) -> None:
    saver = allow_checkpoint_types(_blocking_saver())

    restored = _reload(saver, value)

    assert type(restored) is type(value)
    assert restored == value


class _Mood(Enum):
    CALM = "calm"


class _Profile(BaseModel):
    name: str
    mood: _Mood = _Mood.CALM


@dataclass
class _Note:
    text: str


class _State(TypedDict, total=False):
    profile: _Profile | None


class _ReviewState(TypedDict, total=False):
    notes: list[_Note]


class _Tree(TypedDict, total=False):
    left: "_Tree"
    right: "_Tree"
    note: _Note


class _Undeclared(BaseModel):
    name: str


def _graph() -> StateGraph[Any, Any, Any, Any]:
    """A graph whose state declares ``_Profile`` and whose subgraph declares ``_Note``."""
    review: StateGraph[Any, Any, Any, Any] = StateGraph(_ReviewState)
    review.add_node("read", lambda state: state)
    review.add_edge(START, "read")

    graph: StateGraph[Any, Any, Any, Any] = StateGraph(_State)
    graph.add_node("review", review.compile())
    graph.add_edge(START, "review")
    return graph


@pytest.mark.parametrize(
    "value", [_Profile(name="Ana"), _Mood.CALM, _Note(text="call back")], ids=_id
)
def test_blocking_saver_rebuilds_the_types_a_graph_schema_declares(value: Any) -> None:
    saver = allow_checkpoint_types(_blocking_saver(), _graph())

    restored = _reload(saver, value)

    assert type(restored) is type(value)
    assert restored == value


def test_schema_that_refers_to_itself_is_walked_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    walked: list[type] = []
    field_annotations = checkpoint_types._field_annotations

    def record(cls: type) -> list[Any]:
        # Fail here rather than walk the schema without end.
        assert cls not in walked, f"{cls.__name__} is walked again"
        walked.append(cls)
        return field_annotations(cls)

    monkeypatch.setattr(checkpoint_types, "_field_annotations", record)

    saver = allow_checkpoint_types(_blocking_saver(), StateGraph(_Tree))

    assert _Tree in walked
    assert _reload(saver, _Note(text="call back")) == _Note(text="call back")


def test_blocking_saver_still_blocks_a_type_nothing_declares() -> None:
    saver = allow_checkpoint_types(_blocking_saver(), _graph())

    assert _reload(saver, _Undeclared(name="Ana")) == {"name": "Ana"}


def test_saver_that_allows_every_type_is_used_as_is() -> None:
    saver = _warning_saver()

    assert allow_checkpoint_types(saver, _graph()) is saver


def test_only_types_nothing_declares_still_warn(
    caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    # LangGraph warns once per type per process: forget what earlier tests triggered.
    monkeypatch.setattr(jsonplus, "_warned_unregistered_types", set())
    saver = allow_checkpoint_types(_warning_saver(), _graph())
    values = [_JOB, _Profile(name="Ana"), _Undeclared(name="Ana")]

    with caplog.at_level(logging.WARNING, logger=jsonplus.__name__):
        restored = [_reload(saver, value) for value in values]

    assert restored == values
    warned = [r.args for r in caplog.records if r.name == jsonplus.__name__]
    assert warned == [(__name__, "_Undeclared", __name__, "_Undeclared")]


_AGENT = """
    from datetime import datetime, timezone
    from typing import TypedDict

    from langgraph.graph import END, START, StateGraph
    from langgraph.types import interrupt
    from pydantic import BaseModel
    from uipath.platform.common import WaitUntil


    class Order(BaseModel):
        reference: str


    class State(TypedDict, total=False):
        order: Order
        result: str


    def receive(state: State) -> State:
        return {"order": Order(reference="PO-1")}


    def wait(state: State) -> State:
        interrupt(WaitUntil(resume_time=datetime(2030, 1, 1, tzinfo=timezone.utc)))
        return {"result": f"{state['order'].reference} shipped"}


    builder = StateGraph(State)
    builder.add_node("receive", receive)
    builder.add_node("wait", wait)
    builder.add_edge(START, "receive")
    builder.add_edge("receive", "wait")
    builder.add_edge("wait", END)
    graph = builder.compile()
"""

_RUN = """
    import asyncio
    import json
    import sys

    from uipath.runtime import UiPathExecuteOptions, UiPathRuntimeContext

    from uipath_langchain.runtime import UiPathLangGraphRuntimeFactory


    async def main(resume: bool) -> None:
        context = UiPathRuntimeContext.with_defaults(entrypoint="agent", resume=resume)
        factory = UiPathLangGraphRuntimeFactory(context)
        runtime = await factory.new_runtime("agent", "run-1")
        try:
            result = await runtime.execute(
                input={"fired": True} if resume else None,
                options=UiPathExecuteOptions(resume=resume),
            )
        finally:
            await runtime.dispose()
            await factory.dispose()
        print(
            json.dumps(
                {
                    "status": result.status.value,
                    "triggers": [t.trigger_type.value for t in result.triggers or []],
                    "result": None if not resume else result.output["result"],
                }
            )
        )


    asyncio.run(main(resume=sys.argv[1] == "resume"))
"""


@pytest.mark.parametrize("strict_msgpack", ["false", "true"])
def test_run_suspends_in_one_process_and_resumes_in_another(
    tmp_path: Path, strict_msgpack: str
) -> None:
    (tmp_path / "langgraph.json").write_text(
        json.dumps({"dependencies": ["."], "graphs": {"agent": "./agent.py:graph"}})
    )
    (tmp_path / "agent.py").write_text(textwrap.dedent(_AGENT), encoding="utf-8")
    (tmp_path / "run.py").write_text(textwrap.dedent(_RUN), encoding="utf-8")

    def run(step: str) -> dict[str, Any]:
        proc = subprocess.run(
            [sys.executable, "run.py", step],
            cwd=tmp_path,
            capture_output=True,
            text=True,
            timeout=120,
            env={
                **os.environ,
                "LANGGRAPH_STRICT_MSGPACK": strict_msgpack,
                "PYTHONWARNINGS": "ignore",
            },
        )
        assert proc.returncode == 0, f"{step} failed:\n{proc.stderr[-2000:]}"
        assert "unregistered type" not in proc.stderr
        assert "Blocked deserialization" not in proc.stderr
        return json.loads(proc.stdout.splitlines()[-1])

    assert run("suspend") == {
        "status": "suspended",
        "triggers": ["Timer"],
        "result": None,
    }
    assert run("resume") == {
        "status": "successful",
        "triggers": [],
        "result": "PO-1 shipped",
    }
