import asyncio
import json
import tempfile
import threading
import uuid
from pathlib import Path
from typing import Any

import pytest
from uipath.runtime import UiPathRuntimeContext

from uipath_langchain.runtime.factory import UiPathLangGraphRuntimeFactory

GRAPH_MODULE = """
from typing import TypedDict

from langgraph.graph import END, START, StateGraph

from uipath_langchain.agent.advanced import UiPathWorkspaceBackend

backend = UiPathWorkspaceBackend()


class State(TypedDict, total=False):
    cwd: str


def write(state: State) -> State:
    backend.write("/draft.md", "draft")
    return {"cwd": str(backend.cwd)}


builder = StateGraph(State)
builder.add_node("write", write)
builder.add_edge(START, "write")
builder.add_edge("write", END)
graph = builder
"""

CANCELLED_EXIT = """

import asyncio


class _StoppedOnExit:
    async def __aenter__(self):
        return builder

    async def __aexit__(self, *exc_info):
        raise asyncio.CancelledError()


graph = _StoppedOnExit()
"""


@pytest.fixture
def graph_source() -> str:
    return GRAPH_MODULE


@pytest.fixture
def project(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, graph_source: str) -> Path:
    temp = tmp_path / "temp"
    temp.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(temp))
    module = f"graph_{uuid.uuid4().hex}"
    (tmp_path / f"{module}.py").write_text(graph_source)
    (tmp_path / "langgraph.json").write_text(
        json.dumps({"graphs": {"agent": f"./{module}.py:graph"}})
    )
    monkeypatch.chdir(tmp_path)
    return tmp_path


def _factory(project: Path) -> UiPathLangGraphRuntimeFactory:
    return UiPathLangGraphRuntimeFactory(
        UiPathRuntimeContext(
            runtime_dir=str(project / "__uipath"),
            state_file="state.db",
            keep_state_file=True,
        )
    )


async def _run(factory: UiPathLangGraphRuntimeFactory, thread_id: str) -> Path:
    runtime = await factory.new_runtime("agent", runtime_id=thread_id)
    try:
        result = await runtime.execute({})
    finally:
        await runtime.dispose()
    output: Any = result.output
    return Path(output["cwd"])


def _wait_for_cleanup() -> None:
    for thread in threading.enumerate():
        if thread.name == "uipath-workspace-cleanup":
            thread.join(5)


async def test_disposing_the_factory_deletes_its_fallback_folders(
    project: Path,
) -> None:
    factory = _factory(project)
    folder = await _run(factory, "thread-1")
    assert (folder / "draft.md").read_text() == "draft"

    await factory.dispose()
    _wait_for_cleanup()

    assert not folder.exists()


async def test_a_new_runtime_from_the_same_factory_keeps_the_folder(
    project: Path,
) -> None:
    factory = _factory(project)
    try:
        first = await _run(factory, "thread-1")
        second = await _run(factory, "thread-1")
    finally:
        await factory.dispose()

    assert second == first


async def test_a_later_factory_gets_a_new_folder_for_the_same_thread(
    project: Path,
) -> None:
    first_factory = _factory(project)
    first = await _run(first_factory, "thread-1")
    await first_factory.dispose()
    _wait_for_cleanup()

    second_factory = _factory(project)
    try:
        second = await _run(second_factory, "thread-1")
        assert second != first
        assert (second / "draft.md").read_text() == "draft"
    finally:
        await second_factory.dispose()


@pytest.mark.parametrize(
    "graph_source", [GRAPH_MODULE + CANCELLED_EXIT], ids=["cancelled-exit"]
)
async def test_a_cancelled_graph_exit_still_deletes_the_fallback_folders(
    project: Path,
) -> None:
    factory = _factory(project)
    folder = await _run(factory, "thread-1")

    with pytest.raises(asyncio.CancelledError):
        await factory.dispose()
    _wait_for_cleanup()

    assert not folder.exists()
