import gc
import logging
import subprocess
import sys
import tempfile
import threading
import uuid
import weakref
from pathlib import Path
from types import SimpleNamespace
from typing import Any, AsyncGenerator, Awaitable, Callable, TypedDict

import pytest
from deepagents import create_deep_agent
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage
from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt
from uipath.runtime import (
    HydrationRuntime,
    UiPathExecuteOptions,
    UiPathRuntimeResult,
    UiPathRuntimeSchema,
    UiPathRuntimeStatus,
    UiPathStreamOptions,
    Workspace,
    WorkspaceHydrator,
    WorkspaceRegistryStore,
    get_workspace_path,
)
from uipath.runtime.events import UiPathRuntimeEvent

from uipath_langchain._utils import _fallback_workspace
from uipath_langchain.agent.advanced import UiPathWorkspaceBackend
from uipath_langchain.runtime import UiPathLangGraphRuntime


class MemoryStorage:
    def __init__(self) -> None:
        self.values: dict[tuple[str, str, str], Any] = {}

    async def set_value(
        self, runtime_id: str, namespace: str, key: str, value: Any
    ) -> None:
        self.values[(runtime_id, namespace, key)] = value

    async def get_value(self, runtime_id: str, namespace: str, key: str) -> Any:
        return self.values.get((runtime_id, namespace, key))


class NoAttachments:
    async def upload_async(self, **kwargs: Any) -> Any:
        raise AssertionError("a successful run must not upload")

    async def download_async(self, **kwargs: Any) -> str:
        raise AssertionError("an empty registry must not download")


class StoredAttachments:
    def __init__(self) -> None:
        self.blobs: dict[uuid.UUID, bytes] = {}

    async def upload_async(self, *, source_path: str, **kwargs: Any) -> uuid.UUID:
        key = uuid.uuid4()
        self.blobs[key] = Path(source_path).read_bytes()
        return key

    async def download_async(
        self, *, key: uuid.UUID, destination_path: str, **kwargs: Any
    ) -> str:
        Path(destination_path).write_bytes(self.blobs[key])
        return destination_path


class StepRuntime:
    """Runs one step inside the managed run, like a deepagents file tool would."""

    def __init__(
        self,
        step: Callable[[], Awaitable[Any]],
        status: UiPathRuntimeStatus = UiPathRuntimeStatus.SUCCESSFUL,
    ) -> None:
        self.step = step
        self.status = status

    async def execute(
        self,
        input: dict[str, Any] | None = None,
        options: UiPathExecuteOptions | None = None,
    ) -> UiPathRuntimeResult:
        return UiPathRuntimeResult(
            status=self.status, output={"value": await self.step()}
        )

    async def stream(
        self,
        input: dict[str, Any] | None = None,
        options: UiPathStreamOptions | None = None,
    ) -> AsyncGenerator[UiPathRuntimeEvent, None]:
        yield await self.execute(input, options)

    async def get_schema(self) -> UiPathRuntimeSchema:
        raise NotImplementedError

    async def dispose(self) -> None:
        pass


async def _run_managed(
    workspace: Workspace,
    step: Callable[[], Awaitable[Any]],
    *,
    status: UiPathRuntimeStatus = UiPathRuntimeStatus.SUCCESSFUL,
    attachments: Any = None,
    storage: MemoryStorage | None = None,
) -> Any:
    runtime = HydrationRuntime(
        StepRuntime(step, status),
        workspace=workspace,
        hydrator=WorkspaceHydrator(
            workspace_path=workspace.path,
            attachments=attachments or NoAttachments(),
        ),
        registry_store=WorkspaceRegistryStore(storage or MemoryStorage(), "runtime-1"),
    )
    result = await runtime.execute()
    assert isinstance(result.output, dict)
    return result.output["value"]


@pytest.fixture
def workspace(tmp_path: Path) -> Workspace:
    return Workspace.create(tmp_path / "managed")


async def test_files_land_in_the_runs_managed_workspace(
    workspace: Workspace,
) -> None:
    backend = UiPathWorkspaceBackend()

    async def write() -> str | None:
        return backend.write("/notes/plan.md", "step 1").error

    assert await _run_managed(workspace, write) is None
    assert (workspace.path / "notes" / "plan.md").read_text() == "step 1"


async def test_async_file_tools_see_the_managed_workspace(
    workspace: Workspace,
) -> None:
    backend = UiPathWorkspaceBackend()

    async def awrite() -> str | None:
        return (await backend.awrite("/plan.md", "from a thread")).error

    assert await _run_managed(workspace, awrite) is None
    assert (workspace.path / "plan.md").read_text() == "from a thread"


async def test_one_backend_follows_each_runs_workspace(tmp_path: Path) -> None:
    backend = UiPathWorkspaceBackend()
    first = Workspace.create(tmp_path / "first")
    second = Workspace.create(tmp_path / "second")

    async def write_first() -> None:
        backend.write("/first.md", "first run")

    async def use_second() -> dict[str, Any]:
        backend.write("/second.md", "second run")
        read = backend.read("/second.md")
        return {
            "read": read.file_data["content"] if read.file_data else None,
            "ls": [e["path"] for e in backend.ls("/").entries or []],
            "glob": [m["path"] for m in backend.glob("*.md", "/").matches or []],
            "grep": [m["path"] for m in backend.grep("run", "/").matches or []],
        }

    await _run_managed(first, write_first)
    seen = await _run_managed(second, use_second)

    assert (first.path / "first.md").read_text() == "first run"
    assert seen == {
        "read": "second run",
        "ls": ["/second.md"],
        "glob": ["/second.md"],
        "grep": ["/second.md"],
    }


async def test_files_written_before_a_suspend_are_readable_after_resume(
    tmp_path: Path,
) -> None:
    backend = UiPathWorkspaceBackend()
    attachments, storage = StoredAttachments(), MemoryStorage()

    async def write() -> None:
        backend.write("/plan.md", "step 1")

    async def read() -> str | None:
        result = backend.read("/plan.md")
        return result.file_data["content"] if result.file_data else None

    await _run_managed(
        Workspace.create(tmp_path / "before"),
        write,
        status=UiPathRuntimeStatus.SUSPENDED,
        attachments=attachments,
        storage=storage,
    )
    restored = await _run_managed(
        Workspace.create(tmp_path / "after"),
        read,
        attachments=attachments,
        storage=storage,
    )

    assert restored == "step 1"


async def test_paths_cannot_leave_the_managed_workspace(
    workspace: Workspace,
) -> None:
    backend = UiPathWorkspaceBackend()

    async def escape() -> None:
        backend.write("/../escaped.md", "outside")

    with pytest.raises(ValueError, match="Path traversal not allowed"):
        await _run_managed(workspace, escape)
    assert not (workspace.path.parent / "escaped.md").exists()


@pytest.fixture
def temp_folders(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    folder = tmp_path / "temp"
    folder.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(folder))
    monkeypatch.setattr(_fallback_workspace, "_sweep", _fallback_workspace._ExitSweep())
    return folder


class _Recorded(TypedDict, total=False):
    cwd: str


def _recording_graph(backend: UiPathWorkspaceBackend) -> Any:
    def write(state: _Recorded) -> _Recorded:
        backend.write("/notes.md", "draft")
        return {"cwd": str(backend.cwd)}

    graph = StateGraph(_Recorded)
    graph.add_node("write", write)
    graph.add_edge(START, "write")
    graph.add_edge("write", END)
    return graph.compile()


async def _unmanaged_run(graph: Any, runtime_id: str) -> tuple[Any, Path]:
    runtime = UiPathLangGraphRuntime(graph=graph, runtime_id=runtime_id)
    result = await runtime.execute({})
    assert isinstance(result.output, dict)
    return runtime, Path(result.output["cwd"])


async def test_each_unmanaged_run_gets_its_own_temp_folder(
    temp_folders: Path,
) -> None:
    graph = _recording_graph(UiPathWorkspaceBackend())

    _, first = await _unmanaged_run(graph, "run-a")
    _, second = await _unmanaged_run(graph, "run-b")

    assert first != second
    assert first.is_relative_to(temp_folders.resolve())
    assert (first / "notes.md").read_text() == "draft"
    assert (second / "notes.md").read_text() == "draft"


async def test_a_new_runtime_for_the_same_thread_finds_its_files(
    temp_folders: Path,
) -> None:
    graph = _recording_graph(UiPathWorkspaceBackend())
    first_runtime, first = await _unmanaged_run(graph, "run-a")
    (first / "draft.md").write_text("kept")
    await first_runtime.dispose()

    second_runtime, second = await _unmanaged_run(graph, "run-a")
    await second_runtime.dispose()

    assert second == first
    assert (second / "draft.md").read_text() == "kept"


def _scoped(graph: Any, scope: _fallback_workspace.FallbackScope) -> Any:
    return graph.with_config(
        {"configurable": {_fallback_workspace.FALLBACK_SCOPE_KEY: scope}}
    )


async def test_a_backend_reused_after_its_scope_is_released_gets_a_new_folder(
    temp_folders: Path,
) -> None:
    graph = _recording_graph(UiPathWorkspaceBackend())
    first_scope = _fallback_workspace.FallbackScope()
    _, first = await _unmanaged_run(_scoped(graph, first_scope), "run-a")

    first_scope.release()
    _wait_for_cleanup()
    _, second = await _unmanaged_run(
        _scoped(graph, _fallback_workspace.FallbackScope()), "run-a"
    )

    assert not first.exists()
    assert second != first
    assert (second / "notes.md").read_text() == "draft"


async def test_factories_sharing_a_backend_keep_their_own_folders(
    temp_folders: Path,
) -> None:
    graph = _recording_graph(UiPathWorkspaceBackend())
    first_scope = _fallback_workspace.FallbackScope()
    second_scope = _fallback_workspace.FallbackScope()
    _, first = await _unmanaged_run(_scoped(graph, first_scope), "default")
    _, second = await _unmanaged_run(_scoped(graph, second_scope), "default")

    first_scope.release()
    _wait_for_cleanup()
    _, resumed = await _unmanaged_run(_scoped(graph, second_scope), "default")

    assert second != first
    assert not first.exists()
    assert resumed == second
    assert (second / "notes.md").read_text() == "draft"


async def test_independent_graphs_on_the_same_thread_get_separate_folders(
    temp_folders: Path,
) -> None:
    _, first = await _unmanaged_run(
        _recording_graph(UiPathWorkspaceBackend()), "default"
    )
    _, second = await _unmanaged_run(
        _recording_graph(UiPathWorkspaceBackend()), "default"
    )

    assert first != second


@pytest.mark.usefixtures("temp_folders")
def test_a_discarded_backend_is_freed() -> None:
    backend = UiPathWorkspaceBackend()
    assert backend.cwd.is_dir()
    discarded = weakref.ref(backend)

    del backend
    gc.collect()

    assert discarded() is None


def _wait_for_cleanup() -> None:
    for thread in threading.enumerate():
        if thread.name == "uipath-workspace-cleanup":
            thread.join(5)


@pytest.mark.usefixtures("temp_folders")
def test_a_discarded_backends_folders_are_deleted() -> None:
    backend = UiPathWorkspaceBackend()
    folder = backend.cwd
    (folder / "notes.md").write_text("draft")

    del backend
    gc.collect()
    _wait_for_cleanup()

    assert not folder.exists()


@pytest.mark.usefixtures("temp_folders")
def test_a_discarded_backends_folders_are_deleted_off_the_releasing_thread(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    deleted_on: list[threading.Thread] = []

    def record(path: Path) -> None:
        deleted_on.append(threading.current_thread())

    monkeypatch.setattr(_fallback_workspace, "shutil", SimpleNamespace(rmtree=record))
    backend = UiPathWorkspaceBackend()
    assert backend.cwd.is_dir()

    del backend
    gc.collect()
    _wait_for_cleanup()

    assert len(deleted_on) == 1
    assert deleted_on[0] is not threading.current_thread()


def test_temp_folders_are_deleted_when_the_process_exits(tmp_path: Path) -> None:
    script = (
        "import sys, tempfile\n"
        "tempfile.tempdir = sys.argv[1]\n"
        "from uipath_langchain.agent.advanced import UiPathWorkspaceBackend\n"
        "backend = UiPathWorkspaceBackend()\n"
        "folder = backend.cwd\n"
        "(folder / 'notes.md').write_text('draft')\n"
        "print(folder)\n"
    )

    finished = subprocess.run(
        [sys.executable, "-c", script, str(tmp_path)],
        capture_output=True,
        text=True,
        check=False,
    )

    assert finished.returncode == 0, finished.stderr
    folder = Path(finished.stdout.strip())
    assert folder.is_relative_to(tmp_path)
    assert not folder.exists()


def test_after_fork_resets_live_locks_and_forgets_parent_cleanup(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # Isolate the simulated child from the real exit hook and any other backends.
    sweep = _fallback_workspace._ExitSweep()
    monkeypatch.setattr(_fallback_workspace, "_sweep", sweep)
    monkeypatch.setattr(_fallback_workspace, "_owners", weakref.WeakSet())
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    backend = _fallback_workspace.FallbackFolders()
    scope = _fallback_workspace.FallbackScope()
    parent = backend.folder("run", scope)
    assert sweep.owns(parent)

    with sweep._lock, backend._lock, scope._lock:
        sweep.after_fork()
        assert not sweep._lock.locked()
        assert not backend._lock.locked()
        assert not scope._lock.locked()

    assert not sweep.owns(parent)
    child = backend.folder("run", scope)
    assert child != parent and sweep.owns(child)
    sweep.delete_all()
    assert parent.is_dir()
    assert not child.exists()


@pytest.mark.skipif(sys.platform != "linux", reason="Linux fork workers")
def test_forked_worker_uses_and_cleans_only_its_own_folders(tmp_path: Path) -> None:
    # Fork in a fresh interpreter, away from pytest's threads and exit hooks.
    script = """
import os
import sys
import tempfile
from pathlib import Path
from uipath_langchain._utils._fallback_workspace import FallbackFolders

root = Path(sys.argv[1])
tempfile.tempdir = str(root)
backend = FallbackFolders()
other = FallbackFolders()
parent = backend.folder("", None)
untouched = backend.folder("untouched", None)
released = other.folder("", None)

pid = os.fork()
if pid == 0:
    other.release()
    worker = backend.folder("", None)
    (root / "worker.txt").write_text(str(worker))
    sys.exit(0)

assert os.waitpid(pid, 0) == (pid, 0)
worker = Path((root / "worker.txt").read_text())
assert untouched.is_dir(), "worker exit deleted a template folder"
assert released.is_dir(), "worker release deleted a template folder"
assert parent.is_dir() and backend.folder("", None) == parent
assert worker != parent, "worker reused the template folder"
assert not worker.exists(), "worker left its own folder behind"
"""
    finished = subprocess.run(
        [sys.executable, "-c", script, str(tmp_path)],
        capture_output=True,
        text=True,
        timeout=30,
    )

    assert finished.returncode == 0, finished.stderr
    assert not list(tmp_path.glob("uipath-workspace-*"))


@pytest.mark.skipif(sys.platform != "linux", reason="Linux fork workers")
@pytest.mark.parametrize("reuse_key", [False, True])
def test_releasing_an_inherited_scope_only_deletes_child_folders(
    tmp_path: Path, reuse_key: bool
) -> None:
    script = """
import os
import sys
import tempfile
import threading
from uipath_langchain._utils._fallback_workspace import FallbackFolders, FallbackScope

tempfile.tempdir = sys.argv[1]
reuse_key = sys.argv[2] == "True"
backend = FallbackFolders()
scope = FallbackScope()
parent = backend.folder("run", scope)

# Model locks left held across fork without starting threads in the template.
with backend._lock, scope._lock:
    pid = os.fork()
    if pid == 0:
        assert not backend._lock.locked(), "worker inherited the backend lock"
        assert not scope._lock.locked(), "worker inherited the scope lock"
        if reuse_key:
            worker = backend.folder("run", scope)
            assert worker != parent and worker.is_dir()
        scope.release()
        for thread in threading.enumerate():
            if thread.name == "uipath-workspace-cleanup":
                thread.join(5)
        assert parent.is_dir(), "scope release deleted a template folder"
        if reuse_key:
            assert not worker.exists(), "scope release left the worker folder behind"
        sys.exit(0)

assert os.waitpid(pid, 0) == (pid, 0)
assert parent.is_dir() and backend.folder("run", scope) == parent
scope.release()
"""
    finished = subprocess.run(
        [sys.executable, "-c", script, str(tmp_path), str(reuse_key)],
        capture_output=True,
        text=True,
        timeout=30,
    )

    assert finished.returncode == 0, finished.stderr
    assert not list(tmp_path.glob("uipath-workspace-*"))


def test_a_folder_that_cannot_be_deleted_at_exit_is_reported(tmp_path: Path) -> None:
    script = (
        "import sys, tempfile\n"
        "from types import SimpleNamespace\n"
        "tempfile.tempdir = sys.argv[1]\n"
        "from uipath_langchain._utils import _fallback_workspace\n"
        "from uipath_langchain.agent.advanced import UiPathWorkspaceBackend\n"
        "def locked(path):\n"
        "    raise PermissionError(f'{path} is in use')\n"
        "_fallback_workspace.shutil = SimpleNamespace(rmtree=locked)\n"
        "backend = UiPathWorkspaceBackend()\n"
        "print(backend.cwd)\n"
    )

    finished = subprocess.run(
        [sys.executable, "-c", script, str(tmp_path)],
        capture_output=True,
        text=True,
        check=False,
    )

    assert finished.returncode == 0, finished.stderr
    folder = Path(finished.stdout.strip())
    assert folder.exists()
    assert f"{folder} is in use" in finished.stderr


def test_a_folder_that_failed_to_delete_is_retried_at_exit(tmp_path: Path) -> None:
    script = (
        "import gc, shutil, sys, tempfile, threading\n"
        "from types import SimpleNamespace\n"
        "tempfile.tempdir = sys.argv[1]\n"
        "from uipath_langchain._utils import _fallback_workspace\n"
        "from uipath_langchain.agent.advanced import UiPathWorkspaceBackend\n"
        "attempts = []\n"
        "def flaky(path):\n"
        "    attempts.append(path)\n"
        "    if len(attempts) == 1:\n"
        "        raise PermissionError(f'{path} is in use')\n"
        "    shutil.rmtree(path)\n"
        "_fallback_workspace.shutil = SimpleNamespace(rmtree=flaky)\n"
        "backend = UiPathWorkspaceBackend()\n"
        "folder = backend.cwd\n"
        "(folder / 'notes.md').write_text('draft')\n"
        "del backend\n"
        "gc.collect()\n"
        "for thread in threading.enumerate():\n"
        "    if thread.name == 'uipath-workspace-cleanup':\n"
        "        thread.join(5)\n"
        "print(folder)\n"
    )

    finished = subprocess.run(
        [sys.executable, "-c", script, str(tmp_path)],
        capture_output=True,
        text=True,
        check=False,
    )

    assert finished.returncode == 0, finished.stderr
    folder = Path(finished.stdout.strip())
    assert f"{folder} is in use" in finished.stderr
    assert not folder.exists()


@pytest.mark.usefixtures("temp_folders")
def test_outside_a_run_files_go_to_one_temp_folder_without_a_warning(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    work = tmp_path / "work"
    work.mkdir()
    monkeypatch.chdir(work)
    backend = UiPathWorkspaceBackend()

    with caplog.at_level(logging.WARNING):
        backend.write("/a.md", "one")
        backend.write("/b.md", "two")

    assert list(work.iterdir()) == []
    assert backend.cwd.is_relative_to(Path(tempfile.gettempdir()).resolve())
    assert (backend.cwd / "a.md").read_text() == "one"
    assert (backend.cwd / "b.md").read_text() == "two"
    assert [r for r in caplog.records if r.levelno == logging.WARNING] == []


async def test_an_unmanaged_run_warns_once_with_its_folder(
    temp_folders: Path, caplog: pytest.LogCaptureFixture
) -> None:
    graph = _recording_graph(UiPathWorkspaceBackend())

    with caplog.at_level(logging.WARNING):
        _, folder = await _unmanaged_run(graph, "run-a")
        await _unmanaged_run(graph, "run-a")

    warnings = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warnings) == 1
    assert str(folder) in warnings[0]


async def test_sync_tools_run_by_langchain_can_use_the_workspace(
    workspace: Workspace,
) -> None:
    @tool
    def save_report(text: str) -> str:
        """Save a report into the workspace."""
        path = get_workspace_path() / "report.md"
        path.write_text(text)
        return str(path)

    async def call_tool() -> str:
        return await save_report.ainvoke({"text": "from a tool"})

    await _run_managed(workspace, call_tool)

    assert (workspace.path / "report.md").read_text() == "from a tool"


class _ScriptedModel(GenericFakeChatModel):
    model_name: str = "test-model-workspace-files"
    disable_streaming: bool = True

    def _get_ls_params(self, stop: Any = None, **kwargs: Any) -> Any:
        return {"ls_provider": "openai", "ls_model_name": self.model_name}

    def bind_tools(self, tools: Any, **kwargs: Any) -> "_ScriptedModel":
        return self


@tool
def wait_for_review() -> str:
    """Pause until a reviewer answers."""
    return str(interrupt("review the plan"))


def _call(name: str, args: dict[str, Any]) -> AIMessage:
    return AIMessage(
        content="", tool_calls=[{"name": name, "args": args, "id": f"call-{name}"}]
    )


async def _stream_turn(
    graph: Any,
    workspace: Workspace,
    attachments: Any,
    storage: MemoryStorage,
    input: dict[str, Any],
    *,
    resume: bool,
) -> UiPathRuntimeResult:
    runtime = HydrationRuntime(
        UiPathLangGraphRuntime(graph=graph, runtime_id="thread-1"),
        workspace=workspace,
        hydrator=WorkspaceHydrator(
            workspace_path=workspace.path, attachments=attachments
        ),
        registry_store=WorkspaceRegistryStore(storage, "thread-1"),
    )
    result: UiPathRuntimeResult | None = None
    try:
        async for event in runtime.stream(
            input, options=UiPathStreamOptions(resume=resume)
        ):
            if isinstance(event, UiPathRuntimeResult):
                result = event
    finally:
        await runtime.dispose()
    assert result is not None
    return result


async def test_deep_agent_reads_a_file_written_before_a_streamed_suspend(
    tmp_path: Path,
) -> None:
    graph = create_deep_agent(
        model=_ScriptedModel(
            messages=iter(
                [
                    _call("write_file", {"file_path": "/plan.md", "content": "step 1"}),
                    _call("wait_for_review", {}),
                    _call("read_file", {"file_path": "/plan.md"}),
                    AIMessage(content="done"),
                ]
            )
        ),
        tools=[wait_for_review],
        backend=UiPathWorkspaceBackend(),
        checkpointer=InMemorySaver(),
    )
    attachments, storage = StoredAttachments(), MemoryStorage()

    suspended = await _stream_turn(
        graph,
        Workspace.create(tmp_path / "first"),
        attachments,
        storage,
        {"messages": [{"type": "human", "content": "write a plan"}]},
        resume=False,
    )
    resumed = await _stream_turn(
        graph,
        Workspace.create(tmp_path / "second"),
        attachments,
        storage,
        {"answer": "looks good"},
        resume=True,
    )

    assert suspended.status == UiPathRuntimeStatus.SUSPENDED
    assert list(attachments.blobs.values()) == [b"step 1"]
    assert resumed.status == UiPathRuntimeStatus.SUCCESSFUL
    state = await graph.aget_state({"configurable": {"thread_id": "thread-1"}})
    reads = [
        message.content
        for message in state.values["messages"]
        if message.type == "tool" and message.name == "read_file"
    ]
    assert len(reads) == 1
    assert "step 1" in reads[0]
