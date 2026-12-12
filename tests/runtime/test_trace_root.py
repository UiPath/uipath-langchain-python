"""A suspended job's resumed passes and task spans nest under its first pass's root."""

from collections.abc import Iterator
from pathlib import Path
from typing import Any, TypedDict

import pytest
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt
from openinference.instrumentation.langchain import LangChainInstrumentor
from opentelemetry.context import Context
from opentelemetry.sdk.trace import ReadableSpan, Span, SpanProcessor, TracerProvider
from uipath.core.errors import ErrorCategory, UiPathPendingTriggerError
from uipath.core.triggers import (
    UiPathResumeTrigger,
    UiPathResumeTriggerName,
    UiPathResumeTriggerType,
)
from uipath.runtime import (
    UiPathExecuteOptions,
    UiPathResumableRuntime,
    UiPathRuntimeContext,
    UiPathRuntimeResult,
    UiPathRuntimeStatus,
    UiPathStreamOptions,
)

from uipath_langchain.runtime import UiPathLangGraphRuntime, trace_root
from uipath_langchain.runtime.factory import UiPathLangGraphRuntimeFactory
from uipath_langchain.runtime.storage import SqliteResumableStorage
from uipath_langchain.runtime.trace_root import (
    RunRootSpan,
    RunRootSpanCallback,
    RunRootTriggerManager,
    UiPathRunRootRuntime,
)


class _State(TypedDict, total=False):
    answer: str


def _graph() -> StateGraph[Any]:
    def ask(state: _State) -> _State:
        return {"answer": str(interrupt({"question": "approve?"}))}

    def finish(state: _State) -> _State:
        return {"answer": f"done: {state['answer']}"}

    graph = StateGraph(_State)
    graph.add_node("ask", ask)
    graph.add_node("finish", finish)
    graph.add_edge(START, "ask")
    graph.add_edge("ask", "finish")
    graph.add_edge("finish", END)
    return graph


class _TaskTriggers:
    """Task triggers whose calls record spans, as the tasks service does."""

    def __init__(self, provider: TracerProvider, approved: bool) -> None:
        self._tracer = provider.get_tracer(__name__)
        self._approved = approved

    async def create_triggers(self, suspend_value: Any) -> list[UiPathResumeTrigger]:
        with self._tracer.start_as_current_span("tasks_create"):
            return [
                UiPathResumeTrigger(
                    trigger_type=UiPathResumeTriggerType.TASK,
                    trigger_name=UiPathResumeTriggerName.TASK,
                    payload=suspend_value,
                )
            ]

    async def create_trigger(self, suspend_value: Any) -> UiPathResumeTrigger:
        return (await self.create_triggers(suspend_value))[0]

    async def read_trigger(self, trigger: UiPathResumeTrigger) -> Any:
        with self._tracer.start_as_current_span("tasks_retrieve"):
            if not self._approved:
                raise UiPathPendingTriggerError(ErrorCategory.USER, "pending")
            return "approved"


class _Exported(SpanProcessor):
    """Exports as the live exporter does: the span filter decides at start and at end."""

    def __init__(self) -> None:
        self.spans: list[ReadableSpan] = []

    def on_start(self, span: Span, parent_context: Context | None = None) -> None:
        trace_root.is_exported(span)

    def on_end(self, span: ReadableSpan) -> None:
        if trace_root.is_exported(span):
            self.spans.append(span)


@pytest.fixture
def provider() -> Iterator[TracerProvider]:
    provider = TracerProvider()
    provider.exported = _Exported()  # type: ignore[attr-defined]
    provider.add_span_processor(provider.exported)  # type: ignore[attr-defined]
    instrumentor = LangChainInstrumentor()
    was_instrumented = instrumentor.is_instrumented_by_opentelemetry
    if was_instrumented:
        instrumentor.uninstrument()
    instrumentor.instrument(tracer_provider=provider)
    yield provider
    instrumentor.uninstrument()
    if was_instrumented:
        instrumentor.instrument()
    provider.shutdown()


def _spans(provider: TracerProvider) -> list[ReadableSpan]:
    return list(provider.exported.spans)  # type: ignore[attr-defined]


async def _run_pass(
    db: Path,
    provider: TracerProvider,
    *,
    resume: bool,
    approved: bool,
    stream: bool = False,
) -> UiPathRuntimeResult:
    """One process of the job: a fresh runtime over the job's state file."""
    async with AsyncSqliteSaver.from_conn_string(str(db)) as memory:
        storage = SqliteResumableStorage(memory)
        root = RunRootSpan(storage, "job")
        runtime = UiPathResumableRuntime(
            delegate=UiPathRunRootRuntime(
                UiPathLangGraphRuntime(
                    graph=_graph().compile(checkpointer=memory),
                    runtime_id="job",
                    callbacks=[RunRootSpanCallback(root)],
                    storage=storage,
                ),
                root,
            ),
            storage=storage,
            trigger_manager=RunRootTriggerManager(
                _TaskTriggers(provider, approved), root
            ),
            runtime_id="job",
        )
        if not stream:
            return await runtime.execute(
                None if resume else {}, UiPathExecuteOptions(resume=resume)
            )
        result = None
        async for event in runtime.stream(
            None if resume else {}, UiPathStreamOptions(resume=resume)
        ):
            if isinstance(event, UiPathRuntimeResult):
                result = event
        assert result is not None
        return result


def _parent_id(span: ReadableSpan) -> int | None:
    return span.parent.span_id if span.parent else None


@pytest.mark.parametrize("stream", [False, True])
async def test_a_resumed_pass_runs_under_the_first_root(
    tmp_path: Path, provider: TracerProvider, stream: bool
) -> None:
    db = tmp_path / "state.db"

    first = await _run_pass(db, provider, resume=False, approved=False, stream=stream)
    resumed = await _run_pass(db, provider, resume=True, approved=True, stream=stream)

    assert first.status == UiPathRuntimeStatus.SUSPENDED
    assert resumed.status == UiPathRuntimeStatus.SUCCESSFUL
    spans = _spans(provider)
    ids = {span.context.span_id for span in spans}
    roots = [span for span in spans if span.parent is None]
    assert [span.name for span in roots] == ["LangGraph"]
    root = roots[0].context
    assert [span.name for span in spans if span.name == "LangGraph"] == ["LangGraph"]
    under_root = sorted(span.name for span in spans if _parent_id(span) == root.span_id)
    assert under_root == [
        "ask",
        "ask",
        "finish",
        "tasks_create",
        "tasks_retrieve",
        "tasks_retrieve",
    ]
    assert all(span.context.trace_id == root.trace_id for span in spans)
    assert all(span.parent is None or span.parent.span_id in ids for span in spans)


async def test_a_resumed_pass_keeps_its_own_root_when_openinference_hides_its_spans(
    tmp_path: Path, provider: TracerProvider, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(trace_root, "_openinference_spans", lambda: None)
    db = tmp_path / "state.db"

    await _run_pass(db, provider, resume=False, approved=False)
    await _run_pass(db, provider, resume=True, approved=True)

    spans = _spans(provider)
    roots = [span for span in spans if span.parent is None]
    assert [span.name for span in roots] == ["LangGraph"]
    graphs = [span for span in spans if span.name == "LangGraph"]
    assert len(graphs) == 2
    assert _parent_id(graphs[1] if graphs[0] is roots[0] else graphs[0]) == (
        roots[0].context.span_id
    )


async def test_a_run_that_does_not_suspend_saves_no_root(
    tmp_path: Path, provider: TracerProvider
) -> None:
    async with AsyncSqliteSaver.from_conn_string(str(tmp_path / "s.db")) as memory:
        storage = SqliteResumableStorage(memory)
        root = RunRootSpan(storage, "job")
        root.reset()
        root.capture(_spans_context(provider))

        await UiPathRunRootRuntime(_completes(), root).execute({})

        assert await storage.get_value("job", "tracing", "root_span") is None


async def test_a_fresh_run_ignores_a_root_saved_by_an_earlier_job(
    tmp_path: Path, provider: TracerProvider
) -> None:
    async with AsyncSqliteSaver.from_conn_string(str(tmp_path / "s.db")) as memory:
        storage = SqliteResumableStorage(memory)
        await storage.set_value(
            "job", "tracing", "root_span", {"trace_id": "1" * 32, "span_id": "2" * 16}
        )
        root = RunRootSpan(storage, "job")

        await UiPathRunRootRuntime(_completes(), root).execute(
            {}, UiPathExecuteOptions(resume=False)
        )

        assert root.context is None
        assert await root.load() is None


async def test_a_resume_reads_the_saved_root(tmp_path: Path) -> None:
    async with AsyncSqliteSaver.from_conn_string(str(tmp_path / "s.db")) as memory:
        storage = SqliteResumableStorage(memory)
        await storage.set_value(
            "job", "tracing", "root_span", {"trace_id": "1" * 32, "span_id": "2" * 16}
        )

        context = await RunRootSpan(storage, "job").load()

        assert context is not None
        assert format(context.trace_id, "032x") == "1" * 32
        assert format(context.span_id, "016x") == "2" * 16


async def test_the_saved_root_keeps_its_sampling_and_trace_state(
    tmp_path: Path,
) -> None:
    from opentelemetry.trace import SpanContext, TraceFlags, TraceState

    unsampled = SpanContext(
        trace_id=int("1" * 32, 16),
        span_id=int("2" * 16, 16),
        is_remote=False,
        trace_flags=TraceFlags(TraceFlags.DEFAULT),
        trace_state=TraceState([("vendor", "value")]),
    )
    async with AsyncSqliteSaver.from_conn_string(str(tmp_path / "s.db")) as memory:
        storage = SqliteResumableStorage(memory)
        first = RunRootSpan(storage, "job")
        first.reset()
        first.capture(unsampled)
        await first.save()

        restored = await RunRootSpan(storage, "job").load()

        assert restored is not None
        assert not restored.trace_flags.sampled
        assert restored.trace_state.get("vendor") == "value"
        assert (restored.trace_id, restored.span_id) == (
            unsampled.trace_id,
            unsampled.span_id,
        )


async def test_the_factory_wires_the_root_span(tmp_path: Path) -> None:
    factory = UiPathLangGraphRuntimeFactory(
        UiPathRuntimeContext(
            runtime_dir=str(tmp_path), state_file=str(tmp_path / "state.db")
        )
    )
    try:
        runtime: Any = await factory._create_runtime_instance(
            compiled_graph=_graph().compile(), runtime_id="rt", entrypoint="agent"
        )
        resumable = runtime.delegate
        assert isinstance(resumable.delegate, UiPathRunRootRuntime)
        assert isinstance(resumable.trigger_manager, RunRootTriggerManager)
        graph_runtime: Any = resumable.delegate.delegate
        assert any(isinstance(c, RunRootSpanCallback) for c in graph_runtime.callbacks)
    finally:
        await factory.dispose()


class _Completes:
    async def execute(self, input: Any = None, options: Any = None) -> Any:
        return UiPathRuntimeResult(status=UiPathRuntimeStatus.SUCCESSFUL)


def _completes() -> Any:
    return _Completes()


def _spans_context(provider: TracerProvider) -> Any:
    with provider.get_tracer(__name__).start_as_current_span("x") as span:
        return span.get_span_context()


async def test_review_tasks_are_linked_under_the_root(
    tmp_path: Path, provider: TracerProvider, monkeypatch: pytest.MonkeyPatch
) -> None:
    from opentelemetry import trace

    from uipath_langchain.runtime import review_tasks
    from uipath_langchain.runtime.review_tasks import UiPathReviewTaskRuntime

    seen: list[Any] = []

    async def record(waiting: Any, result: Any) -> None:
        seen.append(trace.get_current_span().get_span_context())

    monkeypatch.setattr(review_tasks, "_link_tasks", record)
    async with AsyncSqliteSaver.from_conn_string(str(tmp_path / "s.db")) as memory:
        root = RunRootSpan(SqliteResumableStorage(memory), "job")
        root.reset()
        root.capture(_spans_context(provider))

        await UiPathReviewTaskRuntime(_completes(), root).execute({})

        assert [context.span_id for context in seen] == [root.context.span_id]  # type: ignore[union-attr]
