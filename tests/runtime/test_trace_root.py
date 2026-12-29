"""A suspended job's resumed passes and task spans nest under its first pass's root."""

from collections.abc import Collection, Iterator
from contextlib import AbstractContextManager, nullcontext
from pathlib import Path
from typing import Any, TypedDict
from uuid import UUID, uuid4

import pytest
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt
from openinference.instrumentation.langchain import LangChainInstrumentor
from opentelemetry.context import Context
from opentelemetry.sdk.trace import ReadableSpan, Span, SpanProcessor, TracerProvider
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import StatusCode
from uipath.core.errors import ErrorCategory, UiPathPendingTriggerError
from uipath.core.tracing.processors import UiPathExecutionSimpleTraceProcessor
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


_BOTH = frozenset({"first", "second"})


def _graph(interrupts: int = 1, fail: bool = False) -> StateGraph[Any]:
    def ask(state: _State) -> _State:
        return {"answer": str(interrupt({"question": "first"}))}

    def ask_again(state: _State) -> _State:
        return {"answer": str(interrupt({"question": "second"}))}

    def finish(state: _State) -> _State:
        if fail:
            raise RuntimeError("finish failed")
        return {"answer": f"done: {state['answer']}"}

    graph = StateGraph(_State)
    graph.add_node("ask", ask)
    graph.add_node("finish", finish)
    graph.add_edge(START, "ask")
    if interrupts == 2:
        graph.add_node("ask_again", ask_again)
        graph.add_edge("ask", "ask_again")
        graph.add_edge("ask_again", "finish")
    else:
        graph.add_edge("ask", "finish")
    graph.add_edge("finish", END)
    return graph


class _TaskTriggers:
    """Task triggers whose calls record spans, as the tasks service does."""

    def __init__(self, provider: TracerProvider, approved: Collection[str]) -> None:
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
            if (trigger.payload or {}).get("question") not in self._approved:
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
    approved: Collection[str],
    stream: bool = False,
    graph: StateGraph[Any] | None = None,
    execution_id: str | None = None,
    governed: bool = False,
    checkpoint_read_fails: bool = False,
) -> UiPathRuntimeResult:
    """One process of the job: a fresh runtime over the job's state file.

    With an execution id, the pass runs inside a recording span carrying it, as in an eval.
    A governed pass runs inside a governance span, with a rule span before and after it.
    A failing checkpoint read fails the graph run before its first node starts.
    """
    async with AsyncSqliteSaver.from_conn_string(str(db)) as memory:
        if checkpoint_read_fails:

            async def fail_read(*args: Any, **kwargs: Any) -> Any:
                raise RuntimeError("checkpoint read failed")

            setattr(memory, "aget_tuple", fail_read)  # noqa: B010
        storage = SqliteResumableStorage(memory)
        root = RunRootSpan(storage, "job")
        runtime = UiPathResumableRuntime(
            delegate=UiPathRunRootRuntime(
                UiPathLangGraphRuntime(
                    graph=(graph or _graph()).compile(checkpointer=memory),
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
        host = provider.get_tracer(__name__)
        execution: AbstractContextManager[Any]
        if execution_id:
            execution = host.start_as_current_span(
                "root", attributes={"execution.id": execution_id}
            )
        elif governed:
            execution = host.start_as_current_span("uipath.governance.run")
        else:
            execution = nullcontext()
        with execution:
            if governed:
                with host.start_as_current_span("rule.before_agent"):
                    pass
            result = await _run(runtime, resume=resume, stream=stream)
            if governed:
                with host.start_as_current_span("rule.after_agent"):
                    pass
            return result


async def _run(
    runtime: UiPathResumableRuntime, *, resume: bool, stream: bool
) -> UiPathRuntimeResult:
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

    first = await _run_pass(db, provider, resume=False, approved=(), stream=stream)
    resumed = await _run_pass(db, provider, resume=True, approved=_BOTH, stream=stream)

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

    await _run_pass(db, provider, resume=False, approved=())
    await _run_pass(db, provider, resume=True, approved=_BOTH)

    spans = _spans(provider)
    roots = [span for span in spans if span.parent is None]
    assert [span.name for span in roots] == ["LangGraph"]
    graphs = [span for span in spans if span.name == "LangGraph"]
    assert len(graphs) == 2
    assert _parent_id(graphs[1] if graphs[0] is roots[0] else graphs[0]) == (
        roots[0].context.span_id
    )


def _names_under_the_one_root(spans: list[ReadableSpan]) -> list[str]:
    """The names of the spans under the job's only root, which must be its only LangGraph."""
    ids = {span.context.span_id for span in spans}
    roots = [span for span in spans if span.parent is None]
    assert [span.name for span in roots] == ["LangGraph"]
    assert [span.name for span in spans if span.name == "LangGraph"] == ["LangGraph"]
    root = roots[0].context
    assert all(span.context.trace_id == root.trace_id for span in spans)
    assert all(span.parent is None or span.parent.span_id in ids for span in spans)
    return sorted(span.name for span in spans if _parent_id(span) == root.span_id)


@pytest.mark.parametrize("stream", [False, True])
async def test_a_second_suspend_after_a_resume_stays_under_the_first_root(
    tmp_path: Path, provider: TracerProvider, stream: bool
) -> None:
    db = tmp_path / "state.db"
    graph = _graph(interrupts=2)

    results = [
        await _run_pass(
            db, provider, resume=resume, approved=approved, stream=stream, graph=graph
        )
        for resume, approved in [(False, ()), (True, {"first"}), (True, _BOTH)]
    ]

    assert [result.status for result in results] == [
        UiPathRuntimeStatus.SUSPENDED,
        UiPathRuntimeStatus.SUSPENDED,
        UiPathRuntimeStatus.SUCCESSFUL,
    ]
    spans = _spans(provider)
    assert _names_under_the_one_root(spans) == [
        "ask",
        "ask",
        "ask_again",
        "ask_again",
        "finish",
        "tasks_create",
        "tasks_create",
        "tasks_retrieve",
        "tasks_retrieve",
        "tasks_retrieve",
        "tasks_retrieve",
    ]
    async with AsyncSqliteSaver.from_conn_string(str(db)) as memory:
        saved = await SqliteResumableStorage(memory).get_value(
            "job", "tracing", "root_span"
        )
    root = next(span for span in spans if span.parent is None)
    assert saved["span_id"] == format(root.context.span_id, "016x")


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize(
    ("interrupts", "expected"),
    [
        (1, ["ask", "ask", "finish", "tasks_create", "tasks_retrieve"]),
        (
            2,
            [
                "ask",
                "ask",
                "ask_again",
                "ask_again",
                "finish",
                "tasks_create",
                "tasks_create",
                "tasks_retrieve",
                "tasks_retrieve",
            ],
        ),
    ],
)
async def test_a_resume_in_the_same_process_stays_under_the_first_root(
    tmp_path: Path,
    provider: TracerProvider,
    stream: bool,
    interrupts: int,
    expected: list[str],
) -> None:
    result = await _run_pass(
        tmp_path / "state.db",
        provider,
        resume=False,
        approved=_BOTH,
        stream=stream,
        graph=_graph(interrupts=interrupts),
    )

    assert result.status == UiPathRuntimeStatus.SUCCESSFUL
    assert _names_under_the_one_root(_spans(provider)) == expected


@pytest.mark.parametrize("same_process", [False, True])
async def test_an_eval_keeps_its_execution_id_on_every_pass(
    tmp_path: Path, provider: TracerProvider, same_process: bool
) -> None:
    exporter = InMemorySpanExporter()
    provider.add_span_processor(UiPathExecutionSimpleTraceProcessor(exporter))
    db = tmp_path / "state.db"

    if same_process:
        await _run_pass(db, provider, resume=False, approved=_BOTH, execution_id="e1")
    else:
        await _run_pass(db, provider, resume=False, approved=(), execution_id="e1")
        await _run_pass(db, provider, resume=True, approved=_BOTH, execution_id="e1")

    spans = exporter.get_finished_spans()
    assert {"ask", "finish", "tasks_create", "tasks_retrieve"} <= {
        span.name for span in spans
    }
    without_id = [
        span.name
        for span in spans
        if (span.attributes or {}).get("execution.id") != "e1"
    ]
    assert without_id == []


@pytest.mark.parametrize("stream", [False, True])
async def test_a_governed_job_runs_under_the_first_root_with_a_governance_root_per_pass(
    tmp_path: Path, provider: TracerProvider, stream: bool
) -> None:
    db = tmp_path / "state.db"

    await _run_pass(
        db, provider, resume=False, approved=(), stream=stream, governed=True
    )
    await _run_pass(
        db, provider, resume=True, approved=_BOTH, stream=stream, governed=True
    )

    spans = _spans(provider)
    ids = {span.context.span_id for span in spans}
    assert all(span.parent is None or span.parent.span_id in ids for span in spans)
    graphs = [span for span in spans if span.name == "LangGraph"]
    assert len(graphs) == 1
    under_graph = sorted(
        span.name for span in spans if _parent_id(span) == graphs[0].context.span_id
    )
    assert under_graph == [
        "ask",
        "ask",
        "finish",
        "tasks_create",
        "tasks_retrieve",
        "tasks_retrieve",
    ]
    roots = [span for span in spans if span.parent is None]
    assert [span.name for span in roots] == ["uipath.governance.run"] * 2
    under_roots = [
        sorted(span.name for span in spans if _parent_id(span) == root.context.span_id)
        for root in roots
    ]
    assert under_roots == [
        ["LangGraph", "rule.after_agent", "rule.before_agent"],
        ["rule.after_agent", "rule.before_agent"],
    ]


@pytest.mark.parametrize(
    ("in_a_node", "message"),
    [(True, "finish failed"), (False, "checkpoint read failed")],
)
async def test_a_failed_resumed_pass_shows_its_error_under_the_first_root(
    tmp_path: Path, provider: TracerProvider, in_a_node: bool, message: str
) -> None:
    db = tmp_path / "state.db"
    graph = _graph(fail=in_a_node)

    await _run_pass(db, provider, resume=False, approved=(), graph=graph)
    with pytest.raises(Exception, match=message):
        await _run_pass(
            db,
            provider,
            resume=True,
            approved=_BOTH,
            graph=graph,
            checkpoint_read_fails=not in_a_node,
        )

    spans = _spans(provider)
    ids = {span.context.span_id for span in spans}
    assert all(span.parent is None or span.parent.span_id in ids for span in spans)
    root = next(span for span in spans if span.parent is None)
    graphs = [span for span in spans if span.name == "LangGraph" and span is not root]
    assert [_parent_id(span) for span in graphs] == [root.context.span_id]
    failed = graphs[0]
    assert failed.status.status_code == StatusCode.ERROR
    assert [event.name for event in failed.events] == ["exception"]
    assert root.status.status_code != StatusCode.ERROR


@pytest.mark.parametrize("tracer_first", [False, True])
async def test_the_stand_in_does_not_depend_on_the_callback_order(
    tmp_path: Path,
    provider: TracerProvider,
    monkeypatch: pytest.MonkeyPatch,
    tracer_first: bool,
) -> None:
    spans: dict[UUID, Any] = {}
    monkeypatch.setattr(trace_root, "_openinference_spans", lambda: spans)
    async with AsyncSqliteSaver.from_conn_string(str(tmp_path / "s.db")) as memory:
        root = RunRootSpan(SqliteResumableStorage(memory), "job")
        root.capture(_spans_context(provider))
        root.begin_pass(resumed=True)
        callback = RunRootSpanCallback(root)
        root_run, child_run = uuid4(), uuid4()
        resumed_root: Any = provider.get_tracer(__name__).start_span("LangGraph")

        if tracer_first:
            spans[root_run] = resumed_root
            callback.on_chain_start(None, {}, run_id=root_run)
        else:
            callback.on_chain_start(None, {}, run_id=root_run)
            spans[root_run] = resumed_root
            callback.on_chain_start(None, {}, run_id=child_run, parent_run_id=root_run)
        root.end_pass()

        assert root.context is not None
        assert spans[root_run].get_span_context().span_id == root.context.span_id
        assert not root.is_exported(resumed_root)
        assert not resumed_root.is_recording()


async def test_a_child_started_under_the_hidden_root_shows_that_root(
    tmp_path: Path, provider: TracerProvider, monkeypatch: pytest.MonkeyPatch
) -> None:
    """If OpenInference ever stops reading parents from its run map, nothing is orphaned."""

    def hide_without_standing_in(self: RunRootSpanCallback) -> None:
        spans = trace_root._openinference_spans()
        if spans is not None and (span := spans.get(self._root_run_id)) is not None:  # type: ignore[arg-type]
            self._root.hide(span)

    monkeypatch.setattr(
        RunRootSpanCallback, "_stand_in_for_root_run", hide_without_standing_in
    )
    db = tmp_path / "state.db"

    await _run_pass(db, provider, resume=False, approved=())
    await _run_pass(db, provider, resume=True, approved=_BOTH)

    spans = _spans(provider)
    ids = {span.context.span_id for span in spans}
    assert all(span.parent is None or span.parent.span_id in ids for span in spans)
    roots = [span for span in spans if span.parent is None]
    assert [span.name for span in roots] == ["LangGraph"]
    resumed = [
        span for span in spans if span.name == "LangGraph" and span is not roots[0]
    ]
    assert [_parent_id(span) for span in resumed] == [roots[0].context.span_id]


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
