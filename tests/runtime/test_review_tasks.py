"""The runtime links a waiting 'Review task' to the task it created for it."""

from collections.abc import AsyncGenerator, Callable, Iterator
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock

import pytest
from opentelemetry import trace
from opentelemetry.sdk.trace import SpanProcessor, TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import (
    InMemorySpanExporter,
)
from opentelemetry.trace import StatusCode
from uipath.core.guardrails import GuardrailScope
from uipath.core.triggers import UiPathResumeTrigger, UiPathResumeTriggerType
from uipath.runtime import UiPathRuntimeResult, UiPathRuntimeStatus

from uipath_langchain.guardrails import GuardrailExecutionStage
from uipath_langchain.guardrails.middlewares import _review_spans
from uipath_langchain.guardrails.middlewares._review_spans import (
    REVIEW_TASK,
    review_task_spans,
)
from uipath_langchain.guardrails.tracing import GuardrailReview, GuardrailReviewOutcome
from uipath_langchain.runtime.review_tasks import UiPathReviewTaskRuntime

_REVIEW = GuardrailReview(
    guardrail_name="pii",
    scope=GuardrailScope.AGENT,
    stage=GuardrailExecutionStage.PRE,
    evaluation_span_id="00000000-0000-0000-0000-000000000001",
    parent=None,
    checked_at=1_000,
)


def _task(key: str = "task-key") -> UiPathResumeTrigger:
    return UiPathResumeTrigger(
        trigger_type=UiPathResumeTriggerType.TASK, item_key=key, folder_path="Shared"
    )


def _suspended(*triggers: UiPathResumeTrigger) -> UiPathRuntimeResult:
    return UiPathRuntimeResult(
        status=UiPathRuntimeStatus.SUSPENDED, triggers=list(triggers)
    )


class _Opened(SpanProcessor):
    def __init__(self) -> None:
        self.spans: list[Any] = []

    def on_start(self, span: Any, parent_context: Any = None) -> None:
        self.spans.append(span)


class _Spans:
    def __init__(self, provider: TracerProvider) -> None:
        self.finished = InMemorySpanExporter()
        self._opened = _Opened()
        provider.add_span_processor(SimpleSpanProcessor(self.finished))
        provider.add_span_processor(self._opened)

    def opened(self) -> list[Any]:
        return [s for s in self._opened.spans if s.name == REVIEW_TASK]

    def ended(self) -> list[Any]:
        return [s for s in self.finished.get_finished_spans() if s.name == REVIEW_TASK]


@pytest.fixture
def spans(monkeypatch: pytest.MonkeyPatch) -> Iterator[_Spans]:
    provider = TracerProvider()
    monkeypatch.setattr(trace, "get_tracer", provider.get_tracer)
    yield _Spans(provider)
    provider.shutdown()


@pytest.fixture
def tasks(monkeypatch: pytest.MonkeyPatch) -> AsyncMock:
    retrieve = AsyncMock(return_value=SimpleNamespace(id=42))
    client = SimpleNamespace(tasks=SimpleNamespace(retrieve_async=retrieve))
    monkeypatch.setattr(_review_spans, "UiPath", lambda: client)
    platform = SimpleNamespace(base_url="https://cloud.test/org/tenant")
    monkeypatch.setattr(_review_spans, "UiPathConfig", platform)
    return retrieve


class _Graph:
    """Stands for the resumable runtime: runs ``during``, then returns ``result``."""

    def __init__(
        self, during: Callable[[], None], result: UiPathRuntimeResult | None = None
    ) -> None:
        self._during = during
        self._result = result

    async def execute(self, input: Any = None, options: Any = None) -> Any:
        self._during()
        assert self._result is not None
        return self._result

    async def stream(
        self, input: Any = None, options: Any = None
    ) -> AsyncGenerator[Any]:
        self._during()
        assert self._result is not None
        yield self._result

    async def get_schema(self) -> Any:
        return None

    async def dispose(self) -> None:
        pass


def _pause() -> None:
    review_task_spans.paused(_REVIEW)


async def test_the_waiting_review_task_gets_the_link_of_the_task(
    spans: _Spans, tasks: AsyncMock
) -> None:
    runtime = UiPathReviewTaskRuntime(_Graph(_pause, _suspended(_task())))

    result = await runtime.execute()

    assert result.status == UiPathRuntimeStatus.SUSPENDED
    tasks.assert_awaited_once_with(
        "task-key", app_folder_path="Shared", app_folder_key=None
    )
    waiting, linked = spans.opened()
    assert linked.context.span_id == waiting.context.span_id
    assert linked.start_time == waiting.start_time
    assert linked.attributes["reviewStatus"] == "waiting"
    assert linked.attributes["taskUrl"] == (
        "https://cloud.test/org/tenant/actions_/tasks/42"
    )
    assert spans.ended() == []


async def test_a_streamed_run_links_its_review_before_it_reports_the_pause(
    spans: _Spans, tasks: AsyncMock
) -> None:
    runtime = UiPathReviewTaskRuntime(_Graph(_pause, _suspended(_task())))

    async for event in runtime.stream():
        assert isinstance(event, UiPathRuntimeResult)
        assert len(spans.opened()) == 2

    assert spans.opened()[-1].attributes["taskUrl"].endswith("/actions_/tasks/42")


@pytest.mark.parametrize(
    "triggers",
    [[], [_task("a"), _task("b")]],
    ids=["no-task", "two-tasks"],
)
async def test_a_review_task_is_linked_only_to_a_single_task(
    spans: _Spans, tasks: AsyncMock, triggers: list[UiPathResumeTrigger]
) -> None:
    runtime = UiPathReviewTaskRuntime(_Graph(_pause, _suspended(*triggers)))

    await runtime.execute()

    tasks.assert_not_awaited()
    assert len(spans.opened()) == 1


async def test_a_review_decided_in_the_same_run_is_not_linked(
    spans: _Spans, tasks: AsyncMock
) -> None:
    def pause_then_decide() -> None:
        _pause()
        review_task_spans.decided(_REVIEW, GuardrailReviewOutcome(approved=True))

    runtime = UiPathReviewTaskRuntime(
        _Graph(
            pause_then_decide,
            UiPathRuntimeResult(status=UiPathRuntimeStatus.SUCCESSFUL),
        )
    )

    await runtime.execute()

    tasks.assert_not_awaited()
    (done,) = spans.ended()
    assert done.attributes["reviewStatus"] == "Completed"


async def test_a_task_that_cannot_be_read_leaves_the_review_waiting(
    spans: _Spans, tasks: AsyncMock
) -> None:
    tasks.side_effect = RuntimeError("not found")
    runtime = UiPathReviewTaskRuntime(_Graph(_pause, _suspended(_task())))

    result = await runtime.execute()

    assert result.status == UiPathRuntimeStatus.SUSPENDED
    assert len(spans.opened()) == 1


async def _drain(events: AsyncGenerator[Any]) -> None:
    async for _ in events:
        pass


@pytest.mark.parametrize("streamed", [False, True], ids=["execute", "stream"])
async def test_a_run_that_fails_instead_of_waiting_ends_its_review_task_in_error(
    spans: _Spans, tasks: AsyncMock, streamed: bool
) -> None:
    def pause_then_fail() -> None:
        _pause()
        raise RuntimeError("could not create the task")

    runtime = UiPathReviewTaskRuntime(_Graph(pause_then_fail))
    run = _drain(runtime.stream()) if streamed else runtime.execute()

    with pytest.raises(RuntimeError):
        await run

    (failed,) = spans.ended()
    assert failed.status.status_code == StatusCode.ERROR
    assert failed.attributes["error"] == "could not create the task"


def _pause_then_break_span_writes(
    monkeypatch: pytest.MonkeyPatch, error: Exception | None = None
) -> Callable[[], None]:
    def during() -> None:
        _pause()

        def broken(*args: Any, **kwargs: Any) -> Any:
            raise RuntimeError("the span could not be written")

        monkeypatch.setattr(_review_spans, "_review_span", broken)
        if error is not None:
            raise error

    return during


async def _run(runtime: UiPathReviewTaskRuntime, streamed: bool) -> Any:
    if not streamed:
        return await runtime.execute()
    results = [event async for event in runtime.stream()]
    return results[-1]


@pytest.mark.parametrize("streamed", [False, True], ids=["execute", "stream"])
async def test_a_task_without_an_id_leaves_the_run_suspended(
    spans: _Spans, tasks: AsyncMock, streamed: bool
) -> None:
    tasks.return_value = SimpleNamespace()
    runtime = UiPathReviewTaskRuntime(_Graph(_pause, _suspended(_task())))

    result = await _run(runtime, streamed)

    assert result.status == UiPathRuntimeStatus.SUSPENDED
    assert len(spans.opened()) == 1
    assert spans.ended() == []


@pytest.mark.parametrize("streamed", [False, True], ids=["execute", "stream"])
async def test_a_link_that_cannot_be_written_leaves_the_run_suspended(
    spans: _Spans,
    tasks: AsyncMock,
    streamed: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    graph = _Graph(_pause_then_break_span_writes(monkeypatch), _suspended(_task()))
    runtime = UiPathReviewTaskRuntime(graph)

    result = await _run(runtime, streamed)

    assert result.status == UiPathRuntimeStatus.SUSPENDED
    assert spans.ended() == []


@pytest.mark.parametrize("streamed", [False, True], ids=["execute", "stream"])
async def test_a_tracing_error_while_failing_the_run_keeps_the_runs_own_error(
    spans: _Spans,
    tasks: AsyncMock,
    streamed: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    error = RuntimeError("could not create the task")
    runtime = UiPathReviewTaskRuntime(
        _Graph(_pause_then_break_span_writes(monkeypatch, error))
    )

    with pytest.raises(RuntimeError, match="could not create the task"):
        await _run(runtime, streamed)


def test_a_review_outside_the_runtime_is_written_but_not_kept(spans: _Spans) -> None:
    _pause()

    assert len(spans.opened()) == 1
    assert _review_spans._waiting.get() is None
