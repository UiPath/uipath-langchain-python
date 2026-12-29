"""Keeps a suspended job's resumed passes and task spans under its first pass's root span.

Each pass of a job runs in its own process. Without this, the first pass's root
``LangGraph`` span, every resumed pass's root and the trigger spans
(``tasks_create``, ``tasks_retrieve``) are separate roots of the job's trace.

A resumed pass's own root ``LangGraph`` span is hidden, and its children are
started under the first pass's root, so the job shows one ``LangGraph`` with a
child per pass. A pass that fails shows its own root, with the error.

A run inside an eval's execution span is left as it is: that span is its root,
and the evaluators group spans by the ``execution.id`` it carries. Another host
span, such as governance's ``uipath.governance.run``, opens before the run and
stays a root of its own pass, while the run's spans join the first pass's root.
"""

import threading
import weakref
from collections.abc import AsyncGenerator, Iterator, MutableMapping
from contextlib import contextmanager
from typing import Any
from uuid import UUID

from langchain_core.callbacks import BaseCallbackHandler
from langgraph.errors import GraphBubbleUp
from openinference.instrumentation.langchain import LangChainInstrumentor
from opentelemetry import trace
from opentelemetry.sdk.trace import ReadableSpan
from opentelemetry.trace import (
    NonRecordingSpan,
    Span,
    SpanContext,
    Status,
    StatusCode,
    TraceFlags,
    TraceState,
)
from uipath.core.triggers import UiPathResumeTrigger
from uipath.runtime import (
    UiPathExecuteOptions,
    UiPathRuntimeProtocol,
    UiPathRuntimeResult,
    UiPathRuntimeStatus,
    UiPathStreamOptions,
)
from uipath.runtime.events import UiPathRuntimeEvent
from uipath.runtime.resumable.protocols import UiPathResumeTriggerProtocol
from uipath.runtime.schema import UiPathRuntimeSchema
from uipath.runtime.storage import UiPathRuntimeStorageProtocol

_NAMESPACE = "tracing"
_KEY = "root_span"

_roots: "weakref.WeakSet[RunRootSpan]" = weakref.WeakSet()
_roots_lock = threading.Lock()


def is_exported(span: ReadableSpan) -> bool:
    """Hide the root span of every resumed pass.

    Exporters call this from their own threads while new runtimes register roots.
    """
    with _roots_lock:
        roots = [*_roots]
    return all(root.is_exported(span) for root in roots)


def _openinference_spans() -> MutableMapping[UUID, Span] | None:
    """OpenInference's span per LangChain run, or None if this version hides it."""
    tracer = getattr(LangChainInstrumentor(), "_tracer", None)
    spans = getattr(tracer, "_spans_by_run", None)
    return spans if isinstance(spans, MutableMapping) else None


def _from_openinference(span: ReadableSpan) -> bool:
    scope = getattr(span, "instrumentation_scope", None)
    return "openinference" in (getattr(scope, "name", "") or "")


def _enclosed() -> bool:
    """The run is inside an eval's execution span, which is its root."""
    span = trace.get_current_span()
    attributes = getattr(span, "attributes", None) or {}
    return span.is_recording() and bool(attributes.get("execution.id"))


class RunRootSpan:
    """The root span of a job's first pass, kept across its resumes."""

    def __init__(self, storage: UiPathRuntimeStorageProtocol, runtime_id: str) -> None:
        self._storage = storage
        self._runtime_id = runtime_id
        self._context: SpanContext | None = None
        self._loaded = False
        self._saved = False
        self._resuming = False
        self._hidden_ids: set[int] = set()
        self._pass_hidden_ids: set[int] = set()
        self._hidden_spans: list[Span] = []
        with _roots_lock:
            _roots.add(self)

    @property
    def context(self) -> SpanContext | None:
        return self._context

    @property
    def resuming(self) -> bool:
        """A resumed pass runs, and its root span is still to be hidden."""
        return self._resuming

    def begin_pass(self, resumed: bool) -> None:
        self._resuming = (
            resumed
            and self._context is not None
            and not _enclosed()
            and _openinference_spans() is not None
        )

    def end_pass(self) -> None:
        self._resuming = False
        for span in self._hidden_spans:
            span.end()
        self._hidden_spans.clear()
        self._pass_hidden_ids.clear()

    def _hide_id(self, span_id: int) -> None:
        self._hidden_ids.add(span_id)
        self._pass_hidden_ids.add(span_id)

    def hide(self, span: Span) -> None:
        """Hide a resumed pass's root span; it is ended with the pass."""
        self._hide_id(span.get_span_context().span_id)
        self._hidden_spans.append(span)
        self._resuming = False

    def fail(self, error: BaseException) -> None:
        """Show the failed pass's root span, with the error.

        A root that failed before its first child started was never stood in:
        OpenInference records the error on it, and it only has to be shown.
        """
        for span in self._hidden_spans:
            span.record_exception(error)
            span.set_status(
                Status(StatusCode.ERROR, f"{type(error).__name__}: {error}")
            )
        self._show_pass_root()

    def _show_pass_root(self) -> None:
        self._resuming = False
        self._hidden_ids -= self._pass_hidden_ids

    def is_exported(self, span: ReadableSpan) -> bool:
        """False for a resumed pass's root span.

        The exporters ask when a span starts, before the callback hides it: the
        first LangGraph span a resumed pass starts under the root is its root.
        A span started under a hidden root shows that root rather than orphaning
        the span.
        """
        span_id = span.context.span_id if span.context else None
        if span.parent is not None and span.parent.span_id in self._hidden_ids:
            self._show_pass_root()
            self._hidden_ids.discard(span.parent.span_id)
        if span_id in self._hidden_ids:
            return False
        if (
            self._resuming
            and self._context is not None
            and span.parent is not None
            and span.parent.span_id == self._context.span_id
            and span_id is not None
            and _from_openinference(span)
        ):
            self._hide_id(span_id)
            return False
        return True

    def reset(self) -> None:
        """Forget the root before a run that starts from the beginning.

        A fresh run never reads a root back: one saved by an earlier job that
        shared the runtime id is not this job's.
        """
        self._context = None
        self._loaded = True
        self._saved = False

    def capture(self, context: SpanContext) -> None:
        if self._context is None and context.is_valid:
            self._context = context

    async def load(self) -> SpanContext | None:
        """The root held in memory, else the one the first pass saved."""
        if self._context is not None or self._loaded:
            return self._context
        self._loaded = True
        saved = await self._storage.get_value(self._runtime_id, _NAMESPACE, _KEY)
        if not isinstance(saved, dict):
            return None
        try:
            self._context = SpanContext(
                trace_id=int(saved["trace_id"], 16),
                span_id=int(saved["span_id"], 16),
                is_remote=True,
                trace_flags=TraceFlags(saved.get("trace_flags", TraceFlags.SAMPLED)),
                trace_state=TraceState.from_header([saved.get("trace_state") or ""]),
            )
        except (KeyError, TypeError, ValueError):
            return None
        self._saved = True
        return self._context

    async def save(self) -> None:
        if self._context is None or self._saved:
            return
        await self._storage.set_value(
            self._runtime_id,
            _NAMESPACE,
            _KEY,
            {
                "trace_id": format(self._context.trace_id, "032x"),
                "span_id": format(self._context.span_id, "016x"),
                "trace_flags": int(self._context.trace_flags),
                "trace_state": self._context.trace_state.to_header(),
            },
        )
        self._saved = True

    @contextmanager
    def current(self) -> Iterator[None]:
        """Make the root the current span, so spans started here nest under it."""
        if self._context is None or _enclosed():
            yield
            return
        with trace.use_span(NonRecordingSpan(self._context), end_on_exit=False):
            yield


class RunRootSpanCallback(BaseCallbackHandler):
    """Captures the first pass's root span; in a resumed pass, stands it in for the pass's own root.

    OpenInference starts a run's span under the span it holds for the parent
    run. Holding the first pass's root for a resumed pass's root run makes the
    pass's children start under it.
    """

    run_inline: bool = True

    def __init__(self, root: RunRootSpan) -> None:
        self._root = root
        self._root_run_id: UUID | None = None

    def _try_capture(self) -> None:
        if self._root.context is not None or self._root_run_id is None:
            return
        span = LangChainInstrumentor().get_span(self._root_run_id)
        if span is not None:
            self._root.capture(span.get_span_context())

    def _stand_in_for_root_run(self) -> None:
        context = self._root.context
        spans = _openinference_spans()
        if context is None or spans is None or self._root_run_id is None:
            return
        span = spans.get(self._root_run_id)
        if span is None or span.get_span_context().span_id == context.span_id:
            return
        self._root.hide(span)
        spans[self._root_run_id] = NonRecordingSpan(context)

    def on_chain_start(
        self,
        serialized: dict[str, Any] | None,
        inputs: Any,
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        **kwargs: Any,
    ) -> None:
        if parent_run_id is None:
            self._root_run_id = run_id
        if self._root.context is None:
            self._try_capture()
        elif self._root.resuming:
            self._stand_in_for_root_run()

    def on_chain_error(
        self, error: BaseException, *, run_id: UUID, **kwargs: Any
    ) -> None:
        if run_id == self._root_run_id and not isinstance(error, GraphBubbleUp):
            self._root.fail(error)


class UiPathRunRootRuntime:
    """Runs a resumed pass under the job's first root span and saves that root at a suspend."""

    def __init__(self, delegate: UiPathRuntimeProtocol, root: RunRootSpan) -> None:
        self.delegate = delegate
        self._root = root

    async def _prepare(self, resume: bool) -> None:
        if resume:
            await self._root.load()
        else:
            self._root.reset()
        self._root.begin_pass(resume)

    async def _finish(self, result: UiPathRuntimeResult) -> None:
        if result.status == UiPathRuntimeStatus.SUSPENDED:
            await self._root.save()

    async def execute(
        self,
        input: dict[str, Any] | None = None,
        options: UiPathExecuteOptions | None = None,
    ) -> UiPathRuntimeResult:
        await self._prepare(bool(options and options.resume))
        try:
            with self._root.current():
                result = await self.delegate.execute(input, options=options)
        finally:
            self._root.end_pass()
        await self._finish(result)
        return result

    async def stream(
        self,
        input: dict[str, Any] | None = None,
        options: UiPathStreamOptions | None = None,
    ) -> AsyncGenerator[UiPathRuntimeEvent]:
        await self._prepare(bool(options and options.resume))
        try:
            with self._root.current():
                async for event in self.delegate.stream(input, options=options):
                    if isinstance(event, UiPathRuntimeResult):
                        self._root.end_pass()
                        await self._finish(event)
                    yield event
        finally:
            self._root.end_pass()

    async def get_schema(self) -> UiPathRuntimeSchema:
        return await self.delegate.get_schema()

    async def dispose(self) -> None:
        await self.delegate.dispose()

    def __getattr__(self, name: str) -> Any:
        return getattr(self.delegate, name)


class RunRootTriggerManager:
    """Creates and reads resume triggers under the job's first root span."""

    def __init__(
        self, delegate: UiPathResumeTriggerProtocol, root: RunRootSpan
    ) -> None:
        self.delegate = delegate
        self._root = root

    async def create_triggers(self, suspend_value: Any) -> list[UiPathResumeTrigger]:
        with self._root.current():
            return await self.delegate.create_triggers(suspend_value)

    async def create_trigger(self, suspend_value: Any) -> UiPathResumeTrigger:
        with self._root.current():
            return await self.delegate.create_trigger(suspend_value)

    async def read_trigger(self, trigger: UiPathResumeTrigger) -> Any | None:
        await self._root.load()
        with self._root.current():
            return await self.delegate.read_trigger(trigger)

    def __getattr__(self, name: str) -> Any:
        return getattr(self.delegate, name)
