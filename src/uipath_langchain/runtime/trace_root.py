"""Keeps a suspended job's resumed passes and task spans under its first pass's root span.

Each pass of a job runs in its own process. Without this, the first pass's root
``LangGraph`` span, every resumed pass's root and the trigger spans
(``tasks_create``, ``tasks_retrieve``) are separate roots of the job's trace.
"""

from collections.abc import AsyncGenerator, Iterator
from contextlib import contextmanager
from typing import Any
from uuid import UUID

from langchain_core.callbacks import BaseCallbackHandler
from openinference.instrumentation.langchain import LangChainInstrumentor
from opentelemetry import trace
from opentelemetry.trace import NonRecordingSpan, SpanContext, TraceFlags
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


class RunRootSpan:
    """The root span of a job's first pass, kept across its resumes."""

    def __init__(self, storage: UiPathRuntimeStorageProtocol, runtime_id: str) -> None:
        self._storage = storage
        self._runtime_id = runtime_id
        self._context: SpanContext | None = None
        self._loaded = False
        self._saved = False

    @property
    def context(self) -> SpanContext | None:
        return self._context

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
                trace_flags=TraceFlags(TraceFlags.SAMPLED),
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
            },
        )
        self._saved = True

    @contextmanager
    def current(self) -> Iterator[None]:
        """Make the root the current span, so spans started here nest under it."""
        if self._context is None:
            yield
            return
        with trace.use_span(NonRecordingSpan(self._context), end_on_exit=False):
            yield


class RunRootSpanCallback(BaseCallbackHandler):
    """Captures the first pass's root span from the instrumented graph run."""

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

    def on_chain_start(
        self,
        serialized: dict[str, Any] | None,
        inputs: Any,
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        **kwargs: Any,
    ) -> None:
        if self._root.context is not None:
            return
        if parent_run_id is None:
            self._root_run_id = run_id
        self._try_capture()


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

    async def _finish(self, result: UiPathRuntimeResult) -> None:
        if result.status == UiPathRuntimeStatus.SUSPENDED:
            await self._root.save()

    async def execute(
        self,
        input: dict[str, Any] | None = None,
        options: UiPathExecuteOptions | None = None,
    ) -> UiPathRuntimeResult:
        await self._prepare(bool(options and options.resume))
        with self._root.current():
            result = await self.delegate.execute(input, options=options)
        await self._finish(result)
        return result

    async def stream(
        self,
        input: dict[str, Any] | None = None,
        options: UiPathStreamOptions | None = None,
    ) -> AsyncGenerator[UiPathRuntimeEvent]:
        await self._prepare(bool(options and options.resume))
        with self._root.current():
            async for event in self.delegate.stream(input, options=options):
                if isinstance(event, UiPathRuntimeResult):
                    await self._finish(event)
                yield event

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
