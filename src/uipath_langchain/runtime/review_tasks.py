"""Links a guardrail review the run waits for to the task created for it."""

import logging
from collections.abc import AsyncGenerator
from typing import Any

from uipath.runtime import (
    UiPathExecuteOptions,
    UiPathRuntimeProtocol,
    UiPathRuntimeResult,
    UiPathRuntimeStatus,
    UiPathStreamOptions,
)
from uipath.runtime.events import UiPathRuntimeEvent
from uipath.runtime.schema import UiPathRuntimeSchema

from uipath_langchain.guardrails.middlewares._review_spans import (
    fail_waiting_reviews,
    link_review_tasks,
    watching_reviews,
)
from uipath_langchain.runtime.trace_root import RunRootSpan

logger = logging.getLogger(__name__)


class UiPathReviewTaskRuntime:
    """Adds the task's link to the 'Review task' of a run that waits for it.

    Wraps the runtime that creates the run's tasks once it pauses. When the run
    fails instead of waiting, its open reviews end as failed.
    """

    def __init__(
        self, delegate: UiPathRuntimeProtocol, run_root: RunRootSpan | None = None
    ) -> None:
        self.delegate = delegate
        self._run_root = run_root

    async def execute(
        self,
        input: dict[str, Any] | None = None,
        options: UiPathExecuteOptions | None = None,
    ) -> UiPathRuntimeResult:
        with watching_reviews() as waiting:
            try:
                result = await self.delegate.execute(input, options=options)
            except Exception as error:
                fail_waiting_reviews(waiting, error)
                raise
            await self._link_tasks(waiting, result)
        return result

    async def stream(
        self,
        input: dict[str, Any] | None = None,
        options: UiPathStreamOptions | None = None,
    ) -> AsyncGenerator[UiPathRuntimeEvent]:
        with watching_reviews() as waiting:
            try:
                async for event in self.delegate.stream(input, options=options):
                    if isinstance(event, UiPathRuntimeResult):
                        await self._link_tasks(waiting, event)
                    yield event
            except Exception as error:
                fail_waiting_reviews(waiting, error)
                raise

    async def _link_tasks(
        self, waiting: list[Any], result: UiPathRuntimeResult
    ) -> None:
        if self._run_root is None:
            await _link_tasks(waiting, result)
            return
        with self._run_root.current():
            await _link_tasks(waiting, result)

    async def get_schema(self) -> UiPathRuntimeSchema:
        return await self.delegate.get_schema()

    async def dispose(self) -> None:
        await self.delegate.dispose()


async def _link_tasks(waiting: list[Any], result: UiPathRuntimeResult) -> None:
    """Link the waiting review to its task; tracing only, so it never raises."""
    if not waiting or result.status != UiPathRuntimeStatus.SUSPENDED:
        return
    try:
        await link_review_tasks(waiting, result.triggers or [])
    except Exception:
        logger.warning("Could not link the waiting review to its task", exc_info=True)
