"""A review that pauses the run, written as its 'Review task' span.

Used when the runtime registers no review tracker of its own, as for a coded
agent. The span opens when the run pauses and stays open while the task waits;
the process that reads the decision completes it. Both write it under one span
id, derived from the review, so the trace shows one span.
"""

import hashlib
import json
import logging
from collections.abc import Generator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any

from opentelemetry import trace
from opentelemetry.trace import NonRecordingSpan, Span, StatusCode
from uipath.core.triggers import UiPathResumeTrigger, UiPathResumeTriggerType
from uipath.platform import UiPath
from uipath.platform.common import UiPathConfig
from uipath.tracing import VerbosityLevel

from .._reviews import GuardrailReview, GuardrailReviewOutcome
from ._grouping import held_until_end
from ._spans import VERBOSITY_LEVEL, _start_span, error_text

logger = logging.getLogger(__name__)

REVIEW_TASK = "Review task"
_SPAN_TYPE = "guardrailEscalation"
_WAITING = "waiting"
_COMPLETED = "Completed"

_waiting: ContextVar[list[GuardrailReview] | None] = ContextVar(
    "uipath_guardrail_waiting_reviews", default=None
)


class ReviewTaskSpans:
    """Writes each review as a 'Review task' span, open while its task waits."""

    def paused(self, review: GuardrailReview) -> None:
        _review_span(review, {"reviewStatus": _WAITING})
        waiting = _waiting.get()
        if waiting is not None and review not in waiting:
            waiting.append(review)

    def decided(self, review: GuardrailReview, outcome: GuardrailReviewOutcome) -> None:
        waiting = _waiting.get()
        if waiting is not None and review in waiting:
            waiting.remove(review)
        if not outcome.fresh:
            return  # the pass that read the answer wrote it
        with held_until_end():
            span = _review_span(review, _decision(outcome))
        if outcome.approved:
            span.set_status(StatusCode.OK)
        else:
            span.set_status(StatusCode.ERROR, _rejection(outcome))
        span.end(end_time=_ended_at(review, outcome))


review_task_spans = ReviewTaskSpans()


@contextmanager
def watching_reviews() -> Generator[list[GuardrailReview]]:
    """The reviews the run inside pauses for and leaves waiting."""
    waiting: list[GuardrailReview] = []
    previous = _waiting.get()
    _waiting.set(waiting)
    try:
        yield waiting
    finally:
        _waiting.set(previous)


async def link_review_tasks(
    waiting: list[GuardrailReview], triggers: list[UiPathResumeTrigger]
) -> None:
    """Add its task's link to the review the run waits for.

    The runtime creates the task once the run has paused. As in the Advanced
    harness, the link is added when one review waits and one task was created.
    """
    tasks = [
        trigger
        for trigger in triggers
        if trigger.trigger_type == UiPathResumeTriggerType.TASK and trigger.item_key
    ]
    if len(waiting) != 1 or len(tasks) != 1:
        return
    try:
        task = await UiPath().tasks.retrieve_async(
            str(tasks[0].item_key),
            app_folder_path=tasks[0].folder_path,
            app_folder_key=tasks[0].folder_key,
        )
    except Exception:
        logger.debug("Could not read the review's task", exc_info=True)
        return
    url = task_url(task.id)
    if url:
        _review_span(waiting[0], {"reviewStatus": _WAITING, "taskUrl": url})


def fail_waiting_reviews(waiting: list[GuardrailReview], error: BaseException) -> None:
    """End, as failed, the reviews of a run that failed instead of waiting.

    Tracing only: an error here is logged, so the run's own error is the one
    raised.
    """
    for review in waiting:
        try:
            with held_until_end():
                span = _review_span(
                    review, {"reviewStatus": _WAITING, "error": error_text(error)}
                )
            span.set_status(StatusCode.ERROR, error_text(error))
            span.end()
        except Exception:
            logger.warning("Could not end the waiting review", exc_info=True)
    waiting.clear()


def task_url(task_id: Any) -> str | None:
    """The task's Action Center link."""
    base_url = UiPathConfig.base_url
    if task_id is None or not base_url:
        return None
    return f"{base_url.rstrip('/')}/actions_/tasks/{task_id}"


def _review_span(review: GuardrailReview, attributes: dict[str, Any]) -> Span:
    parent = (
        trace.set_span_in_context(NonRecordingSpan(review.parent))
        if review.parent is not None
        else None
    )
    return _start_span(
        REVIEW_TASK,
        _SPAN_TYPE,
        {
            "guardrailName": review.guardrail_name,
            "guardrailSpanId": review.evaluation_span_id,
            VERBOSITY_LEVEL: VerbosityLevel.WARNING.value,
            **review.attributes,
            "assignedTo": review.assigned_to,
            **attributes,
        },
        context=parent,
        start_time=review.checked_at,
        span_id=_span_id(review),
    )


def _span_id(review: GuardrailReview, kind: str = "") -> int | None:
    """The review's span id, the same in every process that writes it."""
    if review.checked_at is None:
        return None
    key = f"{review.guardrail_name}\0{review.evaluation_span_id}\0{review.checked_at}"
    digest = hashlib.blake2b((key + kind).encode(), digest_size=8).digest()
    return int.from_bytes(digest, "big") or None


def action_span_id(review: GuardrailReview) -> int | None:
    """The span id of an action that decided without asking anyone.

    A later pass of the node decides again: the same id writes the same span.
    """
    return _span_id(review, "\0action")


def _ended_at(review: GuardrailReview, outcome: GuardrailReviewOutcome) -> int | None:
    """When the reviewer completed the task, so a later write ends it alike."""
    if outcome.completed_at is None:
        return None
    return max(outcome.completed_at, review.checked_at or 0)


def _decision(outcome: GuardrailReviewOutcome) -> dict[str, Any]:
    return {
        "reviewStatus": _COMPLETED,
        "reviewOutcome": "Approved" if outcome.approved else "Rejected",
        "reviewedBy": outcome.reviewed_by,
        "reason": outcome.reason,
        "reviewedInputs": _as_text(outcome.reviewed_inputs),
        "reviewedOutputs": _as_text(outcome.reviewed_outputs),
        "taskUrl": task_url(outcome.task_id),
        "error": None if outcome.approved else _rejection(outcome),
    }


def _rejection(outcome: GuardrailReviewOutcome) -> str:
    return error_text(outcome.error) if outcome.error is not None else "Rejected"


def _as_text(value: Any) -> str | None:
    if not value:
        return None
    return value if isinstance(value, str) else json.dumps(value, default=str)
